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

// GPU (ML Drift / OpenCL) runtime tests for the LFM2 decoder on
// `common::MlDriftRuntimeBackend<Lfm2ModelTraits>`: verifies HuggingFace
// reference parity, zero-copy GPU KV-cache and ShortConv state carry across
// prefill and decode, and FP16 precision mode.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/lfm2/lfm2_config.h"
#include "tensor/models/lfm2/lfm2_forward_pass.h"
#include "tensor/models/lfm2/lfm2_ops_ml_drift.h"
#include "tensor/models/lfm2/lfm2_runtime.h"
#include "tensor/models/lfm2/lfm2_weights.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep
#if !defined(__APPLE__)
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/ml_drift_cl_model_runner.h"
#include "tensor/utils/macros.h"
#endif

namespace litert::tensor::models::lfm2 {
namespace {

using ::testing::FloatNear;
using ::testing::Pointwise;
using ::testing::SizeIs;

using MlDriftBackend = common::MlDriftRuntimeBackend<Lfm2ModelTraits>;

Config TinyHybridConfig() {
  Config c;
  c.vocab_size = 64;
  c.hidden_size = 16;
  c.intermediate_size = 48;
  c.block_multiple_of = 16;
  c.num_hidden_layers = 3;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.conv_L_cache = 3;
  c.rope_theta = 10000.0f;
  c.layer_types = {LayerType::kConv, LayerType::kFullAttention,
                   LayerType::kConv};
  return c;
}

TEST(Lfm2MlDriftRuntimeTest, MatchesHuggingFaceReferenceAndCarriesDeviceState) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config config = TinyHybridConfig();
  ASSERT_OK_AND_ASSIGN(auto runtime, Lfm2Runtime::CreateSynthetic(
                                         config, {.max_seq_len = 8},
                                         std::make_unique<MlDriftBackend>()));

  const std::vector<int> full_tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> full_logits,
                       runtime->Prefill(full_tokens));
  ASSERT_THAT(full_logits, SizeIs(4u * 64u));

  const std::vector<float> kExpectedLastPosFirst8 = {
      0.322925f, 0.789367f, 1.717241f, -0.220062f,
      0.772406f, 0.298136f, 0.638329f, -0.323568f};
  EXPECT_THAT(absl::MakeConstSpan(full_logits).subspan(3 * 64, 8),
              Pointwise(FloatNear(1e-4f), kExpectedLastPosFirst8));

  // Decode from GPU-resident KV cache and ShortConv state reproduces full
  // prefill at position 3.
  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       runtime->Prefill({1, 3, 5}));
  ASSERT_THAT(prefix_logits, SizeIs(3u * 64u));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       runtime->Decode(2));
  ASSERT_THAT(decode_logits, SizeIs(64u));
  EXPECT_THAT(
      decode_logits,
      Pointwise(FloatNear(1e-4f), absl::MakeConstSpan(full_logits).last(64)));
}

TEST(Lfm2MlDriftRuntimeTest, Fp16ModePrefillAndDecodeAgree) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  const Config config = TinyHybridConfig();
  ASSERT_OK_AND_ASSIGN(
      auto runtime, Lfm2Runtime::CreateSynthetic(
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
      Pointwise(FloatNear(1e-2f), absl::MakeConstSpan(full_logits).last(64)));
}

Config HeadDim64HybridConfig() {
  Config c;
  c.vocab_size = 64;
  c.hidden_size = 256;
  c.intermediate_size = 512;
  c.block_multiple_of = 64;
  c.num_hidden_layers = 2;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 1;
  c.conv_L_cache = 3;
  c.rope_theta = 10000.0f;
  c.layer_types = {LayerType::kConv, LayerType::kFullAttention};
  return c;
}

TEST(Lfm2MlDriftRuntimeTest, HeadDim64FastPathsMatchCpuAndCarryState) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  using XnnpackBackend = common::XnnpackRuntimeBackend<Lfm2ModelTraits>;
  const Config config = HeadDim64HybridConfig();
  ASSERT_OK_AND_ASSIGN(auto cpu_runtime,
                       Lfm2Runtime::CreateSynthetic(
                           config, {.max_seq_len = 8},
                           std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(auto gpu_runtime,
                       Lfm2Runtime::CreateSynthetic(
                           config, {.max_seq_len = 8},
                           std::make_unique<MlDriftBackend>()));

  const std::vector<int> tokens = {1, 3, 5, 2};
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                       cpu_runtime->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                       gpu_runtime->Prefill(tokens));
  EXPECT_THAT(gpu_logits, Pointwise(FloatNear(1e-3f), cpu_logits));

  ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                       gpu_runtime->Prefill({1, 3, 5}));
  (void)prefix_logits;
  ASSERT_OK_AND_ASSIGN(const std::vector<float> decode_logits,
                       gpu_runtime->Decode(2));
  EXPECT_THAT(
      decode_logits,
      Pointwise(FloatNear(1e-3f), absl::MakeConstSpan(cpu_logits).last(64)));
}

TEST(Lfm2MlDriftRuntimeTest, HeadDim64SplitKvAndGemmPrefillMatchCpu) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  using XnnpackBackend = common::XnnpackRuntimeBackend<Lfm2ModelTraits>;
  const Config config = HeadDim64HybridConfig();
  ASSERT_OK_AND_ASSIGN(auto cpu_runtime,
                       Lfm2Runtime::CreateSynthetic(
                           config, {.max_seq_len = 260},
                           std::make_unique<XnnpackBackend>()));
  ASSERT_OK_AND_ASSIGN(auto gpu_runtime,
                       Lfm2Runtime::CreateSynthetic(
                           config, {.max_seq_len = 260},
                           std::make_unique<MlDriftBackend>()));

  // 256-token prefill exercises TryAddGemmPrefillSdpa (seq_len >= 256).
  std::vector<int> tokens(256);
  for (int i = 0; i < 256; ++i) {
    tokens[i] = (i * 7 + 3) % config.vocab_size;
  }
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_prefill,
                       cpu_runtime->Prefill(tokens));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_prefill,
                       gpu_runtime->Prefill(tokens));
  EXPECT_THAT(absl::MakeConstSpan(gpu_prefill).last(64),
              Pointwise(FloatNear(2e-3f),
                        absl::MakeConstSpan(cpu_prefill).last(64)));

  // Decode with kv_len = 257 >= 128 exercises Split-KV Flash-Decoding.
  ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_dec,
                       cpu_runtime->Decode(11));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_dec,
                       gpu_runtime->Decode(11));
  EXPECT_THAT(gpu_dec, Pointwise(FloatNear(2e-3f), cpu_dec));
}

Config TinyMoeHybridConfig() {
  Config c;
  c.vocab_size = 64;
  c.hidden_size = 32;
  c.intermediate_size = 64;
  c.block_auto_adjust_ff_dim = false;
  c.num_hidden_layers = 4;
  c.num_dense_layers = 2;
  c.moe_intermediate_size = 32;
  c.num_experts = 4;
  c.num_experts_per_tok = 2;
  c.use_expert_bias = true;
  c.norm_topk_prob = true;
  c.routed_scaling_factor = 1.0f;
  c.num_attention_heads = 2;
  c.num_key_value_heads = 1;
  c.conv_L_cache = 3;
  c.rope_theta = 10000.0f;
  c.layer_types = {LayerType::kConv, LayerType::kFullAttention,
                   LayerType::kConv, LayerType::kFullAttention};
  return c;
}

TEST(Lfm2MlDriftRuntimeTest,
     MoeMatchesCpuAcrossQuantizationModesAndCarriesState) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  using XnnpackBackend = common::XnnpackRuntimeBackend<Lfm2ModelTraits>;
  const Config config = TinyMoeHybridConfig();
  const std::vector<int> tokens = {1, 3, 5, 2};

  for (common::WeightQuantization q_scheme :
       {common::WeightQuantization::kNone,
        common::WeightQuantization::kInt8Channel,
        common::WeightQuantization::kQ4_0}) {
    ASSERT_OK_AND_ASSIGN(
        auto cpu_rt,
        Lfm2Runtime::CreateSynthetic(
            config, {.max_seq_len = 8, .weight_quantization = q_scheme},
            std::make_unique<XnnpackBackend>()));
    ASSERT_OK_AND_ASSIGN(
        auto gpu_rt,
        Lfm2Runtime::CreateSynthetic(
            config, {.max_seq_len = 8, .weight_quantization = q_scheme},
            std::make_unique<MlDriftBackend>(
                common::MlDriftBackendOptions{.use_fp16 = false})));

    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_logits,
                         cpu_rt->Prefill(tokens));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                         gpu_rt->Prefill(tokens));
    // For kInt8Channel and kQ4_0, XNNPACK dynamically quantizes FP32
    // activations to INT8 (`qd8`) while ML Drift dequantizes weights to FP32
    // without quantizing activations, producing a small (~0.02) difference.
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

class BlockwiseGgufStyleWeightHooks : public examples::TensorMappingHooks {
 public:
  enum class Mode { kQ8_0, kAffineQ4_K };
  explicit BlockwiseGgufStyleWeightHooks(Mode mode,
                                         bool dequantize_to_fp32 = false)
      : mode_(mode), dequantize_to_fp32_(dequantize_to_fp32) {}

  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& tensor) override {
    if (!weights::IsLinearWeight(model_name)) {
      return absl::OkStatus();
    }
    const Shape shape = tensor.GetShape();
    if (shape.size() != 2 || shape[1] % 32 != 0) {
      return absl::OkStatus();
    }
    const int rows = shape[0];
    const int cols = shape[1];
    constexpr int kBlockSize = 32;
    const int blocks_per_row = cols / kBlockSize;
    absl::StatusOr<Buffer&> src_buf = tensor.GetBuffer();
    if (!src_buf.ok()) return src_buf.status();
    auto locked = src_buf->Lock();
    const absl::Span<const float> src = locked.As<const float>();

    if (mode_ == Mode::kQ8_0) {
      std::vector<int8_t> q8(rows * cols);
      std::vector<float> scales(rows * blocks_per_row);
      std::vector<float> dequant(dequantize_to_fp32_ ? rows * cols : 0);
      for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < blocks_per_row; ++b) {
          const int blk = r * blocks_per_row + b;
          float max_abs = 0.0f;
          for (int j = 0; j < kBlockSize; ++j) {
            max_abs =
                std::max(max_abs, std::abs(src[r * cols + b * kBlockSize + j]));
          }
          const float d = max_abs > 0.0f
                              ? static_cast<float>(fp16_t(max_abs / 127.0f))
                              : 6.103515625e-5f;
          scales[blk] = d;
          for (int j = 0; j < kBlockSize; ++j) {
            const int idx = r * cols + b * kBlockSize + j;
            q8[idx] = static_cast<int8_t>(std::clamp(
                static_cast<int>(std::rint(src[idx] / d)), -127, 127));
            if (dequantize_to_fp32_) {
              dequant[idx] = d * static_cast<float>(q8[idx]);
            }
          }
        }
      }
      if (dequantize_to_fp32_) {
        tensor = TensorHandle(TensorInit{.name = std::string(model_name),
                                         .type = Type::kFP32,
                                         .shape = shape,
                                         .buffer = std::move(dequant)});
        return absl::OkStatus();
      }
      tensor = TensorHandle(
          TensorInit{.name = std::string(model_name),
                     .type = Type::kI8,
                     .shape = shape,
                     .buffer = std::move(q8),
                     .quantization = std::make_shared<BlockwiseQuantization>(
                         std::move(scales), std::vector<int64_t>{}, kBlockSize,
                         /*quantized_dimension=*/0)});
      return absl::OkStatus();
    }

    // `kAffineQ4_K`: shift each block asymmetrically (`min_val` biased) so
    // `float_zero_points` are genuinely non-zero across blocks, exercising
    // ML Drift GPU `zero_point_handle` on `EmbeddingLookup`, `FullyConnected`,
    // `TryConcatConstantFcWeights`, and `SparseMoeGatedMlp` (`kInt4Block32`).
    auto dst_buf = OwningCpuBuffer::Allocate<Type::kI4>(rows * cols);
    int4_t* packed = dst_buf->Span<int4_t>().data();
    std::vector<float> scales(rows * blocks_per_row);
    std::vector<float> float_zps(rows * blocks_per_row);
    std::vector<float> dequant(dequantize_to_fp32_ ? rows * cols : 0);
    for (int r = 0; r < rows; ++r) {
      for (int b = 0; b < blocks_per_row; ++b) {
        const int blk = r * blocks_per_row + b;
        float min_v = src[r * cols + b * kBlockSize];
        float max_v = min_v;
        for (int j = 1; j < kBlockSize; ++j) {
          const float v = src[r * cols + b * kBlockSize + j];
          min_v = std::min(min_v, v);
          max_v = std::max(max_v, v);
        }
        // Widen slightly asymmetrically so `zp = -(8 + min_v / d)` != 0.
        if (blk % 2 == 0) {
          min_v -= 0.05f;
        } else {
          max_v += 0.05f;
        }
        const float d = static_cast<float>(
            fp16_t(std::max((max_v - min_v) / 15.0f, 6.103515625e-5f)));
        const float zp = -(8.0f + min_v / d);
        scales[blk] = d;
        float_zps[blk] = zp;
        for (int j = 0; j < kBlockSize; j += 2) {
          const int idx = r * cols + b * kBlockSize + j;
          const int qa =
              std::clamp(static_cast<int>(std::rint(src[idx] / d + zp)), -8, 7);
          const int qb = std::clamp(
              static_cast<int>(std::rint(src[idx + 1] / d + zp)), -8, 7);
          packed[idx / 2].a = static_cast<int8_t>(qa);
          packed[idx / 2].b = static_cast<int8_t>(qb);
          if (dequantize_to_fp32_) {
            dequant[idx] = d * (static_cast<float>(qa) - zp);
            dequant[idx + 1] = d * (static_cast<float>(qb) - zp);
          }
        }
      }
    }
    if (dequantize_to_fp32_) {
      tensor = TensorHandle(TensorInit{.name = std::string(model_name),
                                       .type = Type::kFP32,
                                       .shape = shape,
                                       .buffer = std::move(dequant)});
      return absl::OkStatus();
    }
    tensor = TensorHandle(
        TensorInit{.name = std::string(model_name),
                   .type = Type::kI4,
                   .shape = shape,
                   .buffer = std::move(dst_buf),
                   .quantization = std::make_shared<BlockwiseQuantization>(
                       std::move(scales),
                       ZeroPoints::Float(std::move(float_zps)), kBlockSize,
                       /*quantized_dimension=*/0)});
    return absl::OkStatus();
  }

 private:
  Mode mode_;
  bool dequantize_to_fp32_;
};

float CosineSimilarity(absl::Span<const float> a, absl::Span<const float> b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

TEST(Lfm2MlDriftRuntimeTest,
     MoeMatchesCpuWithBlockwiseQ8_0AndAffineQ4KWeights) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  using XnnpackBackend = common::XnnpackRuntimeBackend<Lfm2ModelTraits>;
  const Config config = TinyMoeHybridConfig();
  const std::vector<int> tokens = {1, 3, 5, 2};

  for (auto mode : {BlockwiseGgufStyleWeightHooks::Mode::kQ8_0,
                    BlockwiseGgufStyleWeightHooks::Mode::kAffineQ4_K}) {
    // 1. Exact dequantized FP32 CPU reference (`w = d * (q - zp)`), isolating
    //    ML Drift GPU's native `kInt8Block32` / affine `kInt4Block32` kernels
    //    across `EmbeddingLookup`, `FullyConnected`,
    //    `TryConcatConstantFcWeights`, and `SparseMoeGatedMlp` from CPU
    //    symmetric re-quantization / `qd8`.
    examples::LazyTensorMapping cpu_exact_weights =
        weights::DeclareWeights(config).SyntheticWeights();
    cpu_exact_weights.Register<BlockwiseGgufStyleWeightHooks>(
        mode, /*dequantize_to_fp32=*/true);
    ASSERT_OK_AND_ASSIGN(
        auto cpu_exact_rt,
        Lfm2Runtime::CreateFromWeights(config, std::move(cpu_exact_weights),
                                       {.max_seq_len = 8},
                                       std::make_unique<XnnpackBackend>()));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_exact_logits,
                         cpu_exact_rt->Prefill(tokens));

    // 2. Quantized CPU (`XnnpackBackend`) running directly on the blockwise
    //    tensors via `GetOrCreateCpuSymmetricFallback` (`qcint8` / `qbint4`).
    examples::LazyTensorMapping cpu_quant_weights =
        weights::DeclareWeights(config).SyntheticWeights();
    cpu_quant_weights.Register<BlockwiseGgufStyleWeightHooks>(
        mode, /*dequantize_to_fp32=*/false);
    ASSERT_OK_AND_ASSIGN(
        auto cpu_quant_rt,
        Lfm2Runtime::CreateFromWeights(config, std::move(cpu_quant_weights),
                                       {.max_seq_len = 8},
                                       std::make_unique<XnnpackBackend>()));
    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_quant_logits,
                         cpu_quant_rt->Prefill(tokens));
    const float min_cos =
        (mode == BlockwiseGgufStyleWeightHooks::Mode::kQ8_0) ? 0.99f : 0.96f;
    EXPECT_GT(CosineSimilarity(cpu_quant_logits, cpu_exact_logits), min_cos);
    if (mode == BlockwiseGgufStyleWeightHooks::Mode::kQ8_0) {
      EXPECT_THAT(cpu_quant_logits,
                  Pointwise(FloatNear(0.08f), cpu_exact_logits));
    }
    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_prefix_logits,
                         cpu_quant_rt->Prefill({1, 3, 5}));
    (void)cpu_prefix_logits;
    ASSERT_OK_AND_ASSIGN(const std::vector<float> cpu_quant_dec,
                         cpu_quant_rt->Decode(2));
    EXPECT_THAT(cpu_quant_dec,
                Pointwise(FloatNear(2e-2f),
                          absl::MakeConstSpan(cpu_quant_logits).last(64)));

    for (bool use_fp16 : {false, true}) {
      examples::LazyTensorMapping gpu_weights =
          weights::DeclareWeights(config).SyntheticWeights();
      gpu_weights.Register<BlockwiseGgufStyleWeightHooks>(
          mode, /*dequantize_to_fp32=*/false);
      ASSERT_OK_AND_ASSIGN(
          auto gpu_rt,
          Lfm2Runtime::CreateFromWeights(
              config, std::move(gpu_weights), {.max_seq_len = 8},
              std::make_unique<MlDriftBackend>(
                  common::MlDriftBackendOptions{.use_fp16 = use_fp16})));

      ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_logits,
                           gpu_rt->Prefill(tokens));
      const float exact_gpu_tol = use_fp16 ? 3e-2f : 1.5e-3f;
      EXPECT_THAT(gpu_logits,
                  Pointwise(FloatNear(exact_gpu_tol), cpu_exact_logits));

      ASSERT_OK_AND_ASSIGN(const std::vector<float> prefix_logits,
                           gpu_rt->Prefill({1, 3, 5}));
      (void)prefix_logits;
      ASSERT_OK_AND_ASSIGN(const std::vector<float> gpu_dec, gpu_rt->Decode(2));
      const float prefill_decode_tol = use_fp16 ? 1e-2f : 1e-4f;
      EXPECT_THAT(gpu_dec, Pointwise(FloatNear(prefill_decode_tol),
                                     absl::MakeConstSpan(gpu_logits).last(64)));
    }
  }
}

#if !defined(__APPLE__)
TEST(Lfm2MlDriftRuntimeTest,
     SparseMoeGatedMlpBatchGreaterThanOneMatchesPerBatchExecution) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  using Runner = CompiledMlDriftModelRunner<MlDriftClBackend>;
  using TensorMLD = Tensor<MlDriftMixinTag>;

  constexpr int kBatch = 2;
  constexpr int kSeqLen = 3;
  constexpr int kHidden = 64;
  constexpr int kInter = 32;
  constexpr int kExperts = 4;
  constexpr int kTopK = 2;

  auto make_fp32_matrix = [](absl::string_view name, int rows, int cols,
                             int seed) {
    std::vector<float> vals(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < vals.size(); ++i) {
      vals[i] = 0.04f * static_cast<float>(
                            static_cast<int>((i * 17 + seed * 31) % 29) - 14);
    }
    return TensorHandle({.name = std::string(name),
                         .type = Type::kFP32,
                         .shape = {rows, cols},
                         .buffer = std::move(vals)});
  };

  const std::string gate_name = weights::MoeGateExps(0);
  const std::string up_name = weights::MoeUpExps(0);
  const std::string down_name = weights::MoeDownExps(0);
  TensorHandle router_w = make_fp32_matrix(weights::MoeRouterGate(0), kExperts,
                                           kHidden, /*seed=*/1);
  TensorHandle gate_fp32 =
      make_fp32_matrix(gate_name, kExperts * kInter, kHidden, /*seed=*/2);
  TensorHandle up_fp32 =
      make_fp32_matrix(up_name, kExperts * kInter, kHidden, /*seed=*/3);
  TensorHandle down_fp32 =
      make_fp32_matrix(down_name, kExperts * kHidden, kInter, /*seed=*/4);

  std::vector<float> input_b2(kBatch * kSeqLen * kHidden);
  for (size_t i = 0; i < input_b2.size(); ++i) {
    // Distinct values per batch item so batch-0 vs batch-1 routing diverges.
    const int b = static_cast<int>(i / (kSeqLen * kHidden));
    input_b2[i] =
        (b == 0 ? 0.15f : -0.25f) *
        static_cast<float>(static_cast<int>((i * 11 + b * 7) % 19) - 9);
  }

  for (auto mode : {BlockwiseGgufStyleWeightHooks::Mode::kQ8_0,
                    BlockwiseGgufStyleWeightHooks::Mode::kAffineQ4_K}) {
    BlockwiseGgufStyleWeightHooks hooks(mode, /*dequantize_to_fp32=*/false);
    TensorHandle gate_q = gate_fp32;
    TensorHandle up_q = up_fp32;
    TensorHandle down_q = down_fp32;
    ASSERT_OK(hooks.OnLoaded(gate_name, gate_q));
    ASSERT_OK(hooks.OnLoaded(up_name, up_q));
    ASSERT_OK(hooks.OnLoaded(down_name, down_q));
    const Type expected_type =
        mode == BlockwiseGgufStyleWeightHooks::Mode::kQ8_0 ? Type::kI8
                                                           : Type::kI4;
    for (const TensorHandle* q : {&gate_q, &up_q, &down_q}) {
      ASSERT_EQ(q->GetType(), expected_type);
      ASSERT_NE(q->GetQuantization(), nullptr);
    }

    auto run_moe = [&](int batch, absl::Span<const float> in_vals)
        -> absl::StatusOr<std::vector<float>> {
      TensorMLD x({.name = "x",
                   .type = Type::kFP32,
                   .shape = {batch, kSeqLen, kHidden}});
      common::SparseMoeGatedMlpConfig cfg{
          .num_experts = kExperts,
          .num_experts_per_tok = kTopK,
          .hidden_size = kHidden,
          .moe_intermediate_size = kInter,
          .use_sigmoid_gating = false,
          .norm_topk_prob = true,
      };
      common::SparseMoeGatedMlpWeights<MlDriftMixinTag> w{
          .router_gate = TensorMLD(router_w),
          .gate_exps = TensorMLD(gate_q),
          .up_exps = TensorMLD(up_q),
          .down_exps = TensorMLD(down_q),
      };
      TensorMLD y = common::SparseMoeGatedMlp(x, cfg, w);
      y.SetName("y");
      Runner runner({x}, {y}, ml_drift::CalculationsPrecision::kF32);
      LRT_TENSOR_RETURN_IF_ERROR(runner.BuildModel());
      TensorMLD fed(
          {.name = "x",
           .type = Type::kFP32,
           .shape = {batch, kSeqLen, kHidden},
           .buffer = std::vector<float>(in_vals.begin(), in_vals.end())});
      LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput("x", fed));
      LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
      return runner.GetFloatOutput("y");
    };

    ASSERT_OK_AND_ASSIGN(const std::vector<float> out_b2,
                         run_moe(kBatch, input_b2));
    const size_t slice_elems = static_cast<size_t>(kSeqLen) * kHidden;
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> out_b0,
        run_moe(/*batch=*/1, absl::MakeConstSpan(input_b2).first(slice_elems)));
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> out_b1,
        run_moe(/*batch=*/1, absl::MakeConstSpan(input_b2).last(slice_elems)));

    std::vector<float> expected;
    expected.reserve(out_b0.size() + out_b1.size());
    expected.insert(expected.end(), out_b0.begin(), out_b0.end());
    expected.insert(expected.end(), out_b1.begin(), out_b1.end());
    EXPECT_THAT(out_b2, Pointwise(FloatNear(1e-4f), expected));
  }
}

// Blockwise `kInt8Block32` / affine `kInt4Block32` experts with several
// 32-channel blocks per row (`hidden_size = 128`: 4 for gate / up,
// `moe_intermediate_size = 64`: 2 for down), against the same experts
// dequantized to FP32, for decode (`seq_len = 1`) and multi-token passes.
// With one block per row (`TinyMoeHybridConfig`) the scale and zero-point
// layouts are indistinguishable.
TEST(Lfm2MlDriftRuntimeTest,
     SparseMoeGatedMlpBlockwiseExpertsWithSeveralBlocksPerRowMatchFloat) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  using Runner = CompiledMlDriftModelRunner<MlDriftClBackend>;
  using TensorMLD = Tensor<MlDriftMixinTag>;

  constexpr int kHidden = 128;
  constexpr int kInter = 64;
  constexpr int kExperts = 4;
  constexpr int kTopK = 2;

  auto make_fp32_matrix = [](absl::string_view name, int rows, int cols,
                             int seed) {
    std::vector<float> vals(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < vals.size(); ++i) {
      // Row- and block-dependent magnitudes, so every block has its own scale.
      const float row_scale = 1.0f + 0.25f * static_cast<float>((i / cols) % 7);
      const float blk_scale = 1.0f + 0.5f * static_cast<float>((i / 32) % 3);
      vals[i] =
          0.01f * row_scale * blk_scale *
          static_cast<float>(static_cast<int>((i * 17 + seed * 31) % 29) - 14);
    }
    return TensorHandle({.name = std::string(name),
                         .type = Type::kFP32,
                         .shape = {rows, cols},
                         .buffer = std::move(vals)});
  };

  const std::string gate_name = weights::MoeGateExps(0);
  const std::string up_name = weights::MoeUpExps(0);
  const std::string down_name = weights::MoeDownExps(0);
  const TensorHandle router_w = make_fp32_matrix(weights::MoeRouterGate(0),
                                                 kExperts, kHidden, /*seed=*/1);
  const TensorHandle gate_fp32 =
      make_fp32_matrix(gate_name, kExperts * kInter, kHidden, /*seed=*/2);
  const TensorHandle up_fp32 =
      make_fp32_matrix(up_name, kExperts * kInter, kHidden, /*seed=*/3);
  const TensorHandle down_fp32 =
      make_fp32_matrix(down_name, kExperts * kHidden, kInter, /*seed=*/4);

  auto run_moe =
      [&](int seq_len, const TensorHandle& gate, const TensorHandle& up,
          const TensorHandle& down) -> absl::StatusOr<std::vector<float>> {
    std::vector<float> in_vals(static_cast<size_t>(seq_len) * kHidden);
    for (size_t i = 0; i < in_vals.size(); ++i) {
      in_vals[i] =
          0.1f * static_cast<float>(static_cast<int>((i * 11 + 3) % 19) - 9);
    }
    TensorMLD x(
        {.name = "x", .type = Type::kFP32, .shape = {1, seq_len, kHidden}});
    common::SparseMoeGatedMlpConfig cfg{
        .num_experts = kExperts,
        .num_experts_per_tok = kTopK,
        .hidden_size = kHidden,
        .moe_intermediate_size = kInter,
        .use_sigmoid_gating = false,
        .norm_topk_prob = true,
    };
    common::SparseMoeGatedMlpWeights<MlDriftMixinTag> w{
        .router_gate = TensorMLD(router_w),
        .gate_exps = TensorMLD(gate),
        .up_exps = TensorMLD(up),
        .down_exps = TensorMLD(down),
    };
    TensorMLD y = common::SparseMoeGatedMlp(x, cfg, w);
    y.SetName("y");
    Runner runner({x}, {y}, ml_drift::CalculationsPrecision::kF32);
    LRT_TENSOR_RETURN_IF_ERROR(runner.BuildModel());
    TensorMLD fed({.name = "x",
                   .type = Type::kFP32,
                   .shape = {1, seq_len, kHidden},
                   .buffer = std::move(in_vals)});
    LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput("x", fed));
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
    return runner.GetFloatOutput("y");
  };

  for (auto mode : {BlockwiseGgufStyleWeightHooks::Mode::kQ8_0,
                    BlockwiseGgufStyleWeightHooks::Mode::kAffineQ4_K}) {
    BlockwiseGgufStyleWeightHooks quant_hooks(mode,
                                              /*dequantize_to_fp32=*/false);
    BlockwiseGgufStyleWeightHooks float_hooks(mode,
                                              /*dequantize_to_fp32=*/true);
    TensorHandle gate_q = gate_fp32;
    TensorHandle up_q = up_fp32;
    TensorHandle down_q = down_fp32;
    TensorHandle gate_f = gate_fp32;
    TensorHandle up_f = up_fp32;
    TensorHandle down_f = down_fp32;
    ASSERT_OK(quant_hooks.OnLoaded(gate_name, gate_q));
    ASSERT_OK(quant_hooks.OnLoaded(up_name, up_q));
    ASSERT_OK(quant_hooks.OnLoaded(down_name, down_q));
    ASSERT_OK(float_hooks.OnLoaded(gate_name, gate_f));
    ASSERT_OK(float_hooks.OnLoaded(up_name, up_f));
    ASSERT_OK(float_hooks.OnLoaded(down_name, down_f));
    ASSERT_EQ(gate_q.GetType(),
              mode == BlockwiseGgufStyleWeightHooks::Mode::kQ8_0 ? Type::kI8
                                                                 : Type::kI4);
    ASSERT_EQ(gate_f.GetType(), Type::kFP32);

    for (int seq_len : {1, 5}) {
      SCOPED_TRACE(absl::StrCat("seq_len=", seq_len));
      ASSERT_OK_AND_ASSIGN(const std::vector<float> quant_out,
                           run_moe(seq_len, gate_q, up_q, down_q));
      ASSERT_OK_AND_ASSIGN(const std::vector<float> float_out,
                           run_moe(seq_len, gate_f, up_f, down_f));
      EXPECT_THAT(quant_out, Pointwise(FloatNear(1e-3f), float_out));
    }
  }
}

// Larger shapes than `TinyMoeHybridConfig` with FP32 experts against a host
// reference: `seq_len = 12` (8-token router blocks plus a partial block),
// `hidden_size = 160` (40 output slices, so both halves of the grouped down
// projection's workgroups and a partial second workgroup run), SiLU and GeLU,
// `num_experts = 6` (single-workgroup router) with `top_k = 5` (more than one
// `float4` of selected experts), and `num_experts = 8` (parallel router). The
// `lfm2_runtime_ml_drift_grouped_moe_test` target runs the same cases on the
// token-grouped kernels.
TEST(Lfm2MlDriftRuntimeTest, SparseMoeGatedMlpLargerShapesMatchHostReference) {
  if (absl::Status s = MlDriftBackend::CheckAvailable(); !s.ok()) {
    GTEST_SKIP() << s.message();
  }
  using Runner = CompiledMlDriftModelRunner<MlDriftClBackend>;
  using TensorMLD = Tensor<MlDriftMixinTag>;

  constexpr int kSeqLen = 12;
  constexpr int kHidden = 160;
  constexpr int kInter = 64;

  struct Case {
    int num_experts;
    int top_k;
    FFNActivation activation;
  };
  for (const Case& c : {Case{6, 5, FFNActivation::kGeluApproximate},
                        Case{6, 5, FFNActivation::kSwish},
                        Case{8, 3, FFNActivation::kGeluApproximate},
                        Case{8, 3, FFNActivation::kSwish}}) {
    SCOPED_TRACE(absl::StrCat(
        "num_experts=", c.num_experts, " top_k=", c.top_k,
        " gelu=", c.activation == FFNActivation::kGeluApproximate));
    uint32_t state =
        12345u + static_cast<uint32_t>(c.num_experts * 7 + c.top_k);
    auto next = [&state](float scale) {
      state = state * 1664525u + 1013904223u;
      return scale * (static_cast<float>(state >> 8) / 16777216.0f - 0.5f);
    };
    auto fill = [&](size_t n, float scale) {
      std::vector<float> v(n);
      for (float& x : v) x = next(scale);
      return v;
    };
    const std::vector<float> x_vals = fill(kSeqLen * kHidden, 2.0f);
    const std::vector<float> router_vals = fill(c.num_experts * kHidden, 0.5f);
    const std::vector<float> gate_vals =
        fill(static_cast<size_t>(c.num_experts) * kInter * kHidden, 0.2f);
    const std::vector<float> up_vals =
        fill(static_cast<size_t>(c.num_experts) * kInter * kHidden, 0.2f);
    const std::vector<float> down_vals =
        fill(static_cast<size_t>(c.num_experts) * kHidden * kInter, 0.2f);

    // Host reference: softmax router, normalized top-k, gated experts.
    const bool gelu = c.activation == FFNActivation::kGeluApproximate;
    std::vector<float> expected(kSeqLen * kHidden, 0.0f);
    for (int t = 0; t < kSeqLen; ++t) {
      const float* x = &x_vals[t * kHidden];
      std::vector<double> logits(c.num_experts);
      for (int e = 0; e < c.num_experts; ++e) {
        double acc = 0.0;
        for (int d = 0; d < kHidden; ++d) {
          acc += static_cast<double>(router_vals[e * kHidden + d]) * x[d];
        }
        logits[e] = acc;
      }
      std::vector<int> order(c.num_experts);
      for (int e = 0; e < c.num_experts; ++e) order[e] = e;
      absl::c_stable_sort(order,
                          [&](int a, int b) { return logits[a] > logits[b]; });
      // Keep the expert choice unambiguous at FP32 precision.
      if (c.top_k < c.num_experts) {
        ASSERT_GT(logits[order[c.top_k - 1]] - logits[order[c.top_k]], 1e-3)
            << "token " << t;
      }
      double sum_w = 0.0;
      std::vector<double> w(c.top_k);
      for (int k = 0; k < c.top_k; ++k) {
        w[k] = std::exp(logits[order[k]] - logits[order[0]]);
        sum_w += w[k];
      }
      for (int k = 0; k < c.top_k; ++k) {
        const int e = order[k];
        std::vector<double> h(kInter);
        for (int i = 0; i < kInter; ++i) {
          double g = 0.0;
          double u = 0.0;
          const size_t row = static_cast<size_t>(e) * kInter + i;
          for (int d = 0; d < kHidden; ++d) {
            g += static_cast<double>(gate_vals[row * kHidden + d]) * x[d];
            u += static_cast<double>(up_vals[row * kHidden + d]) * x[d];
          }
          const double act =
              gelu ? 0.5 * g *
                         (1.0 +
                          std::tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
                   : g / (1.0 + std::exp(-g));
          h[i] = act * u;
        }
        for (int d = 0; d < kHidden; ++d) {
          double acc = 0.0;
          const size_t row = static_cast<size_t>(e) * kHidden + d;
          for (int i = 0; i < kInter; ++i) {
            acc += static_cast<double>(down_vals[row * kInter + i]) * h[i];
          }
          expected[t * kHidden + d] += static_cast<float>(w[k] / sum_w * acc);
        }
      }
    }

    auto matrix = [](absl::string_view name, int rows, int cols,
                     const std::vector<float>& vals) {
      return TensorHandle({.name = std::string(name),
                           .type = Type::kFP32,
                           .shape = {rows, cols},
                           .buffer = vals});
    };
    TensorMLD x(
        {.name = "x", .type = Type::kFP32, .shape = {1, kSeqLen, kHidden}});
    common::SparseMoeGatedMlpConfig cfg{
        .num_experts = c.num_experts,
        .num_experts_per_tok = c.top_k,
        .hidden_size = kHidden,
        .moe_intermediate_size = kInter,
        .use_sigmoid_gating = false,
        .norm_topk_prob = true,
        .activation = c.activation,
    };
    common::SparseMoeGatedMlpWeights<MlDriftMixinTag> w{
        .router_gate = TensorMLD(matrix(weights::MoeRouterGate(0),
                                        c.num_experts, kHidden, router_vals)),
        .gate_exps =
            TensorMLD(matrix(weights::MoeGateExps(0), c.num_experts * kInter,
                             kHidden, gate_vals)),
        .up_exps = TensorMLD(matrix(weights::MoeUpExps(0),
                                    c.num_experts * kInter, kHidden, up_vals)),
        .down_exps =
            TensorMLD(matrix(weights::MoeDownExps(0), c.num_experts * kHidden,
                             kInter, down_vals)),
    };
    TensorMLD y = common::SparseMoeGatedMlp(x, cfg, w);
    y.SetName("y");
    Runner runner({x}, {y}, ml_drift::CalculationsPrecision::kF32);
    ASSERT_OK(runner.BuildModel());
    TensorMLD fed({.name = "x",
                   .type = Type::kFP32,
                   .shape = {1, kSeqLen, kHidden},
                   .buffer = x_vals});
    ASSERT_OK(runner.SetInput("x", fed));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(const std::vector<float> out,
                         runner.GetFloatOutput("y"));
    EXPECT_THAT(out, Pointwise(FloatNear(5e-4f), expected));
  }
}
#endif  // !defined(__APPLE__)

}  // namespace
}  // namespace litert::tensor::models::lfm2
