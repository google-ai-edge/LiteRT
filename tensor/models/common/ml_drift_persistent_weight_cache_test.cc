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

#include "tensor/models/common/ml_drift_persistent_weight_cache.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "tensor/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/type_id.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common::ml_drift_cache_internal {
namespace {

class CountingLazyRawBuffer final : public Buffer {
 public:
  explicit CountingLazyRawBuffer(std::vector<std::byte> raw_tag,
                                 size_t logical_bytes)
      : raw_tag_(std::move(raw_tag)), logical_bytes_(logical_bytes) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<CountingLazyRawBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }

  absl::StatusOr<size_t> ByteSize() const override { return logical_bytes_; }
  bool IsMaterialized() const override { return false; }
  bool HasDeterministicRawHash() const override { return true; }
  void HashDeterministicContent(void (*mix_fn)(uint64_t*, const std::byte*,
                                               size_t),
                                uint64_t* state) const override {
    if (mix_fn != nullptr && state != nullptr && !raw_tag_.empty()) {
      mix_fn(state, raw_tag_.data(), raw_tag_.size());
    }
  }
  LockedBufferSpan<const std::byte> Lock() override {
    lock_count_.fetch_add(1, std::memory_order_relaxed);
    fallback_.assign(logical_bytes_, std::byte{0x2A});
    return {fallback_.data(), [](const std::byte*) {}, fallback_.size()};
  }

  int lock_count() const { return lock_count_.load(std::memory_order_relaxed); }

 private:
  std::vector<std::byte> raw_tag_;
  size_t logical_bytes_ = 0;
  std::vector<std::byte> fallback_;
  mutable std::atomic<int> lock_count_{0};
};

TensorHandle BuildGraphWithLazyWeight(
    absl::string_view name, uint8_t raw_seed,
    std::shared_ptr<CountingLazyRawBuffer>* out_buf,
    std::shared_ptr<BlockwiseQuantization>* out_bq) {
  constexpr int kDim = 64;
  constexpr int kBlockSize = 32;
  constexpr size_t kNumBlocks = kDim * (kDim / kBlockSize);
  auto buf = std::make_shared<CountingLazyRawBuffer>(
      std::vector<std::byte>{static_cast<std::byte>(raw_seed), std::byte{0x11},
                             std::byte{0x22}},
      static_cast<size_t>(kDim * kDim / 2));
  auto bq = BlockwiseQuantization::CreateLazily(
      kBlockSize, /*quantized_dimension=*/0, kNumBlocks,
      [buf]() -> BlockwiseQuantization::MaterializedBlockwiseParams {
        (void)buf->Lock();
        return {.scales = std::vector<float>(kNumBlocks, 0.05f),
                .float_zero_points = std::vector<float>(kNumBlocks, -1.0f)};
      },
      BlockwiseQuantization::LazyOptions{
          .zero_points =
              BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat,
      });
  if (out_buf != nullptr) *out_buf = buf;
  if (out_bq != nullptr) *out_bq = bq;

  Tensor<> x({.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
  Tensor<> w({.name = std::string(name),
              .type = Type::kI4,
              .shape = {kDim, kDim},
              .buffer = std::move(buf),
              .quantization = std::move(bq)});
  return TensorHandle(FullyConnected(x, w));
}

TEST(MlDriftPersistentWeightCacheTest, LoadModeDefaultsByGpuVendor) {
  ml_drift::GpuInfo metal_info;
  metal_info.vendor = ml_drift::GpuVendor::kApple;
  metal_info.gpu_api = ml_drift::GpuApi::kMetal;
  const WeightCacheLoadMode metal_mode = GetWeightCacheLoadMode(metal_info);
  EXPECT_TRUE(metal_mode.map_data);
  EXPECT_TRUE(metal_mode.zero_copy);
  EXPECT_FALSE(metal_mode.verify_all_bytes);

  ml_drift::GpuInfo adreno_info;
  adreno_info.vendor = ml_drift::GpuVendor::kQualcomm;
  adreno_info.gpu_api = ml_drift::GpuApi::kOpenCl;
  const WeightCacheLoadMode adreno_mode = GetWeightCacheLoadMode(adreno_info);
  EXPECT_TRUE(adreno_mode.map_data);
  EXPECT_FALSE(adreno_mode.zero_copy);
}

TEST(MlDriftPersistentWeightCacheTest,
     ModelTokenFallbackAvoidsMaterializingLazyWeightsAndRespectsExplicitToken) {
  DecoderLayout layout;
  layout.hidden_size = 64;
  std::shared_ptr<CountingLazyRawBuffer> buf_a;
  std::shared_ptr<BlockwiseQuantization> bq_a;
  TensorHandle out_a = BuildGraphWithLazyWeight("blk.0.w", 0x11, &buf_a, &bq_a);
  std::shared_ptr<CountingLazyRawBuffer> buf_b;
  std::shared_ptr<BlockwiseQuantization> bq_b;
  TensorHandle out_b = BuildGraphWithLazyWeight("blk.0.w", 0x22, &buf_b, &bq_b);

  EXPECT_EQ(ResolveMlDriftWeightCacheModelToken("explicit_tok", layout,
                                                absl::MakeConstSpan(&out_a, 1)),
            "explicit_tok");

  const std::string tok_a = ResolveMlDriftWeightCacheModelToken(
      "", layout, absl::MakeConstSpan(&out_a, 1));
  const std::string tok_a_repeat = ResolveMlDriftWeightCacheModelToken(
      "", layout, absl::MakeConstSpan(&out_a, 1));
  const std::string tok_b = ResolveMlDriftWeightCacheModelToken(
      "", layout, absl::MakeConstSpan(&out_b, 1));
  EXPECT_EQ(tok_a, tok_a_repeat);
  EXPECT_NE(tok_a, tok_b);

  DecoderLayout diff_layout = layout;
  diff_layout.hidden_size = 128;
  const std::string tok_diff_layout = ResolveMlDriftWeightCacheModelToken(
      "", diff_layout, absl::MakeConstSpan(&out_a, 1));
  EXPECT_NE(tok_a, tok_diff_layout);

  EXPECT_EQ(buf_a->lock_count(), 0);
  EXPECT_EQ(buf_b->lock_count(), 0);
  EXPECT_FALSE(bq_a->IsMaterialized());
  EXPECT_FALSE(bq_b->IsMaterialized());
}

TEST(MlDriftPersistentWeightCacheTest, ExtractsCompleteMoeWeightBaseNames) {
  const int f16_int = static_cast<int>(ml_drift::DataType::kFloat16);
  const int f32_int = static_cast<int>(ml_drift::DataType::kFloat32);
  const absl::flat_hash_set<std::string> keys = {
      "model.layers.0.mlp.experts.gate_exps:moe_q4_w:131072x2048",
      "model.layers.0.mlp.experts.gate_exps:moe_q4_s:" +
          std::to_string(f16_int) + ":131072x2048",
      "model.layers.0.mlp.experts.gate_b64:moe_q4_w:131072x2048",
      "model.layers.0.mlp.experts.gate_b64:moe_q4b64_s:" +
          std::to_string(f16_int) + ":131072x2048",
      "model.layers.0.mlp.experts.gate_b128:moe_q4_w:131072x2048",
      "model.layers.0.mlp.experts.gate_b128:moe_q4b128_s:" +
          std::to_string(f16_int) + ":131072x2048",
      "model.layers.0.mlp.experts.gate_b256:moe_q4_w:131072x2048",
      "model.layers.0.mlp.experts.gate_b256:moe_q4b256_s:" +
          std::to_string(f16_int) + ":131072x2048",
      "model.layers.0.mlp.experts.up_exps:moe_q4_w:131072x2048",
      "model.layers.0.mlp.experts.down_exps:moe_q8b32_w:262144x1024",
      "model.layers.0.mlp.experts.down_exps:moe_q8b32_s:" +
          std::to_string(f16_int) + ":262144x1024",
      "model.layers.1.mlp.experts.down_exps:moe_i8_w:64x32",
      "model.layers.1.mlp.experts.down_exps:moe_i8_s:" +
          std::to_string(f16_int) + ":64x32",
      "model.layers.2.mlp.experts.down_exps:moe_f_w:" +
          std::to_string(f16_int) + ":64x32",
      "model.layers.2.mlp.experts.up_exps:moe_f_w:" + std::to_string(f32_int) +
          ":64x32",
      "model.layers.0.self_attn.q_proj.weight:scale:" + std::to_string(f16_int),
  };
  auto has_key = [&](absl::string_view k) { return keys.contains(k); };

  auto q4 = ExtractCompleteMoeWeightBaseName(
      "model.layers.0.mlp.experts.gate_exps:moe_q4_w:131072x2048",
      ml_drift::DataType::kFloat16, has_key);
  ASSERT_TRUE(q4.has_value());
  EXPECT_EQ(q4->base_name, "model.layers.0.mlp.experts.gate_exps");
  EXPECT_TRUE(q4->is_quantized);

  auto q4_b64 = ExtractCompleteMoeWeightBaseName(
      "model.layers.0.mlp.experts.gate_b64:moe_q4_w:131072x2048",
      ml_drift::DataType::kFloat16, has_key);
  ASSERT_TRUE(q4_b64.has_value());
  EXPECT_EQ(q4_b64->base_name, "model.layers.0.mlp.experts.gate_b64");
  EXPECT_TRUE(q4_b64->is_quantized);

  auto q4_b128 = ExtractCompleteMoeWeightBaseName(
      "model.layers.0.mlp.experts.gate_b128:moe_q4_w:131072x2048",
      ml_drift::DataType::kFloat16, has_key);
  ASSERT_TRUE(q4_b128.has_value());
  EXPECT_EQ(q4_b128->base_name, "model.layers.0.mlp.experts.gate_b128");
  EXPECT_TRUE(q4_b128->is_quantized);

  auto q4_b256 = ExtractCompleteMoeWeightBaseName(
      "model.layers.0.mlp.experts.gate_b256:moe_q4_w:131072x2048",
      ml_drift::DataType::kFloat16, has_key);
  ASSERT_TRUE(q4_b256.has_value());
  EXPECT_EQ(q4_b256->base_name, "model.layers.0.mlp.experts.gate_b256");
  EXPECT_TRUE(q4_b256->is_quantized);

  // Missing companion scale must not match.
  EXPECT_FALSE(
      ExtractCompleteMoeWeightBaseName(
          "model.layers.0.mlp.experts.up_exps:moe_q4_w:131072x2048",
          ml_drift::DataType::kFloat16, has_key)
          .has_value());
  // Wrong precision scale must not match.
  EXPECT_FALSE(
      ExtractCompleteMoeWeightBaseName(
          "model.layers.0.mlp.experts.gate_exps:moe_q4_w:131072x2048",
          ml_drift::DataType::kFloat32, has_key)
          .has_value());
  // Scale key itself must not match.
  EXPECT_FALSE(ExtractCompleteMoeWeightBaseName(
                   "model.layers.0.mlp.experts.gate_exps:moe_q4_s:" +
                       std::to_string(f16_int) + ":131072x2048",
                   ml_drift::DataType::kFloat16, has_key)
                   .has_value());

  auto q8 = ExtractCompleteMoeWeightBaseName(
      "model.layers.0.mlp.experts.down_exps:moe_q8b32_w:262144x1024",
      ml_drift::DataType::kFloat16, has_key);
  ASSERT_TRUE(q8.has_value());
  EXPECT_EQ(q8->base_name, "model.layers.0.mlp.experts.down_exps");
  EXPECT_TRUE(q8->is_quantized);

  auto i8 = ExtractCompleteMoeWeightBaseName(
      "model.layers.1.mlp.experts.down_exps:moe_i8_w:64x32",
      ml_drift::DataType::kFloat16, has_key);
  ASSERT_TRUE(i8.has_value());
  EXPECT_EQ(i8->base_name, "model.layers.1.mlp.experts.down_exps");
  EXPECT_TRUE(i8->is_quantized);

  auto fp = ExtractCompleteMoeWeightBaseName(
      "model.layers.2.mlp.experts.down_exps:moe_f_w:" +
          std::to_string(f16_int) + ":64x32",
      ml_drift::DataType::kFloat16, has_key);
  ASSERT_TRUE(fp.has_value());
  EXPECT_EQ(fp->base_name, "model.layers.2.mlp.experts.down_exps");
  EXPECT_FALSE(fp->is_quantized);

  EXPECT_FALSE(ExtractCompleteMoeWeightBaseName(
                   "model.layers.2.mlp.experts.up_exps:moe_f_w:" +
                       std::to_string(f32_int) + ":64x32",
                   ml_drift::DataType::kFloat16, has_key)
                   .has_value());
  EXPECT_FALSE(ExtractCompleteMoeWeightBaseName(
                   "model.layers.0.self_attn.q_proj.weight:scale:" +
                       std::to_string(f16_int),
                   ml_drift::DataType::kFloat16, has_key)
                   .has_value());
}

}  // namespace
}  // namespace litert::tensor::models::common::ml_drift_cache_internal
