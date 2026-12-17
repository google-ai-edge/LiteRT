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

// CPU instantiation of the Qwen3.5 graph test suite (direct XNNPACK runner),
// plus the backend-independent unit tests of the weight hooks and the gap
// message.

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
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_graph.h"
#include "tensor/models/qwen3_5/qwen3_5_graph_test_suite.h"
#include "tensor/models/qwen3_5/qwen3_5_ops.h"
#include "tensor/models/qwen3_5/qwen3_5_weights.h"
#include "tensor/models/qwen3_5/test_backends.h"
#include "tensor/models/qwen3_5/test_model.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::qwen3_5 {
namespace graph_test_internal {

INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, Qwen3_5GraphTest,
                               ::testing::Types<XnnpackBackend>,
                               TestBackendNames);

}  // namespace graph_test_internal

namespace {

using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Pointwise;

TEST(Qwen3_5NormOffsetTest, OffsetsOnlyZeroCenteredNorms) {
  EXPECT_TRUE(weights::IsZeroCenteredNorm(weights::InputLayerNorm(3)));
  EXPECT_TRUE(weights::IsZeroCenteredNorm(weights::PostAttentionLayerNorm(3)));
  EXPECT_TRUE(weights::IsZeroCenteredNorm(weights::AttnQNorm(3)));
  EXPECT_TRUE(weights::IsZeroCenteredNorm(weights::AttnKNorm(3)));
  EXPECT_TRUE(weights::IsZeroCenteredNorm(weights::kFinalNorm));
  EXPECT_FALSE(weights::IsZeroCenteredNorm(weights::LinearAttnNorm(3)));
  EXPECT_FALSE(weights::IsZeroCenteredNorm(weights::AttnQProj(3)));

  weights::NormOffsetHooks hooks;
  TensorHandle norm(
      TensorInit{.name = "norm",
                 .type = Type::kFP32,
                 .shape = {3},
                 .buffer = std::vector<float>{-1.0f, 0.0f, 0.5f}});
  ASSERT_OK(hooks.OnLoaded(weights::kFinalNorm, norm));
  ASSERT_OK_AND_ASSIGN(Buffer & buffer, norm.GetBuffer());
  const auto locked = buffer.Lock();
  EXPECT_THAT(locked.template As<const float>(),
              Pointwise(FloatNear(0.0f), std::vector<float>{0.0f, 1.0f, 1.5f}));

  TensorHandle proj(TensorInit{.name = "proj",
                               .type = Type::kFP32,
                               .shape = {1},
                               .buffer = std::vector<float>{2.0f}});
  ASSERT_OK(hooks.OnLoaded(weights::AttnQProj(0), proj));
  ASSERT_OK_AND_ASSIGN(Buffer & proj_buffer, proj.GetBuffer());
  const auto proj_locked = proj_buffer.Lock();
  EXPECT_THAT(proj_locked.template As<const float>(),
              Pointwise(FloatNear(0.0f), std::vector<float>{2.0f}));
}

TEST(Qwen3_5GapMessageTest, DescribesTheRemainingChunkedPrefillGap) {
  const std::string message = GatedDeltaNetGapMessage(
      Config::Qwen3_5_0_8B(), /*layer_idx=*/0, /*seq_len=*/128);
  EXPECT_THAT(message, HasSubstr("128 tokens"));
  EXPECT_THAT(message, HasSubstr("chunked delta rule"));
  EXPECT_THAT(message, HasSubstr("state [batch, 16, 128, 128]"));
}

// HF stores the depthwise conv as [conv_dim, 1, kernel]; the graph consumes
// [1, 1, kernel, conv_dim] with the taps of a channel contiguous per tap.
TEST(Qwen3_5Conv1dLayoutTest, TransposesTheHfConvWeight) {
  EXPECT_TRUE(weights::IsLinearAttnConv1d(weights::LinearAttnConv1d(5)));
  EXPECT_FALSE(weights::IsLinearAttnConv1d(weights::LinearAttnOutProj(5)));

  weights::Conv1dLayoutHooks hooks;
  // 2 channels x kernel 3: channel c, tap k holds 10 * c + k.
  TensorHandle conv(TensorInit{
      .name = "conv",
      .type = Type::kFP32,
      .shape = {2, 1, 3},
      .buffer = std::vector<float>{0.f, 1.f, 2.f, 10.f, 11.f, 12.f}});
  ASSERT_OK(hooks.OnLoaded(weights::LinearAttnConv1d(0), conv));
  EXPECT_THAT(conv.GetShape(), ::testing::ElementsAre(1, 1, 3, 2));
  ASSERT_OK_AND_ASSIGN(Buffer & buffer, conv.GetBuffer());
  const auto locked = buffer.Lock();
  EXPECT_THAT(locked.template As<const float>(),
              Pointwise(FloatNear(0.0f),
                        std::vector<float>{0.f, 10.f, 1.f, 11.f, 2.f, 12.f}));
}

TEST(Qwen3_5WeightQuantizationTest, Int8ChannelAndQ4_0FullyConnectedOnXnnpack) {
  EXPECT_TRUE(weights::IsLinearWeight(weights::AttnQProj(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::LinearAttnInProjQkv(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::MlpGateProj(0)));
  EXPECT_TRUE(weights::IsLinearWeight(weights::kEmbedTokens));
  EXPECT_TRUE(weights::IsLinearWeight(weights::kLmHead));
  EXPECT_FALSE(weights::IsLinearWeight(weights::InputLayerNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::LinearAttnConv1d(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::LinearAttnNorm(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::LinearAttnALog(0)));
  EXPECT_FALSE(weights::IsLinearWeight(weights::LinearAttnDtBias(0)));
  EXPECT_FALSE(
      weights::IsLinearWeight("model.visual.blocks.0.attn.qkv.weight"));

  constexpr int kSeq = 2;
  constexpr int kRows = 8;
  constexpr int kCols = 64;
  const std::vector<float> x_data = Random(kSeq * kCols, 101, 1.0f);
  const std::vector<float> w_data = Random(kRows * kCols, 202, 0.25f);
  TensorHandle w_fp32({.name = "w",
                       .type = Type::kFP32,
                       .shape = {kRows, kCols},
                       .buffer = w_data});

  // INT8 per-channel.
  ASSERT_OK_AND_ASSIGN(TensorHandle w_i8,
                       weights::QuantizeTensorToInt8Channel("w_i8", w_fp32));
  EXPECT_EQ(w_i8.GetType(), Type::kI8);
  ASSERT_NE(w_i8.GetQuantization(), nullptr);
  ASSERT_OK_AND_ASSIGN(
      const auto& pcq,
      w_i8.GetQuantization()->As<PerChannelAffineQuantization>());
  ASSERT_OK_AND_ASSIGN(Buffer & i8_buf, w_i8.GetBuffer());
  const auto i8_locked = i8_buf.Lock();
  const absl::Span<const int8_t> i8_span =
      i8_locked.template As<const int8_t>();
  std::vector<float> ref_i8(kSeq * kRows, 0.0f);
  for (int s = 0; s < kSeq; ++s) {
    for (int r = 0; r < kRows; ++r) {
      float acc = 0.0f;
      for (int c = 0; c < kCols; ++c) {
        acc += x_data[s * kCols + c] *
               (static_cast<float>(i8_span[r * kCols + c]) * pcq.scales[r]);
      }
      ref_i8[s * kRows + r] = acc;
    }
  }
  {
    using T = Tensor<XnnpackBackend::Tag>;
    T x({.name = "x", .type = Type::kFP32, .shape = {1, kSeq, kCols}});
    T w(w_i8);
    T out = FullyConnected(x, w);
    out.SetName("out");
    ASSERT_OK_AND_ASSIGN(const std::vector<float> got,
                         XnnpackBackend::Run({{x, x_data}}, out));
    EXPECT_THAT(got, Pointwise(FloatNear(0.15f), ref_i8));
  }

  // Q4_0 blockwise-32.
  ASSERT_OK_AND_ASSIGN(TensorHandle w_q4,
                       weights::QuantizeTensorToQ4_0("w_q4", w_fp32));
  EXPECT_EQ(w_q4.GetType(), Type::kI4);
  ASSERT_NE(w_q4.GetQuantization(), nullptr);
  ASSERT_OK_AND_ASSIGN(const auto& bwq,
                       w_q4.GetQuantization()->As<BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(Buffer & q4_buf, w_q4.GetBuffer());
  const auto q4_locked = q4_buf.Lock();
  const absl::Span<const int4_t> q4_span =
      q4_locked.template As<const int4_t>();
  std::vector<float> ref_q4(kSeq * kRows, 0.0f);
  const int blocks_per_row = kCols / weights::kQ4_0BlockSize;
  for (int s = 0; s < kSeq; ++s) {
    for (int r = 0; r < kRows; ++r) {
      float acc = 0.0f;
      for (int c = 0; c < kCols; ++c) {
        const int4_t pair = q4_span[(r * kCols + c) / 2];
        const int q = (c % 2 == 0) ? pair.a : pair.b;
        const float d =
            bwq.scales[r * blocks_per_row + c / weights::kQ4_0BlockSize];
        acc += x_data[s * kCols + c] * (static_cast<float>(q) * d);
      }
      ref_q4[s * kRows + r] = acc;
    }
  }
  {
    using T = Tensor<XnnpackBackend::Tag>;
    T x({.name = "x", .type = Type::kFP32, .shape = {1, kSeq, kCols}});
    T w(w_q4);
    T out = FullyConnected(x, w);
    out.SetName("out");
    ASSERT_OK_AND_ASSIGN(const std::vector<float> got,
                         XnnpackBackend::Run({{x, x_data}}, out));
    EXPECT_THAT(got, Pointwise(FloatNear(0.25f), ref_q4));
  }
}

TEST(Qwen35WeightsTest, GgufTextDecoderNameMappingAndSsmAHook) {
  const std::vector<std::string> gguf_names = {
      "token_embd.weight",        "output_norm.weight",
      "blk.0.attn_norm.weight",   "blk.0.post_attention_norm.weight",
      "blk.0.attn_qkv.weight",    "blk.0.attn_gate.weight",
      "blk.0.ssm_beta.weight",    "blk.0.ssm_alpha.weight",
      "blk.0.ssm_conv1d.weight",  "blk.0.ssm_a",
      "blk.0.ssm_dt.bias",        "blk.0.ssm_norm.weight",
      "blk.0.ssm_out.weight",     "blk.3.attn_q.weight",
      "blk.3.attn_k.weight",      "blk.3.attn_v.weight",
      "blk.3.attn_output.weight", "blk.3.attn_q_norm.weight",
      "blk.3.attn_k_norm.weight", "blk.3.ffn_gate.weight",
      "blk.3.ffn_up.weight",      "blk.3.ffn_down.weight",
      "v.blk.0.attn_q.weight",  // Vision tensor: ignored
  };
  const auto mapping = weights::GgufTextDecoderNameMapping(gguf_names);
  EXPECT_EQ(mapping.size(), 22u);
  EXPECT_EQ(mapping.at("token_embd.weight"), weights::kEmbedTokens);
  EXPECT_EQ(mapping.at("output_norm.weight"), weights::kFinalNorm);
  EXPECT_EQ(mapping.at("blk.0.ssm_a"), weights::LinearAttnALog(0));
  EXPECT_EQ(mapping.at("blk.0.ssm_conv1d.weight"),
            weights::LinearAttnConv1d(0));
  EXPECT_EQ(mapping.at("blk.3.attn_q.weight"), weights::AttnQProj(3));

  // Verify SsmAToALogHooks converts -exp(A_log) back to A_log so that
  // -exp(converted) recovers the GGUF ssm_a values.
  const std::vector<float> ssm_a = {-1.2940961f, -0.13117145f, -4.5f, -0.5f};
  TensorHandle t({.name = weights::LinearAttnALog(0),
                  .type = Type::kFP32,
                  .shape = {4},
                  .buffer = ssm_a});
  ASSERT_OK(weights::SsmAToALogHooks().OnLoaded(weights::LinearAttnALog(0), t));
  ASSERT_OK_AND_ASSIGN(Buffer & buf, t.GetBuffer());
  const auto locked = buf.Lock();
  const absl::Span<const float> a_log = locked.template As<const float>();
  for (size_t i = 0; i < ssm_a.size(); ++i) {
    EXPECT_THAT(-std::exp(a_log[i]), FloatNear(ssm_a[i], 1e-6f));
  }
}

TEST(Qwen35WeightsTest,
     GgufVHeadReorderSupportsInt2Block16AndSubBlockFallback) {
  auto make_i2_tensor = [](std::string name, int rows, int cols,
                           int block_size) {
    std::shared_ptr<OwningCpuBuffer> buf =
        OwningCpuBuffer::Allocate<Type::kI2>(static_cast<size_t>(rows) * cols);
    absl::Span<int2_t> packed = buf->Span<int2_t>();
    for (size_t i = 0; i < packed.size(); ++i) {
      packed[i] = int2_t{
          .a = static_cast<int8_t>((static_cast<int>(i) % 4) - 2),
          .b = static_cast<int8_t>(((static_cast<int>(i) + 1) % 4) - 2),
          .c = static_cast<int8_t>(((static_cast<int>(i) + 2) % 4) - 2),
          .d = static_cast<int8_t>(((static_cast<int>(i) + 3) % 4) - 2),
      };
    }
    const size_t num_blocks = static_cast<size_t>(rows) * (cols / block_size);
    std::vector<float> scales(num_blocks);
    std::vector<float> zps(num_blocks);
    for (size_t b = 0; b < num_blocks; ++b) {
      scales[b] = 0.25f + 0.05f * static_cast<float>(b % 7);
      zps[b] = -0.5f + 0.25f * static_cast<float>(b % 5);
    }
    return TensorHandle(TensorInit{
        .name = std::move(name),
        .type = Type::kI2,
        .shape = {rows, cols},
        .buffer = std::move(buf),
        .quantization = std::make_shared<BlockwiseQuantization>(
            std::move(scales), ZeroPoints::Float(std::move(zps)), block_size,
            /*quantized_dimension=*/0)});
  };

  auto snapshot_i2 = [](TensorHandle& t) {
    struct Snapshot {
      std::vector<int2_t> packed;
      std::vector<float> scales;
      std::vector<float> zps;
    };
    Snapshot s;
    auto buf = t.GetBuffer();
    EXPECT_OK(buf);
    if (!buf.ok()) return s;
    auto lock = buf->Lock();
    const absl::Span<const int2_t> packed = lock.As<const int2_t>();
    s.packed.assign(packed.begin(), packed.end());
    auto bq = t.GetQuantization()->As<BlockwiseQuantization>();
    EXPECT_OK(bq);
    if (!bq.ok()) return s;
    s.scales = bq->scales;
    auto zps = bq->zero_points.Data<float>();
    EXPECT_OK(zps);
    if (!zps.ok()) return s;
    s.zps = *zps;
    return s;
  };
  // Tiled-to-grouped head map for `num_k_heads = 2`, `num_v_heads = 4`:
  // `dst_head = k * 2 + r` receives `src_head = r * 2 + k`.
  constexpr int kSrcHeadForDst[4] = {0, 2, 1, 3};

  // 1. Lossless block-16 `Type::kI2` row reorder (`in_proj_z`) and column
  //    reorder (`out_proj`) with `head_v_dim = 16` divisible by `block_size =
  //    16`.
  Config fast_cfg = TinyHybridModel().config;
  fast_cfg.linear_num_key_heads = 2;
  fast_cfg.linear_num_value_heads = 4;
  fast_cfg.linear_key_head_dim = 16;
  fast_cfg.linear_value_head_dim = 16;
  weights::GgufLinearAttnVHeadOrderHooks fast_hooks(fast_cfg);

  TensorHandle in_proj_z =
      make_i2_tensor(weights::LinearAttnInProjZ(0), /*rows=*/64, /*cols=*/32,
                     /*block_size=*/16);
  const auto in_orig = snapshot_i2(in_proj_z);
  ASSERT_OK(fast_hooks.OnLoaded(weights::LinearAttnInProjZ(0), in_proj_z));
  EXPECT_EQ(in_proj_z.GetType(), Type::kI2);
  {
    const auto in_after = snapshot_i2(in_proj_z);
    ASSERT_EQ(in_after.packed.size(), in_orig.packed.size());
    ASSERT_EQ(in_after.scales.size(), in_orig.scales.size());
    ASSERT_EQ(in_after.zps.size(), in_orig.zps.size());
    constexpr int kHeadDim = 16;
    constexpr int kPackedPerRow = 32 / 4;
    constexpr int kBlocksPerRow = 32 / 16;
    for (int dst_head = 0; dst_head < 4; ++dst_head) {
      const int src_head = kSrcHeadForDst[dst_head];
      for (int d = 0; d < kHeadDim; ++d) {
        const int dst_row = dst_head * kHeadDim + d;
        const int src_row = src_head * kHeadDim + d;
        for (int p = 0; p < kPackedPerRow; ++p) {
          EXPECT_EQ(in_after.packed[dst_row * kPackedPerRow + p],
                    in_orig.packed[src_row * kPackedPerRow + p]);
        }
        for (int b = 0; b < kBlocksPerRow; ++b) {
          EXPECT_EQ(in_after.scales[dst_row * kBlocksPerRow + b],
                    in_orig.scales[src_row * kBlocksPerRow + b]);
          EXPECT_EQ(in_after.zps[dst_row * kBlocksPerRow + b],
                    in_orig.zps[src_row * kBlocksPerRow + b]);
        }
      }
    }
  }

  TensorHandle out_proj =
      make_i2_tensor(weights::LinearAttnOutProj(0), /*rows=*/32, /*cols=*/64,
                     /*block_size=*/16);
  const auto out_orig = snapshot_i2(out_proj);
  ASSERT_OK(fast_hooks.OnLoaded(weights::LinearAttnOutProj(0), out_proj));
  EXPECT_EQ(out_proj.GetType(), Type::kI2);
  {
    const auto out_after = snapshot_i2(out_proj);
    ASSERT_EQ(out_after.packed.size(), out_orig.packed.size());
    ASSERT_EQ(out_after.scales.size(), out_orig.scales.size());
    ASSERT_EQ(out_after.zps.size(), out_orig.zps.size());
    constexpr int kPackedPerHead = 16 / 4;
    constexpr int kPackedPerRow = 64 / 4;
    constexpr int kBlocksPerRow = 64 / 16;
    for (int row = 0; row < 32; ++row) {
      for (int dst_head = 0; dst_head < 4; ++dst_head) {
        const int src_head = kSrcHeadForDst[dst_head];
        for (int p = 0; p < kPackedPerHead; ++p) {
          EXPECT_EQ(
              out_after
                  .packed[row * kPackedPerRow + dst_head * kPackedPerHead + p],
              out_orig
                  .packed[row * kPackedPerRow + src_head * kPackedPerHead + p]);
        }
        EXPECT_EQ(out_after.scales[row * kBlocksPerRow + dst_head],
                  out_orig.scales[row * kBlocksPerRow + src_head]);
        EXPECT_EQ(out_after.zps[row * kBlocksPerRow + dst_head],
                  out_orig.zps[row * kBlocksPerRow + src_head]);
      }
    }
  }

  // 2. Sub-block fallback for `Type::kI2` (`head_v_dim = 8 < block_size = 16`)
  //    dequantizes, reorders, and re-quantizes to Q4_0 (`Type::kI4`).
  Config sub_cfg = fast_cfg;
  sub_cfg.linear_value_head_dim = 8;
  weights::GgufLinearAttnVHeadOrderHooks sub_hooks(sub_cfg);
  TensorHandle sub_out =
      make_i2_tensor(weights::LinearAttnOutProj(0), /*rows=*/16, /*cols=*/32,
                     /*block_size=*/16);
  const auto sub_orig = snapshot_i2(sub_out);
  ASSERT_OK(sub_hooks.OnLoaded(weights::LinearAttnOutProj(0), sub_out));
  EXPECT_EQ(sub_out.GetType(), Type::kI4);
  {
    ASSERT_OK_AND_ASSIGN(
        const BlockwiseQuantization& q4_bq,
        sub_out.GetQuantization()->As<BlockwiseQuantization>());
    ASSERT_EQ(q4_bq.block_size, 32);
    ASSERT_EQ(q4_bq.scales.size(), 16);
    ASSERT_OK_AND_ASSIGN(Buffer & q4_buf, sub_out.GetBuffer());
    auto q4_lock = q4_buf.Lock();
    const absl::Span<const int4_t> q4_packed = q4_lock.As<const int4_t>();
    ASSERT_EQ(q4_packed.size(), 16 * 16);
    for (int row = 0; row < 16; ++row) {
      const float q4_scale = q4_bq.scales[row];
      for (int dst_head = 0; dst_head < 4; ++dst_head) {
        const int src_head = kSrcHeadForDst[dst_head];
        for (int d = 0; d < 8; ++d) {
          const int dst_col = dst_head * 8 + d;
          const int src_col = src_head * 8 + d;
          const int2_t p2 = sub_orig.packed[row * (32 / 4) + src_col / 4];
          const int8_t q2_vals[4] = {p2.a, p2.b, p2.c, p2.d};
          const int src_blk = row * 2 + src_col / 16;
          const float expected = (static_cast<float>(q2_vals[src_col % 4]) -
                                  sub_orig.zps[src_blk]) *
                                 sub_orig.scales[src_blk];
          const int4_t p4 = q4_packed[row * 16 + dst_col / 2];
          const int8_t q4 = (dst_col % 2 == 0) ? p4.a : p4.b;
          const float actual = static_cast<float>(q4) * q4_scale;
          EXPECT_NEAR(actual, expected, 0.55f * q4_scale + 1e-5f)
              << "row=" << row << " dst_col=" << dst_col;
        }
      }
    }
  }

  // 3. Truncated `Type::kI2` buffer is rejected in the sub-block fallback.
  TensorHandle truncated_out(
      TensorInit{.name = weights::LinearAttnOutProj(0),
                 .type = Type::kI2,
                 .shape = {16, 32},
                 .buffer = OwningCpuBuffer::Allocate<Type::kI2>(16),
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(32, 0.25f),
                     ZeroPoints::Float(std::vector<float>(32, 0.0f)),
                     /*block_size=*/16, /*quantized_dimension=*/0)});
  EXPECT_THAT(sub_hooks.OnLoaded(weights::LinearAttnOutProj(0), truncated_out),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Qwen35GatedDeltaNetChunkTest,
     FastDecayChunkedPrefillMatchesSequentialStepsWithoutUpperTriLeak) {
  const Config cfg = TinyHybridModel().config;
  constexpr int kSeq = 16;
  const int v_heads = cfg.linear_num_value_heads;
  const int k_dim = cfg.linear_key_head_dim;
  const int v_dim = cfg.linear_value_head_dim;
  const int conv_dim = cfg.LinearConvDim();
  const int val_dim = cfg.LinearValueDim();

  const std::vector<float> qkv_data = Random(kSeq * conv_dim, 301, 1.0f);
  const std::vector<float> z_data = Random(kSeq * val_dim, 302, 1.0f);
  // Large positive `a` + `a_log = log(2000)` produces `g < -2000` per step, so
  // `-sum(g) > 3e4` across 16 steps (exceeding the old `-1e4f` bias magnitude).
  const std::vector<float> a_data(kSeq * v_heads, 2.0f);
  const std::vector<float> b_data = Random(kSeq * v_heads, 304, 1.0f);
  const std::vector<float> a_log_vec(v_heads, std::log(2000.0f));
  const std::vector<float> dt_bias_vec(v_heads, 1.0f);
  const std::vector<float> norm_vec(v_dim, 1.0f);
  const std::vector<float> init_state(v_heads * k_dim * v_dim, 0.0f);

  using T = Tensor<XnnpackBackend::Tag>;
  std::vector<float> chunk_out;
  {
    T qkv({.name = "qkv", .type = Type::kFP32, .shape = {1, kSeq, conv_dim}});
    T z({.name = "z", .type = Type::kFP32, .shape = {1, kSeq, val_dim}});
    T a({.name = "a", .type = Type::kFP32, .shape = {1, kSeq, v_heads}});
    T b({.name = "b", .type = Type::kFP32, .shape = {1, kSeq, v_heads}});
    T state_in({.name = "s",
                .type = Type::kFP32,
                .shape = {1, v_heads, k_dim, v_dim}});
    T a_log({.type = Type::kFP32, .shape = {v_heads}, .buffer = a_log_vec});
    T dt_bias({.type = Type::kFP32, .shape = {v_heads}, .buffer = dt_bias_vec});
    T norm({.type = Type::kFP32, .shape = {v_dim}, .buffer = norm_vec});
    T eps({.type = Type::kFP32,
           .shape = {1},
           .buffer = std::vector<float>{cfg.rms_norm_eps}});
    auto [o, s_out] = GatedDeltaNetRecurrent(qkv, z, a, b, state_in, a_log,
                                             dt_bias, norm, cfg, eps);
    (void)s_out;
    o.SetName("o");
    ASSERT_OK_AND_ASSIGN(chunk_out,
                         XnnpackBackend::Run({{qkv, qkv_data},
                                              {z, z_data},
                                              {a, a_data},
                                              {b, b_data},
                                              {state_in, init_state}},
                                             o));
  }
  for (float v : chunk_out) {
    ASSERT_TRUE(std::isfinite(v));
  }

  // Step-by-step `seq_len = 1` causal reference.
  std::vector<float> seq_out;
  seq_out.reserve(chunk_out.size());
  std::vector<float> cur_state = init_state;
  for (int t = 0; t < kSeq; ++t) {
    T qkv({.name = "qkv", .type = Type::kFP32, .shape = {1, 1, conv_dim}});
    T z({.name = "z", .type = Type::kFP32, .shape = {1, 1, val_dim}});
    T a({.name = "a", .type = Type::kFP32, .shape = {1, 1, v_heads}});
    T b({.name = "b", .type = Type::kFP32, .shape = {1, 1, v_heads}});
    T state_in({.name = "s",
                .type = Type::kFP32,
                .shape = {1, v_heads, k_dim, v_dim}});
    T a_log({.type = Type::kFP32, .shape = {v_heads}, .buffer = a_log_vec});
    T dt_bias({.type = Type::kFP32, .shape = {v_heads}, .buffer = dt_bias_vec});
    T norm({.type = Type::kFP32, .shape = {v_dim}, .buffer = norm_vec});
    T eps({.type = Type::kFP32,
           .shape = {1},
           .buffer = std::vector<float>{cfg.rms_norm_eps}});
    auto [o, s_out] = GatedDeltaNetRecurrent(qkv, z, a, b, state_in, a_log,
                                             dt_bias, norm, cfg, eps);
    o.SetName("o");
    s_out.SetName("s_out");
    std::vector<float> qkv_t(qkv_data.begin() + t * conv_dim,
                             qkv_data.begin() + (t + 1) * conv_dim);
    std::vector<float> z_t(z_data.begin() + t * val_dim,
                           z_data.begin() + (t + 1) * val_dim);
    std::vector<float> a_t(a_data.begin() + t * v_heads,
                           a_data.begin() + (t + 1) * v_heads);
    std::vector<float> b_t(b_data.begin() + t * v_heads,
                           b_data.begin() + (t + 1) * v_heads);
    ASSERT_OK_AND_ASSIGN(
        const std::vector<float> step_o,
        XnnpackBackend::Run(
            {{qkv, qkv_t}, {z, z_t}, {a, a_t}, {b, b_t}, {state_in, cur_state}},
            o));
    ASSERT_OK_AND_ASSIGN(
        cur_state,
        XnnpackBackend::Run(
            {{qkv, qkv_t}, {a, a_t}, {b, b_t}, {state_in, cur_state}}, s_out));
    seq_out.insert(seq_out.end(), step_o.begin(), step_o.end());
  }
  EXPECT_THAT(chunk_out, Pointwise(FloatNear(1e-4f), seq_out));
}

}  // namespace
}  // namespace litert::tensor::models::qwen3_5
