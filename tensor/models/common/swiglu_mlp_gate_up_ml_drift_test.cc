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

// ML Drift parity of the fused `SwiGluMlpGateUp` (SwiGLU and GeGLU) on both
// lowerings: the 1-input kernel over concatenated gate / up projections and
// the 2-input epilogue linked into the later projection.

#include <stdlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/source_location.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_conversion.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/common/transformer_ops_graph.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/common/weight_map.h"
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/ml_drift_cl_model_runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"

namespace litert::tensor::models::common {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::FloatNear;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Pointwise;
using Runner = CompiledMlDriftModelRunner<MlDriftClBackend>;
using TensorMLD = Tensor<MlDriftMixinTag>;

constexpr int kTokens = 3;
constexpr int kHidden = 8;
constexpr int kInter = 16;

float Swish(float v) { return v / (1.0f + std::exp(-v)); }

float TanhGelu(float v) {
  return 0.5f * v *
         (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
}

// `act(x * gate^T) * (x * up^T)` with `up` dequantized by `up_scales`.
std::vector<float> Reference(const std::vector<float>& x,
                             const std::vector<float>& gate,
                             const std::vector<float>& up,
                             const std::vector<float>& up_scales,
                             float (*act)(float)) {
  std::vector<float> out(kTokens * kInter);
  for (int t = 0; t < kTokens; ++t) {
    for (int o = 0; o < kInter; ++o) {
      float g = 0.0f;
      float u = 0.0f;
      for (int i = 0; i < kHidden; ++i) {
        g += x[t * kHidden + i] * gate[o * kHidden + i];
        u += x[t * kHidden + i] * up[o * kHidden + i] * up_scales[o];
      }
      out[t * kInter + o] = act(g) * u;
    }
  }
  return out;
}

// Runs `SwiGluMlpGateUp` on ML Drift. With `int8_up`, `up_proj` is a
// per-channel INT8 weight, so the projections can't be concatenated and the
// op takes the 2-input epilogue lowering.
absl::StatusOr<std::vector<float>> RunGateUp(
    const std::vector<float>& x, const std::vector<float>& gate,
    const std::vector<int8_t>& up_q, const std::vector<float>& up_scales,
    bool int8_up, FFNActivation activation,
    ml_drift::CalculationsPrecision precision =
        ml_drift::CalculationsPrecision::kF32) {
  TensorMLD in(
      {.name = "x", .type = Type::kFP32, .shape = {1, kTokens, kHidden}});
  TensorMLD gate_proj({.name = "gate_proj",
                       .type = Type::kFP32,
                       .shape = {kInter, kHidden},
                       .buffer = gate});
  TensorMLD up_proj = TensorHandle::Invalid();
  if (int8_up) {
    up_proj = TensorMLD(
        {.name = "up_proj",
         .type = Type::kI8,
         .shape = {kInter, kHidden},
         .buffer = up_q,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             up_scales, std::vector<int64_t>{}, /*quantized_dimension=*/0)});
  } else {
    std::vector<float> up(up_q.size());
    for (int i = 0; i < static_cast<int>(up.size()); ++i) {
      up[i] = up_q[i] * up_scales[i / kHidden];
    }
    up_proj = TensorMLD({.name = "up_proj",
                         .type = Type::kFP32,
                         .shape = {kInter, kHidden},
                         .buffer = std::move(up)});
  }
  TensorMLD out = SwiGluMlpGateUp(in, gate_proj, up_proj, activation);
  out.SetName("y");
  Runner runner({in}, {out}, precision);
  LRT_TENSOR_RETURN_IF_ERROR(runner.BuildModel());
  TensorMLD fed({.name = "x",
                 .type = Type::kFP32,
                 .shape = {1, kTokens, kHidden},
                 .buffer = x});
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput("x", fed));
  LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
  return runner.GetFloatOutput("y");
}

TEST(SwiGluMlpGateUpMlDriftTest, MatchesReferenceOnBothLowerings) {
  // Large inputs push the GeGLU `tanh` argument far beyond the range where an
  // unclamped `tanh` can overflow on some GPUs.
  const std::vector<float> x =
      SyntheticRandom(kTokens * kHidden, /*seed=*/51, /*scale=*/8.0f);
  const std::vector<float> gate =
      SyntheticRandom(kInter * kHidden, /*seed=*/52, /*scale=*/2.0f);
  std::vector<int8_t> up_q(kInter * kHidden);
  for (int i = 0; i < static_cast<int>(up_q.size()); ++i) {
    up_q[i] = static_cast<int8_t>((i * 37) % 255 - 127);
  }
  std::vector<float> up_scales(kInter);
  for (int o = 0; o < kInter; ++o) up_scales[o] = 0.002f * (o + 1);
  std::vector<float> up(up_q.begin(), up_q.end());

  for (const FFNActivation activation :
       {FFNActivation::kSwish, FFNActivation::kGeluApproximate}) {
    const std::vector<float> expected =
        Reference(x, gate, up, up_scales,
                  activation == FFNActivation::kSwish ? &Swish : &TanhGelu);
    for (const bool int8_up : {false, true}) {
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          const std::vector<float> actual,
          RunGateUp(x, gate, up_q, up_scales, int8_up, activation));
      for (const float v : actual) EXPECT_TRUE(std::isfinite(v));
      EXPECT_THAT(actual, Pointwise(FloatNear(2e-3f), expected))
          << "activation " << static_cast<int>(activation) << ", int8_up "
          << int8_up;
    }
  }
}

bool DeviceSupportsFp16() {
  MlDriftClBackend::Environment env;
  return MlDriftClBackend::InitEnvironment(&env).ok() &&
         env.IsSupported(ml_drift::CalculationsPrecision::kF16);
}

TEST(SwiGluMlpGateUpMlDriftTest, ClampsLargeFp16OutputsToAvoidInf) {
  if (!DeviceSupportsFp16()) {
    GTEST_SKIP() << "OpenCL device does not support kF16 precision.";
  }
  // Large positive inputs make `act(gate) * up` exceed the FP16 max (65504);
  // outputs must clamp to [-65504, 65504] rather than becoming +-inf.
  const std::vector<float> x(kTokens * kHidden, 20.0f);
  const std::vector<float> gate(kInter * kHidden, 1.0f);
  const std::vector<int8_t> up_q(kInter * kHidden, 100);
  const std::vector<float> up_scales(kInter, 0.05f);

  for (const FFNActivation activation :
       {FFNActivation::kSwish, FFNActivation::kGeluApproximate}) {
    for (const bool int8_up : {false, true}) {
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          const std::vector<float> actual,
          RunGateUp(x, gate, up_q, up_scales, int8_up, activation,
                    ml_drift::CalculationsPrecision::kF16));
      ASSERT_FALSE(actual.empty());
      for (const float v : actual) {
        EXPECT_TRUE(std::isfinite(v));
        EXPECT_LE(std::fabs(v), 65504.0f);
      }
    }
  }
}

TEST(SwiGluMlpGateUpMlDriftTest, GqaQkvPrepRespectsRopeProportion) {
  constexpr int kSeqLen = 2;
  constexpr int kNumHeads = 2;
  constexpr int kNumKvHeads = 1;
  constexpr float kEps = 1e-6f;
  // Use non-identity cos/sin across every rotary channel so rotating any
  // stationary channel corrupts the output and fails the check.
  constexpr float kCos = 0.6f;
  constexpr float kSin = 0.8f;

  auto manual_prep = [&](const std::vector<float>& raw,
                         const std::vector<float>& norm, int heads,
                         int head_dim, float rope_proportion) {
    const int half = head_dim / 2;
    const int rope_angles =
        rope_proportion >= 1.0f
            ? half
            : (rope_proportion > 0.0f
                   ? static_cast<int>(rope_proportion *
                                      static_cast<float>(half))
                   : 0);
    std::vector<float> out(heads * kSeqLen * head_dim);
    for (int t = 0; t < kSeqLen; ++t) {
      for (int h = 0; h < heads; ++h) {
        const float* src = raw.data() + (t * heads + h) * head_dim;
        float sum_sq = 0.0f;
        for (int d = 0; d < head_dim; ++d) sum_sq += src[d] * src[d];
        const float inv_rms =
            1.0f / std::sqrt(sum_sq / static_cast<float>(head_dim) + kEps);
        float* dst = out.data() + (h * kSeqLen + t) * head_dim;
        for (int d = 0; d < head_dim; ++d) dst[d] = src[d] * inv_rms * norm[d];
        for (int d = 0; d < rope_angles; ++d) {
          const float x0 = dst[d];
          const float x1 = dst[d + half];
          dst[d] = x0 * kCos - x1 * kSin;
          dst[d + half] = x1 * kCos + x0 * kSin;
        }
      }
    }
    return out;
  };

  // Exercises both fast workgroup paths (head_dim 64 -> 1 pair, 512 -> 2 pairs)
  // and the generic fallback path (head_dim 16).
  for (const int head_dim : {16, 64, 512}) {
    const std::vector<float> q_raw_data =
        SyntheticRandom(kSeqLen * kNumHeads * head_dim, /*seed=*/61, 1.0f);
    const std::vector<float> k_raw_data =
        SyntheticRandom(kSeqLen * kNumKvHeads * head_dim, /*seed=*/62, 1.0f);
    const std::vector<float> v_raw_data =
        SyntheticRandom(kSeqLen * kNumKvHeads * head_dim, /*seed=*/63, 1.0f);
    const std::vector<float> q_norm_data =
        SyntheticRandom(head_dim, /*seed=*/64, 0.5f);
    const std::vector<float> k_norm_data =
        SyntheticRandom(head_dim, /*seed=*/65, 0.5f);
    const std::vector<float> cos_data(kSeqLen * head_dim, kCos);
    const std::vector<float> sin_data(kSeqLen * head_dim, kSin);

    for (const float rope_proportion : {0.0f, 0.25f, 0.75f}) {
      TensorMLD q_raw({.name = "q_raw",
                       .type = Type::kFP32,
                       .shape = {1, kSeqLen, kNumHeads * head_dim}});
      TensorMLD k_raw({.name = "k_raw",
                       .type = Type::kFP32,
                       .shape = {1, kSeqLen, kNumKvHeads * head_dim}});
      TensorMLD v_raw({.name = "v_raw",
                       .type = Type::kFP32,
                       .shape = {1, kSeqLen, kNumKvHeads * head_dim}});
      TensorMLD q_norm({.name = "q_norm",
                        .type = Type::kFP32,
                        .shape = {head_dim},
                        .buffer = q_norm_data});
      TensorMLD k_norm({.name = "k_norm",
                        .type = Type::kFP32,
                        .shape = {head_dim},
                        .buffer = k_norm_data});
      TensorMLD cos_t({.name = "cos",
                       .type = Type::kFP32,
                       .shape = {1, 1, kSeqLen, head_dim},
                       .buffer = cos_data});
      TensorMLD sin_t({.name = "sin",
                       .type = Type::kFP32,
                       .shape = {1, 1, kSeqLen, head_dim},
                       .buffer = sin_data});
      TensorMLD eps_t({.name = "eps",
                       .type = Type::kFP32,
                       .shape = {1},
                       .buffer = std::vector<float>{kEps}});
      auto prep = GqaQkvPrep(
          q_raw, k_raw, v_raw, q_norm, k_norm, cos_t, sin_t, eps_t, /*batch=*/1,
          kSeqLen, kNumHeads, kNumKvHeads, head_dim, /*rotary_dim=*/head_dim,
          /*gated_q_proj=*/false, kEps, {.rope_proportion = rope_proportion});
      prep.q.SetName("q_out");
      prep.k.SetName("k_out");
      prep.v.SetName("v_out");

      Runner runner({q_raw, k_raw, v_raw}, {prep.q, prep.k, prep.v},
                    ml_drift::CalculationsPrecision::kF32);
      ASSERT_OK(runner.BuildModel());
      TensorMLD q_fed({.name = "q_raw",
                       .type = Type::kFP32,
                       .shape = {1, kSeqLen, kNumHeads * head_dim},
                       .buffer = q_raw_data});
      TensorMLD k_fed({.name = "k_raw",
                       .type = Type::kFP32,
                       .shape = {1, kSeqLen, kNumKvHeads * head_dim},
                       .buffer = k_raw_data});
      TensorMLD v_fed({.name = "v_raw",
                       .type = Type::kFP32,
                       .shape = {1, kSeqLen, kNumKvHeads * head_dim},
                       .buffer = v_raw_data});
      ASSERT_OK(runner.SetInput("q_raw", q_fed));
      ASSERT_OK(runner.SetInput("k_raw", k_fed));
      ASSERT_OK(runner.SetInput("v_raw", v_fed));
      ASSERT_OK(runner.Run());
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<float> q_out,
                                      runner.GetFloatOutput("q_out"));
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const std::vector<float> k_out,
                                      runner.GetFloatOutput("k_out"));
      EXPECT_THAT(q_out, Pointwise(FloatNear(1e-4f),
                                   manual_prep(q_raw_data, q_norm_data,
                                               kNumHeads, head_dim,
                                               rope_proportion)))
          << "head_dim=" << head_dim << " rope_proportion=" << rope_proportion;
      EXPECT_THAT(k_out, Pointwise(FloatNear(1e-4f),
                                   manual_prep(k_raw_data, k_norm_data,
                                               kNumKvHeads, head_dim,
                                               rope_proportion)))
          << "head_dim=" << head_dim << " rope_proportion=" << rope_proportion;
    }
  }
}

// Runs uncached `GqaSdpaGate` prefill on ML Drift over a banded causal
// sliding-window `mask`, passing `sliding_window` as the tile-skipping hint.
absl::StatusOr<std::vector<float>> RunSlidingWindowPrefillSdpa(
    int sliding_window, int seq_len, int num_heads, int num_kv_heads,
    int head_dim, const std::vector<float>& q_data,
    const std::vector<float>& k_data, const std::vector<float>& v_data,
    const std::vector<float>& mask_data) {
  TensorMLD q({.name = "q",
               .type = Type::kFP32,
               .shape = {1, num_heads, seq_len, head_dim}});
  TensorMLD k({.name = "k",
               .type = Type::kFP32,
               .shape = {1, num_kv_heads, seq_len, head_dim}});
  TensorMLD v({.name = "v",
               .type = Type::kFP32,
               .shape = {1, num_kv_heads, seq_len, head_dim}});
  TensorMLD mask({.name = "mask",
                  .type = Type::kFP32,
                  .shape = {1, 1, seq_len, seq_len},
                  .buffer = mask_data});
  const TensorMLD none = TensorHandle::Invalid();
  TensorMLD out = GqaSdpaGate(
      q, k, v, none, none, mask, none, /*batch=*/1, seq_len, num_heads,
      num_kv_heads, head_dim,
      /*scale=*/1.0f / std::sqrt(static_cast<float>(head_dim)), sliding_window);
  out.SetName("attn");
  Runner runner({q, k, v}, {out}, ml_drift::CalculationsPrecision::kF32);
  LRT_TENSOR_RETURN_IF_ERROR(runner.BuildModel());
  TensorMLD q_fed({.name = "q",
                   .type = Type::kFP32,
                   .shape = {1, num_heads, seq_len, head_dim},
                   .buffer = q_data});
  TensorMLD k_fed({.name = "k",
                   .type = Type::kFP32,
                   .shape = {1, num_kv_heads, seq_len, head_dim},
                   .buffer = k_data});
  TensorMLD v_fed({.name = "v",
                   .type = Type::kFP32,
                   .shape = {1, num_kv_heads, seq_len, head_dim},
                   .buffer = v_data});
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput("q", q_fed));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput("k", k_fed));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput("v", v_fed));
  LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
  return runner.GetFloatOutput("attn");
}

// Skipping the key tiles that a sliding-window mask hides entirely (in later
// query tiles, `first_tile > 0`) doesn't change the result.
TEST(SwiGluMlpGateUpMlDriftTest, FlashPrefillSlidingWindowSkipsMaskedTiles) {
  constexpr int kSeqLen = 64;
  constexpr int kNumHeads = 2;
  constexpr int kNumKvHeads = 1;
  constexpr int kHeadDim = 64;
  const std::vector<float> q =
      SyntheticRandom(kNumHeads * kSeqLen * kHeadDim, /*seed=*/71, 1.0f);
  const std::vector<float> k =
      SyntheticRandom(kNumKvHeads * kSeqLen * kHeadDim, /*seed=*/72, 1.0f);
  const std::vector<float> v =
      SyntheticRandom(kNumKvHeads * kSeqLen * kHeadDim, /*seed=*/73, 1.0f);
  for (const int window : {1, 5, 13}) {
    std::vector<float> mask(kSeqLen * kSeqLen, -1e9f);
    for (int t = 0; t < kSeqLen; ++t) {
      for (int j = std::max(0, t - window + 1); j <= t; ++j) {
        mask[t * kSeqLen + j] = 0.0f;
      }
    }
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const std::vector<float> skipped,
        RunSlidingWindowPrefillSdpa(window, kSeqLen, kNumHeads, kNumKvHeads,
                                    kHeadDim, q, k, v, mask));
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const std::vector<float> full,
        RunSlidingWindowPrefillSdpa(/*sliding_window=*/0, kSeqLen, kNumHeads,
                                    kNumKvHeads, kHeadDim, q, k, v, mask));
    for (const float value : skipped) EXPECT_TRUE(std::isfinite(value));
    EXPECT_THAT(skipped, Pointwise(FloatNear(1e-4f), full))
        << "sliding_window=" << window;
  }
}

struct CpuBuilderState {
  ml_drift::GpuModelBuilder builder;
  MlDriftBuildContext ctx;

  CpuBuilderState()
      : builder(ml_drift::GpuInfo(), {}, ml_drift::CalculationsPrecision::kF32,
                ml_drift::TensorStorageType::kBuffer) {
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat32;
  }
};

ml_drift::GpuModelBuilder::TensorHandle MakeLinearHandle(
    ml_drift::GpuModelBuilder& builder, int channels) {
  ml_drift::TensorDescriptor desc(ml_drift::DataType::kFloat32,
                                  ml_drift::TensorStorageType::kBuffer,
                                  ml_drift::Layout::kLinear);
  desc.SetBHWCShape(ml_drift::BHWC(1, 1, 1, channels));
  return builder.AddTensor(desc);
}

TEST(TransformerOpsMlDriftValidationTest,
     SparseMoeGatedMlpRejectsMismatchedOutAndOverflow) {
  auto build_moe = [&](const Shape& in_shape, const Shape& out_shape,
                       int hidden_size, int moe_inter,
                       bool linear_out = false) -> absl::Status {
    CpuBuilderState state;
    auto op = std::make_shared<graph::SparseMoeGatedMlpOperation>();
    RegisterMixins<MlDriftMixinTag>(op);
    op->num_experts = 1;
    op->num_experts_per_tok = 1;
    op->hidden_size = hidden_size;
    op->moe_intermediate_size = moe_inter;

    TensorMLD input({.type = Type::kFP32, .shape = in_shape});
    TensorMLD router({.type = Type::kFP32, .shape = {1, hidden_size}});
    TensorMLD gate({.type = Type::kFP32, .shape = {moe_inter, hidden_size}});
    TensorMLD up({.type = Type::kFP32, .shape = {moe_inter, hidden_size}});
    TensorMLD down({.type = Type::kFP32, .shape = {hidden_size, moe_inter}});
    op->inputs = {input.GetRaw(), router.GetRaw(), gate.GetRaw(), up.GetRaw(),
                  down.GetRaw()};
    TensorHandle out = AddOutput(op, absl::SourceLocation::current());
    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & out_info,
                                graph::GetInfo(out.GetRaw()));
    out_info.shape = out_shape;
    out_info.type = Type::kFP32;
    if (linear_out) {
      state.ctx.graph_tensor_to_handle.insert(
          {out.GetRaw(), MakeLinearHandle(state.builder, hidden_size)});
    }
    return AppendGpuModelBuilder(state.ctx, {out}).status();
  };

  EXPECT_THAT(build_moe({1, 1, 4}, {1, 2, 4}, 4, 4),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_moe({1, 1, 4}, {1, 1, 4}, 4, 4, /*linear_out=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_moe({1, 1, 4}, {1, 1, 4}, 4, 1 << 30),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_moe({1, 1, 1 << 30}, {1, 1, 1 << 30}, 1 << 30, 4),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TransformerOpsMlDriftValidationTest,
     PerLayerInputPrepRejectsBadDimsAndLinearLayout) {
  auto build_ple = [&](const Shape& out_shape, const Shape& norm_shape,
                       bool linear_proj = false) -> absl::Status {
    CpuBuilderState state;
    auto op = std::make_shared<graph::PerLayerInputPrepOperation>();
    RegisterMixins<MlDriftMixinTag>(op);
    op->num_layers = 1;
    op->ple_dim = 4;
    op->hidden_size = 4;

    TensorMLD proj({.type = Type::kFP32, .shape = {1, 1, 4}});
    TensorMLD ple_in({.type = Type::kFP32, .shape = {1, 1, 4}});
    TensorMLD norm_scale({.type = Type::kFP32,
                          .shape = norm_shape,
                          .buffer = std::vector<float>{1.f, 1.f, 1.f, 1.f}});
    op->inputs = {proj.GetRaw(), ple_in.GetRaw(), norm_scale.GetRaw()};
    TensorHandle out = AddOutput(op, absl::SourceLocation::current());
    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & out_info,
                                graph::GetInfo(out.GetRaw()));
    out_info.shape = out_shape;
    out_info.type = Type::kFP32;
    if (linear_proj) {
      state.ctx.graph_tensor_to_handle.insert(
          {proj.GetRaw(), MakeLinearHandle(state.builder, 4)});
    }
    return AppendGpuModelBuilder(state.ctx, {out}).status();
  };

  EXPECT_THAT(build_ple({1, 1, 4}, {0, 1, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_ple({0, 1, 4}, {4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_ple({1, 1, 4}, {4}, /*linear_proj=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TransformerOpsMlDriftValidationTest,
     PleGateSliceMulRejectsBadDimsOffsetAndLinearLayout) {
  auto build_slice = [&](const Shape& out_shape, int layer_idx, int ple_dim,
                         bool linear_ple = false) -> absl::Status {
    CpuBuilderState state;
    auto op = std::make_shared<graph::PleGateSliceMulOperation>();
    RegisterMixins<MlDriftMixinTag>(op);
    op->layer_idx = layer_idx;
    op->ple_dim = ple_dim;

    TensorMLD fc_gate({.type = Type::kFP32, .shape = out_shape});
    TensorMLD ple_all({.type = Type::kFP32, .shape = {1, 1, 8}});
    op->inputs = {fc_gate.GetRaw(), ple_all.GetRaw()};
    TensorHandle out = AddOutput(op, absl::SourceLocation::current());
    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & out_info,
                                graph::GetInfo(out.GetRaw()));
    out_info.shape = out_shape;
    out_info.type = Type::kFP32;
    if (linear_ple) {
      state.ctx.graph_tensor_to_handle.insert(
          {ple_all.GetRaw(), MakeLinearHandle(state.builder, 8)});
    }
    return AppendGpuModelBuilder(state.ctx, {out}).status();
  };

  EXPECT_THAT(build_slice({1, 1, 8}, 1 << 30, 8),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_slice({1, -1, 8}, 0, 8),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_slice({1, 1, 8}, 0, 8, /*linear_ple=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TransformerOpsMlDriftValidationTest, GqaQkvPrepAndSdpaRejectGridOverflow) {
  {
    CpuBuilderState state;
    auto op = std::make_shared<graph::GqaQkvPrepOperation>();
    RegisterMixins<MlDriftMixinTag>(op);
    op->num_heads = 1;
    op->num_kv_heads = 1;
    op->head_dim = 128;
    op->rotary_dim = 128;
    op->q_only = true;
    const int batch = 1 << 26;
    const int seq_len = 2;
    TensorMLD q_raw({.type = Type::kFP32, .shape = {batch, seq_len, 128}});
    TensorMLD q_norm({.type = Type::kFP32, .shape = {128}});
    TensorMLD cos_t({.type = Type::kFP32, .shape = {1, seq_len, 128}});
    TensorMLD sin_t({.type = Type::kFP32, .shape = {1, seq_len, 128}});
    op->inputs = {q_raw.GetRaw(), q_norm.GetRaw(), cos_t.GetRaw(),
                  sin_t.GetRaw()};
    TensorHandle q_out = AddOutput(op, absl::SourceLocation::current());
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(graph::TensorInformation & out_info,
                                    graph::GetInfo(q_out.GetRaw()));
    out_info.shape = {batch, 1, seq_len, 128};
    out_info.type = Type::kFP32;
    EXPECT_THAT(AppendGpuModelBuilder(state.ctx, {q_out}),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }

  auto build_sdpa = [&](int batch, int seq_len, int k_len,
                        bool disable_d128 = false) -> absl::Status {
    CpuBuilderState state;
    if (disable_d128) {
      ml_drift::GpuInfo adreno_840;
      adreno_840.gpu_api = ml_drift::GpuApi::kOpenCl;
      adreno_840.vendor = ml_drift::GpuVendor::kQualcomm;
      adreno_840.adreno_info.adreno_gpu = ml_drift::AdrenoGpu::kAdreno840;
      adreno_840.opencl_info.max_work_group_size_x = 1024;
      adreno_840.opencl_info.max_work_group_size_y = 1024;
      adreno_840.opencl_info.max_work_group_size_z = 64;
      adreno_840.opencl_info.max_work_group_total_size = 1024;
      state.builder = ml_drift::GpuModelBuilder(
          adreno_840, {}, ml_drift::CalculationsPrecision::kF32,
          ml_drift::TensorStorageType::kBuffer);
    }
    auto op = std::make_shared<graph::GqaSdpaGateOperation>();
    RegisterMixins<MlDriftMixinTag>(op);
    op->num_heads = 1;
    op->num_kv_heads = 1;
    op->head_dim = 128;
    TensorMLD q({.type = Type::kFP32, .shape = {batch, 1, seq_len, 128}});
    TensorMLD k({.type = Type::kFP32, .shape = {batch, 1, k_len, 128}});
    TensorMLD v({.type = Type::kFP32, .shape = {batch, 1, k_len, 128}});
    TensorMLD mask({.type = Type::kFP32, .shape = {1, 1, seq_len, k_len}});
    op->inputs = {q.GetRaw(), k.GetRaw(), v.GetRaw(), mask.GetRaw()};
    TensorHandle out = AddOutput(op, absl::SourceLocation::current());
    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & out_info,
                                graph::GetInfo(out.GetRaw()));
    out_info.shape = {batch, seq_len, 128};
    out_info.type = Type::kFP32;
    return AppendGpuModelBuilder(state.ctx, {out}).status();
  };

  EXPECT_THAT(build_sdpa(1 << 25, 1, 128),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_sdpa(1 << 24, 1, 128, /*disable_d128=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_sdpa(1 << 26, 2, 4),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(build_sdpa(1, 1, std::numeric_limits<int>::max()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(TransformerOpsMlDriftValidationTest,
     GqaSdpaGateInlineQPrepRejectsInvalidRopeParameters) {
  constexpr int kHeadDim = 16;
  auto build_inline_q_prep_sdpa = [](int rotary_dim,
                                     float rope_proportion) -> absl::Status {
    CpuBuilderState state;
    auto op = std::make_shared<graph::GqaSdpaGateOperation>();
    RegisterMixins<MlDriftMixinTag>(op);
    op->num_heads = 1;
    op->num_kv_heads = 1;
    op->head_dim = kHeadDim;
    op->inline_q_prep = true;
    op->rotary_dim = rotary_dim;
    op->rope_proportion = rope_proportion;
    TensorMLD q_raw({.type = Type::kFP32, .shape = {1, 1, kHeadDim}});
    TensorMLD k({.type = Type::kFP32, .shape = {1, 1, 1, kHeadDim}});
    TensorMLD v({.type = Type::kFP32, .shape = {1, 1, 1, kHeadDim}});
    TensorMLD mask({.type = Type::kFP32, .shape = {1, 1, 1, 1}});
    TensorMLD q_norm({.type = Type::kFP32, .shape = {kHeadDim}});
    TensorMLD cos({.type = Type::kFP32, .shape = {1, 1, kHeadDim}});
    TensorMLD sin({.type = Type::kFP32, .shape = {1, 1, kHeadDim}});
    op->inputs = {q_raw.GetRaw(),  k.GetRaw(),   v.GetRaw(),  mask.GetRaw(),
                  q_norm.GetRaw(), cos.GetRaw(), sin.GetRaw()};
    TensorHandle out = AddOutput(op, absl::SourceLocation::current());
    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & out_info,
                                graph::GetInfo(out.GetRaw()));
    out_info.shape = {1, 1, kHeadDim};
    out_info.type = Type::kFP32;
    return AppendGpuModelBuilder(state.ctx, {out}).status();
  };

  // `rotary_dim` must be a multiple of 8.
  EXPECT_THAT(
      build_inline_q_prep_sdpa(/*rotary_dim=*/12,
                               /*rope_proportion=*/1.0f),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("rotary_dim=12")));
  // `rope_proportion` must be in `[0, 1]` (and not NaN).
  for (const float bad : {-0.25f, 1.5f, std::nanf("")}) {
    EXPECT_THAT(build_inline_q_prep_sdpa(kHeadDim, bad),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("rope_proportion")))
        << bad;
  }
}

// Sets an environment variable while in scope, then restores its prior value.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* prior = getenv(name); prior != nullptr) {
      prior_value_ = prior;
    }
    setenv(name, value, /*overwrite=*/1);
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
  ~ScopedEnv() {
    if (prior_value_.has_value()) {
      setenv(name_, prior_value_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_);
    }
  }

 private:
  const char* name_;
  std::optional<std::string> prior_value_;
};

// An Intel OpenCL GPU whose native 16-lane subgroups can be required with
// `cl_intel_required_subgroup_size`.
ml_drift::GpuInfo IntelOpenClGpuInfo() {
  ml_drift::GpuInfo info;
  info.gpu_api = ml_drift::GpuApi::kOpenCl;
  info.vendor = ml_drift::GpuVendor::kIntel;
  info.supported_wave_sizes = {8, 16, 32};
  info.opencl_info.extensions = {"cl_intel_subgroups",
                                 "cl_intel_required_subgroup_size"};
  info.opencl_info.max_work_group_size_x = 1024;
  info.opencl_info.max_work_group_size_y = 1024;
  info.opencl_info.max_work_group_size_z = 64;
  info.opencl_info.max_work_group_total_size = 1024;
  return info;
}

// Returns the kernel code of a one-token `GqaSdpaGate` decode over 4 keys
// (`num_heads` query heads and 1 KV head of `head_dim`) built for `gpu_info`.
absl::StatusOr<std::string> BuildDecodeSdpaCode(
    const ml_drift::GpuInfo& gpu_info, int head_dim, bool inline_q_prep,
    int num_heads = 1) {
  constexpr int kKvLen = 4;
  auto op = std::make_shared<graph::GqaSdpaGateOperation>();
  RegisterMixins<MlDriftMixinTag>(op);
  op->num_heads = num_heads;
  op->num_kv_heads = 1;
  op->head_dim = head_dim;
  op->scale = 1.0f;
  op->inline_q_prep = inline_q_prep;
  op->rotary_dim = head_dim;
  const Shape q_shape = inline_q_prep ? Shape{1, 1, num_heads * head_dim}
                                      : Shape{1, num_heads, 1, head_dim};
  std::vector<TensorMLD> inputs = {
      TensorMLD({.type = Type::kFP32, .shape = q_shape}),
      TensorMLD({.type = Type::kFP32, .shape = {1, 1, kKvLen, head_dim}}),
      TensorMLD({.type = Type::kFP32, .shape = {1, 1, kKvLen, head_dim}}),
      TensorMLD({.type = Type::kFP32, .shape = {1, 1, 1, kKvLen}})};
  if (inline_q_prep) {
    inputs.push_back(TensorMLD({.type = Type::kFP32, .shape = {head_dim}}));
    inputs.push_back(
        TensorMLD({.type = Type::kFP32, .shape = {1, 1, head_dim}}));
    inputs.push_back(
        TensorMLD({.type = Type::kFP32, .shape = {1, 1, head_dim}}));
  }
  for (const TensorMLD& input : inputs) {
    op->inputs.push_back(input.GetRaw());
  }
  TensorMLD out(AddOutput(op, absl::SourceLocation::current()));
  LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & out_info,
                              graph::GetInfo(out.GetRaw()));
  out_info.shape = {1, 1, num_heads * head_dim};
  out_info.type = Type::kFP32;

  ml_drift::GpuModelBuilder builder(gpu_info, {},
                                    ml_drift::CalculationsPrecision::kF32,
                                    ml_drift::TensorStorageType::kBuffer);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat32;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto handles, AppendGpuModelBuilder(ctx, {out}));
  std::vector<ml_drift::GpuModelBuilder::ValueId> input_ids;
  for (const TensorMLD& input : inputs) {
    input_ids.push_back(handles.at(input.GetRaw()).id);
  }
  ml_drift::GpuModel model;
  LRT_TENSOR_RETURN_IF_ERROR(
      builder.GetGpuModel(input_ids, {handles.at(out.GetRaw()).id}, &model));
  if (model.nodes.size() != 1) {
    return absl::InternalError(absl::StrCat(
        "Expected one decode SDPA node, got ", model.nodes.size()));
  }
  return model.nodes[0].gpu_operation->code_;
}

// On Intel OpenCL with `cl_intel_required_subgroup_size`, decode SDPA forces
// native 16-lane subgroups, sums each subgroup with `sub_group_reduce_add`, and
// only exchanges the two subgroup sums of each head through local memory.
TEST(TransformerOpsMlDriftValidationTest,
     IntelDecodeSdpaUses16LaneSubgroupReductions) {
  struct Case {
    int head_dim;
    bool inline_q_prep;
    int num_heads;
    const char* expected_red;
  };
  // `head_dim = 256` lets the decode kernel fuse the inline Q prep;
  // `num_heads = 2` exercises multi-head GQA grouping (`g * 2 + sg` and
  // `buf = heads * 2`).
  for (const Case& tc : {
           Case{128, false, 1, "__local float4 red[4];"},
           Case{256, true, 1, "__local float4 red[4];"},
           Case{256, true, 2, "__local float4 red[8];"},
       }) {
    LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
        const std::string code,
        BuildDecodeSdpaCode(IntelOpenClGpuInfo(), tc.head_dim, tc.inline_q_prep,
                            tc.num_heads));
    EXPECT_THAT(code, HasSubstr("intel_reqd_sub_group_size(16)"))
        << tc.head_dim << "/" << tc.inline_q_prep << "/" << tc.num_heads;
    EXPECT_THAT(code, HasSubstr("sub_group_reduce_add"))
        << tc.head_dim << "/" << tc.inline_q_prep << "/" << tc.num_heads;
    EXPECT_THAT(code, HasSubstr(tc.expected_red))
        << tc.head_dim << "/" << tc.inline_q_prep << "/" << tc.num_heads;
    EXPECT_THAT(code, Not(HasSubstr("r += 32")))
        << tc.head_dim << "/" << tc.inline_q_prep << "/" << tc.num_heads;
    if (tc.inline_q_prep) {
      EXPECT_THAT(code, HasSubstr("qsq_sg_0"))
          << tc.head_dim << "/" << tc.num_heads;
      if (tc.num_heads == 2) {
        EXPECT_THAT(code, HasSubstr("qsq_sg_1"));
        EXPECT_THAT(code, HasSubstr("buf = 4;"));
        EXPECT_THAT(code, HasSubstr("buf = 4 - buf;"));
      }
    }
  }
}

// Without `cl_intel_required_subgroup_size`, on CLVK, or with
// `LRT_SDPA_DECODE_WAVE=0`, Intel decode SDPA keeps the 32-lane local memory
// reduction.
TEST(TransformerOpsMlDriftValidationTest,
     IntelDecodeSdpaFallsBackToLocalMemoryReduction) {
  const auto uses_local_memory_reduction =
      AllOf(Not(HasSubstr("intel_reqd_sub_group_size")),
            HasSubstr("__local float4 red[64];"));
  ml_drift::GpuInfo no_required_size = IntelOpenClGpuInfo();
  no_required_size.opencl_info.extensions = {"cl_intel_subgroups"};
  EXPECT_THAT(BuildDecodeSdpaCode(no_required_size, /*head_dim=*/128,
                                  /*inline_q_prep=*/false),
              IsOkAndHolds(uses_local_memory_reduction));
  ml_drift::GpuInfo clvk = IntelOpenClGpuInfo();
  clvk.opencl_info.platform_version = "clvk";
  EXPECT_THAT(BuildDecodeSdpaCode(clvk, /*head_dim=*/128,
                                  /*inline_q_prep=*/false),
              IsOkAndHolds(uses_local_memory_reduction));
  const ScopedEnv disable_wave("LRT_SDPA_DECODE_WAVE", "0");
  EXPECT_THAT(BuildDecodeSdpaCode(IntelOpenClGpuInfo(), /*head_dim=*/128,
                                  /*inline_q_prep=*/false),
              IsOkAndHolds(uses_local_memory_reduction));
}

absl::Status PrepareGqaQkvPrepWithKvWrite(int seq_len, int kv_cache_capacity,
                                          const Shape& kv_pos_shape,
                                          const Shape& k_cache_shape,
                                          const Shape& v_cache_shape) {
  constexpr int kHeads = 1;
  constexpr int kKvHeads = 1;
  constexpr int kHeadDim = 4;
  TensorMLD q_raw({.type = Type::kFP32, .shape = {1, seq_len, kHeadDim}});
  TensorMLD k_raw({.type = Type::kFP32, .shape = {1, seq_len, kHeadDim}});
  TensorMLD v_raw({.type = Type::kFP32, .shape = {1, seq_len, kHeadDim}});
  TensorMLD q_norm({.type = Type::kFP32, .shape = {kHeadDim}});
  TensorMLD k_norm({.type = Type::kFP32, .shape = {kHeadDim}});
  TensorMLD cos({.type = Type::kFP32, .shape = {1, seq_len, kHeadDim}});
  TensorMLD sin({.type = Type::kFP32, .shape = {1, seq_len, kHeadDim}});
  TensorMLD kv_pos({.type = Type::kI32, .shape = kv_pos_shape});

  auto op = std::make_shared<graph::GqaQkvPrepOperation>();
  RegisterMixins<MlDriftMixinTag>(op);
  op->num_heads = kHeads;
  op->num_kv_heads = kKvHeads;
  op->head_dim = kHeadDim;
  op->rotary_dim = kHeadDim;
  op->write_kv_cache = true;
  op->kv_cache_capacity = kv_cache_capacity;
  op->kv_cache_ring_buffer = true;
  op->inputs = {q_raw.GetRaw(),  k_raw.GetRaw(),  v_raw.GetRaw(),
                q_norm.GetRaw(), k_norm.GetRaw(), cos.GetRaw(),
                sin.GetRaw(),    kv_pos.GetRaw()};

  auto out_group = graph::NewTensorGroup(5, absl::SourceLocation::current());
  op->outputs_group = out_group;
  out_group->producer = op;
  out_group->tensor_infos[0].shape = {1, kHeads, seq_len, kHeadDim};
  out_group->tensor_infos[0].type = Type::kFP32;
  out_group->tensor_infos[1].shape = {1, kKvHeads, seq_len, kHeadDim};
  out_group->tensor_infos[1].type = Type::kFP32;
  out_group->tensor_infos[2].shape = {1, kKvHeads, seq_len, kHeadDim};
  out_group->tensor_infos[2].type = Type::kFP32;
  out_group->tensor_infos[3].shape = k_cache_shape;
  out_group->tensor_infos[3].type = Type::kFP32;
  out_group->tensor_infos[4].shape = v_cache_shape;
  out_group->tensor_infos[4].type = Type::kFP32;

  TensorMLD q_out(graph::GetTensor(0, out_group));
  TensorMLD k_out(graph::GetTensor(1, out_group));
  TensorMLD v_out(graph::GetTensor(2, out_group));
  TensorMLD k_cache_out(graph::GetTensor(3, out_group));
  TensorMLD v_cache_out(graph::GetTensor(4, out_group));

  Runner runner({q_raw, k_raw, v_raw, q_norm, k_norm, cos, sin, kv_pos},
                {q_out, k_out, v_out, k_cache_out, v_cache_out});
  return runner.Prepare();
}

TEST(SwiGluMlpGateUpMlDriftTest, GqaQkvPrepValidatesKvCacheWriteOperands) {
  EXPECT_OK(PrepareGqaQkvPrepWithKvWrite(
      /*seq_len=*/1, /*kv_cache_capacity=*/4, {1, 1, 1, 4}, {1, 1, 4, 4},
      {1, 1, 4, 4}));
  EXPECT_THAT(PrepareGqaQkvPrepWithKvWrite(
                  /*seq_len=*/2, /*kv_cache_capacity=*/4, {1, 1, 1, 4},
                  {1, 1, 4, 4}, {1, 1, 4, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PrepareGqaQkvPrepWithKvWrite(
                  /*seq_len=*/1, /*kv_cache_capacity=*/0, {1, 1, 1, 4},
                  {1, 1, 4, 4}, {1, 1, 4, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PrepareGqaQkvPrepWithKvWrite(
                  /*seq_len=*/1, /*kv_cache_capacity=*/4, {1, 1, 1, 0},
                  {1, 1, 4, 4}, {1, 1, 4, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PrepareGqaQkvPrepWithKvWrite(
                  /*seq_len=*/1, /*kv_cache_capacity=*/4, {1, 1, 1, 4},
                  {1, 1, 3, 4}, {1, 1, 4, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(PrepareGqaQkvPrepWithKvWrite(
                  /*seq_len=*/1, /*kv_cache_capacity=*/4, {1, 1, 1, 4},
                  {1, 1, 4, 4}, {1, 1, 3, 4}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::tensor::models::common
