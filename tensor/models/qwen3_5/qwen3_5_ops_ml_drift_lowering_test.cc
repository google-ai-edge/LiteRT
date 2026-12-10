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

// Device-free checks of how the Qwen3.5 Gated DeltaNet op lowers to ML Drift
// GPU operations for different GPU APIs (synthetic `GpuInfo`).

#include <cstddef>
#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_conversion.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/datatypes.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_ops.h"
#include "tensor/models/qwen3_5/qwen3_5_ops_ml_drift.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3_5 {
namespace {

using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::Not;

using TensorMLD = Tensor<MlDriftMixinTag>;

ml_drift::GpuInfo WebGpuInfo(int max_storage_buffers) {
  ml_drift::GpuInfo info;
  info.gpu_api = ml_drift::GpuApi::kWebGpu;
  info.webgpu_info.max_storage_buffers_per_shader_stage = max_storage_buffers;
  return info;
}

ml_drift::GpuInfo OpenClInfo() {
  ml_drift::GpuInfo info;
  info.gpu_api = ml_drift::GpuApi::kOpenCl;
  return info;
}

TensorMLD Constant(std::vector<int> shape, float value) {
  size_t n = 1;
  for (int d : shape) n *= d;
  return TensorMLD({.type = Type::kFP32,
                    .shape = std::move(shape),
                    .buffer = std::vector<float>(n, value)});
}

// Names of the GPU nodes of `GatedDeltaNetConvRecurrent` with separate `a` /
// `b` inputs (the fused conv kernel binds 12 storage buffers: qkv,
// conv_state_in, conv_filter, a, b, a_log, dt_bias; q_norm, k_norm, v_out,
// gates, conv_state_out) lowered for `gpu_info` and `storage_type`.
absl::StatusOr<std::vector<std::string>> GdnNodeNames(
    const ml_drift::GpuInfo& gpu_info,
    ml_drift::TensorStorageType storage_type =
        ml_drift::TensorStorageType::kBuffer) {
  constexpr int kSeq = 4;
  constexpr int kHeads = 4;
  constexpr int kHeadDim = 32;
  constexpr int kKernel = 4;
  Config cfg;
  cfg.linear_num_key_heads = kHeads;
  cfg.linear_num_value_heads = kHeads;
  cfg.linear_key_head_dim = kHeadDim;
  cfg.linear_value_head_dim = kHeadDim;
  cfg.linear_conv_kernel_dim = kKernel;
  cfg.rms_norm_eps = 1e-6f;
  const int conv_dim = cfg.LinearConvDim();
  TensorMLD mixed_qkv({.type = Type::kFP32, .shape = {1, kSeq, conv_dim}});
  TensorMLD conv_state(
      {.type = Type::kFP32, .shape = {1, kKernel - 1, conv_dim}});
  TensorMLD z({.type = Type::kFP32, .shape = {1, kSeq, kHeads * kHeadDim}});
  TensorMLD a({.type = Type::kFP32, .shape = {1, kSeq, kHeads}});
  TensorMLD b({.type = Type::kFP32, .shape = {1, kSeq, kHeads}});
  TensorMLD state(
      {.type = Type::kFP32, .shape = {1, kHeads, kHeadDim, kHeadDim}});
  auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
      mixed_qkv, conv_state, Constant({1, 1, kKernel, conv_dim}, 0.1f), z, a, b,
      state, Constant({kHeads}, 0.5f), Constant({kHeads}, 0.1f),
      Constant({kHeadDim}, 1.0f), cfg, Constant({1}, 1e-6f));

  ml_drift::GpuModelBuilder builder(
      gpu_info, {}, ml_drift::CalculationsPrecision::kF32, storage_type);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat32;
  const std::vector<TensorMLD> outputs = {o, conv_state_out, state_out};
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto handles, AppendGpuModelBuilder(ctx, absl::MakeConstSpan(outputs)));
  std::vector<ml_drift::ValueId> input_ids;
  for (const TensorMLD& t : {mixed_qkv, conv_state, z, a, b, state}) {
    input_ids.push_back(handles.at(t.GetRaw()).id);
  }
  std::vector<ml_drift::ValueId> output_ids;
  for (const TensorMLD& t : outputs) {
    output_ids.push_back(handles.at(t.GetRaw()).id);
  }
  ml_drift::GpuModel model;
  LRT_TENSOR_RETURN_IF_ERROR(
      builder.GetGpuModel(input_ids, output_ids, &model));
  std::vector<std::string> names;
  for (const ml_drift::GpuNode& node : model.nodes) names.push_back(node.name);
  return names;
}

TEST(GatedDeltaNetLoweringTest, SplitsGatesOnlyAboveTheWebGpuLimits) {
  ASSERT_OK_AND_ASSIGN(const std::vector<std::string> opencl,
                       GdnNodeNames(OpenClInfo()));
  ASSERT_THAT(opencl, Contains("gdn_conv_prep_qk_gates"));
  EXPECT_THAT(opencl, Not(Contains("gdn_prep_gates_only")));

  for (int limit : {8, 11}) {
    ASSERT_OK_AND_ASSIGN(const std::vector<std::string> split,
                         GdnNodeNames(WebGpuInfo(limit)));
    EXPECT_THAT(split, Contains("gdn_conv_prep_qk_gates")) << limit;
    EXPECT_THAT(split, Contains("gdn_prep_gates_only")) << limit;
  }
  for (int limit : {12, 16}) {
    ASSERT_OK_AND_ASSIGN(const std::vector<std::string> fused,
                         GdnNodeNames(WebGpuInfo(limit)));
    EXPECT_THAT(fused, Contains("gdn_conv_prep_qk_gates")) << limit;
    EXPECT_THAT(fused, Not(Contains("gdn_prep_gates_only"))) << limit;
  }

  // Texture-backed destinations: 5 storage textures exceed WebGPU's minimum
  // per-stage limit of 4 even when the storage-buffer limit is not reached.
  ASSERT_OK_AND_ASSIGN(
      const std::vector<std::string> textures,
      GdnNodeNames(WebGpuInfo(16), ml_drift::TensorStorageType::kTexture2D));
  EXPECT_THAT(textures, Contains("gdn_prep_gates_only"));
}

TEST(GatedDeltaNetLoweringTest, SigmoidGateLowersToChunkedPrefillOnMetal) {
  struct LoweredGdnCode {
    std::string scan;
    std::string post_norm;
  };
  auto lower_gdn = [](const ml_drift::GpuInfo& gpu_info, int head_dim,
                      bool sigmoid_gate) -> absl::StatusOr<LoweredGdnCode> {
    constexpr int kSeq = 128;
    constexpr int kHeads = 4;
    constexpr int kKernel = 4;
    Config cfg;
    cfg.linear_num_key_heads = 2;
    cfg.linear_num_value_heads = kHeads;
    cfg.linear_key_head_dim = head_dim;
    cfg.linear_value_head_dim = head_dim;
    cfg.linear_conv_kernel_dim = kKernel;
    cfg.rms_norm_eps = 1e-6f;
    const int conv_dim = cfg.LinearConvDim();

    TensorMLD mixed_qkv({.type = Type::kFP32, .shape = {1, kSeq, conv_dim}});
    TensorMLD conv_state(
        {.type = Type::kFP32, .shape = {1, kKernel - 1, conv_dim}});
    TensorMLD z({.type = Type::kFP32, .shape = {1, kSeq, kHeads * head_dim}});
    TensorMLD a({.type = Type::kFP32, .shape = {1, kSeq, kHeads}});
    TensorMLD b({.type = Type::kFP32, .shape = {1, kSeq, kHeads}});
    TensorMLD state(
        {.type = Type::kFP32, .shape = {1, kHeads, head_dim, head_dim}});
    auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
        mixed_qkv, conv_state, Constant({1, 1, kKernel, conv_dim}, 0.1f), z, a,
        b, state, Constant({kHeads}, 0.5f), Constant({kHeads}, 0.1f),
        Constant({head_dim}, 1.0f), cfg, Constant({1}, 1e-6f), sigmoid_gate);

    ml_drift::GpuModelBuilder builder(gpu_info, {},
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    MlDriftBuildContext ctx;
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat16;
    const std::vector<TensorMLD> outputs = {o, conv_state_out, state_out};
    LRT_TENSOR_ASSIGN_OR_RETURN(
        auto handles, AppendGpuModelBuilder(ctx, absl::MakeConstSpan(outputs)));
    std::vector<ml_drift::ValueId> input_ids;
    for (const TensorMLD& t : {mixed_qkv, conv_state, z, a, b, state}) {
      input_ids.push_back(handles.at(t.GetRaw()).id);
    }
    std::vector<ml_drift::ValueId> output_ids;
    for (const TensorMLD& t : outputs) {
      output_ids.push_back(handles.at(t.GetRaw()).id);
    }
    ml_drift::GpuModel model;
    LRT_TENSOR_RETURN_IF_ERROR(
        builder.GetGpuModel(input_ids, output_ids, &model));
    std::vector<std::string> names;
    LoweredGdnCode result;
    for (const ml_drift::GpuNode& node : model.nodes) {
      names.push_back(node.name);
      if (node.name == "gdn_chunk_scan" && node.gpu_operation) {
        result.scan = node.gpu_operation->code_;
      }
      if (node.name == "gdn_post_rmsnorm_gate" && node.gpu_operation) {
        result.post_norm = node.gpu_operation->code_;
      }
    }
    EXPECT_THAT(names, Contains("gdn_conv_prep_qk_gates"));
    EXPECT_THAT(names, Contains("gdn_post_rmsnorm_gate"));
    if (head_dim == 128) {
      EXPECT_THAT(names, Contains("gdn_chunk_prep"));
      EXPECT_THAT(names, Contains("gdn_chunk_scan"));
    }
    return result;
  };

  // MSL 2.0+ is required for `PerformSyncThreadsSelector` to lower SubGroup
  // syncs into `simdgroup_barrier`, so set `kMetal2_0` explicitly to exercise
  // the `metal_wave32` guard.
  ml_drift::GpuInfo generic_metal;
  generic_metal.gpu_api = ml_drift::GpuApi::kMetal;
  generic_metal.metal_info.language_version =
      ml_drift::MetalLanguageVersion::kMetal2_0;

  ml_drift::GpuInfo apple_metal = generic_metal;
  apple_metal.vendor = ml_drift::GpuVendor::kApple;

  ml_drift::GpuInfo apple_simulator = apple_metal;
  apple_simulator.metal_info.is_simulator = true;

  for (const bool sigmoid_gate : {false, true}) {
    // v_slices == 32 (head_dim == 128) vectorized gate path.
    ASSERT_OK_AND_ASSIGN(
        const LoweredGdnCode vec_code,
        lower_gdn(generic_metal, /*head_dim=*/128, sigmoid_gate));
    EXPECT_THAT(vec_code.scan,
                HasSubstr("threadgroup_barrier(mem_flags::mem_threadgroup)"));
    EXPECT_THAT(vec_code.scan, Not(HasSubstr("simdgroup_barrier")));
    ASSERT_FALSE(vec_code.post_norm.empty());
    if (sigmoid_gate) {
      EXPECT_THAT(vec_code.post_norm,
                  HasSubstr("float4(1.0f) / (float4(1.0f) + exp(-z_val[j]))"));
      EXPECT_THAT(vec_code.post_norm, Not(HasSubstr("z_val[j] / (")));
    } else {
      EXPECT_THAT(vec_code.post_norm, HasSubstr("z_val[j] / ("));
    }

    // v_slices != 32 (head_dim == 32) scalar gate path.
    ASSERT_OK_AND_ASSIGN(
        const LoweredGdnCode scalar_code,
        lower_gdn(generic_metal, /*head_dim=*/32, sigmoid_gate));
    ASSERT_FALSE(scalar_code.post_norm.empty());
    if (sigmoid_gate) {
      EXPECT_THAT(scalar_code.post_norm,
                  HasSubstr("float4(1.0f) / (float4(1.0f) + exp(-z_val))"));
      EXPECT_THAT(scalar_code.post_norm, Not(HasSubstr("z_val / (")));
    } else {
      EXPECT_THAT(scalar_code.post_norm, HasSubstr("z_val / ("));
    }
  }

  // Real Apple Metal uses `simdgroup_barrier`, while iOS Simulator falls back
  // to `threadgroup_barrier`.
  ASSERT_OK_AND_ASSIGN(const LoweredGdnCode apple_code,
                       lower_gdn(apple_metal, /*head_dim=*/128, true));
  EXPECT_THAT(apple_code.scan,
              HasSubstr("simdgroup_barrier(mem_flags::mem_threadgroup)"));

  ASSERT_OK_AND_ASSIGN(const LoweredGdnCode sim_code,
                       lower_gdn(apple_simulator, /*head_dim=*/128, true));
  EXPECT_THAT(sim_code.scan,
              HasSubstr("threadgroup_barrier(mem_flags::mem_threadgroup)"));
  EXPECT_THAT(sim_code.scan, Not(HasSubstr("simdgroup_barrier")));
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name)) prev_ = prev;
    if (value != nullptr) {
      setenv(name, value, /*overwrite=*/1);
    } else {
      unsetenv(name);
    }
  }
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

ml_drift::GpuInfo Apple7Metal(ml_drift::MetalLanguageVersion msl) {
  ml_drift::GpuInfo info;
  info.gpu_api = ml_drift::GpuApi::kMetal;
  info.vendor = ml_drift::GpuVendor::kApple;
  info.apple_info.gpu_family = ml_drift::AppleInfo::Family::kApple7;
  info.metal_info.language_version = msl;
  info.metal_info.max_work_group_size_x = 1024;
  info.metal_info.max_work_group_size_y = 1024;
  info.metal_info.max_work_group_size_z = 64;
  return info;
}

struct LoweredGdnResult {
  std::vector<std::string> names;
  std::string chunk_scan;
  std::string fused_decode;
  std::string post_norm;
};

absl::StatusOr<LoweredGdnResult> LowerGdnForConfig(
    const ml_drift::GpuInfo& gpu_info, int seq_len, int head_dim,
    bool sigmoid_gate, ml_drift::CalculationsPrecision precision) {
  constexpr int kHeads = 4;
  constexpr int kKernel = 4;
  Config cfg;
  cfg.linear_num_key_heads = 2;
  cfg.linear_num_value_heads = kHeads;
  cfg.linear_key_head_dim = head_dim;
  cfg.linear_value_head_dim = head_dim;
  cfg.linear_conv_kernel_dim = kKernel;
  cfg.rms_norm_eps = 1e-6f;
  const int conv_dim = cfg.LinearConvDim();

  TensorMLD mixed_qkv({.type = Type::kFP32, .shape = {1, seq_len, conv_dim}});
  TensorMLD conv_state(
      {.type = Type::kFP32, .shape = {1, kKernel - 1, conv_dim}});
  TensorMLD z({.type = Type::kFP32, .shape = {1, seq_len, kHeads * head_dim}});
  TensorMLD a({.type = Type::kFP32, .shape = {1, seq_len, kHeads}});
  TensorMLD b({.type = Type::kFP32, .shape = {1, seq_len, kHeads}});
  TensorMLD state(
      {.type = Type::kFP32, .shape = {1, kHeads, head_dim, head_dim}});
  auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
      mixed_qkv, conv_state, Constant({1, 1, kKernel, conv_dim}, 0.1f), z, a, b,
      state, Constant({kHeads}, 0.5f), Constant({kHeads}, 0.1f),
      Constant({head_dim}, 1.0f), cfg, Constant({1}, 1e-6f), sigmoid_gate);

  ml_drift::GpuModelBuilder builder(gpu_info, {}, precision,
                                    ml_drift::TensorStorageType::kBuffer);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = precision == ml_drift::CalculationsPrecision::kF16
                               ? ml_drift::DataType::kFloat16
                               : ml_drift::DataType::kFloat32;
  const std::vector<TensorMLD> outputs = {o, conv_state_out, state_out};
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto handles, AppendGpuModelBuilder(ctx, absl::MakeConstSpan(outputs)));
  std::vector<ml_drift::ValueId> input_ids;
  for (const TensorMLD& t : {mixed_qkv, conv_state, z, a, b, state}) {
    input_ids.push_back(handles.at(t.GetRaw()).id);
  }
  std::vector<ml_drift::ValueId> output_ids;
  for (const TensorMLD& t : outputs) {
    output_ids.push_back(handles.at(t.GetRaw()).id);
  }
  ml_drift::GpuModel model;
  LRT_TENSOR_RETURN_IF_ERROR(
      builder.GetGpuModel(input_ids, output_ids, &model));
  LoweredGdnResult res;
  for (const ml_drift::GpuNode& node : model.nodes) {
    res.names.push_back(node.name);
    if (node.name == "gdn_chunk_scan" && node.gpu_operation) {
      res.chunk_scan = node.gpu_operation->code_;
    } else if (node.name == "gdn_recurrence_post_norm_fused" &&
               node.gpu_operation) {
      res.fused_decode = node.gpu_operation->code_;
    } else if (node.name == "gdn_post_rmsnorm_gate" && node.gpu_operation) {
      res.post_norm = node.gpu_operation->code_;
    }
  }
  return res;
}

TEST(GatedDeltaNetLoweringTest, ChunkScanWaveMatrixSelectionAndFallbacks) {
  const ml_drift::GpuInfo apple7_msl23 =
      Apple7Metal(ml_drift::MetalLanguageVersion::kMetal2_3);

  // Apple7+ MSL 2.3+ FP16 graph selects WaveMatrix with `half` matrix inputs.
  ASSERT_OK_AND_ASSIGN(
      const LoweredGdnResult f16_wm,
      LowerGdnForConfig(apple7_msl23, /*seq_len=*/128, /*head_dim=*/128,
                        /*sigmoid_gate=*/false,
                        ml_drift::CalculationsPrecision::kF16));
  EXPECT_THAT(f16_wm.chunk_scan, HasSubstr("s_sh4[512]"));
  EXPECT_THAT(f16_wm.chunk_scan, HasSubstr("work_h4"));

  // FP32 graph selects WaveMatrix with `float` matrix inputs.
  ASSERT_OK_AND_ASSIGN(
      const LoweredGdnResult f32_wm,
      LowerGdnForConfig(apple7_msl23, /*seq_len=*/128, /*head_dim=*/128,
                        /*sigmoid_gate=*/false,
                        ml_drift::CalculationsPrecision::kF32));
  EXPECT_THAT(f32_wm.chunk_scan, HasSubstr("s_sh4[512]"));
  EXPECT_THAT(f32_wm.chunk_scan, Not(HasSubstr("work_h4")));

  // `LRT_GDN_CHUNK_WM_FP32=1` forces FP32 WaveMatrix on an FP16 graph, while
  // `=0` keeps FP16 WaveMatrix.
  {
    ScopedEnv wm_fp32("LRT_GDN_CHUNK_WM_FP32", "1");
    ASSERT_OK_AND_ASSIGN(
        const LoweredGdnResult forced_f32,
        LowerGdnForConfig(apple7_msl23, /*seq_len=*/128, /*head_dim=*/128,
                          /*sigmoid_gate=*/false,
                          ml_drift::CalculationsPrecision::kF16));
    EXPECT_THAT(forced_f32.chunk_scan, HasSubstr("s_sh4[512]"));
    EXPECT_THAT(forced_f32.chunk_scan, Not(HasSubstr("work_h4")));
  }
  {
    ScopedEnv wm_fp32_off("LRT_GDN_CHUNK_WM_FP32", "0");
    ASSERT_OK_AND_ASSIGN(
        const LoweredGdnResult still_f16,
        LowerGdnForConfig(apple7_msl23, /*seq_len=*/128, /*head_dim=*/128,
                          /*sigmoid_gate=*/false,
                          ml_drift::CalculationsPrecision::kF16));
    EXPECT_THAT(still_f16.chunk_scan, HasSubstr("s_sh4[512]"));
    EXPECT_THAT(still_f16.chunk_scan, HasSubstr("work_h4"));
  }

  // Fallback on MSL < 2.3.
  ASSERT_OK_AND_ASSIGN(
      const LoweredGdnResult msl22,
      LowerGdnForConfig(Apple7Metal(ml_drift::MetalLanguageVersion::kMetal2_2),
                        /*seq_len=*/128, /*head_dim=*/128,
                        /*sigmoid_gate=*/false,
                        ml_drift::CalculationsPrecision::kF16));
  EXPECT_THAT(msl22.chunk_scan, Not(HasSubstr("s_sh4[512]")));

  // Fallback on iOS Simulator.
  ml_drift::GpuInfo sim = apple7_msl23;
  sim.metal_info.is_simulator = true;
  ASSERT_OK_AND_ASSIGN(
      const LoweredGdnResult sim_res,
      LowerGdnForConfig(sim, /*seq_len=*/128, /*head_dim=*/128,
                        /*sigmoid_gate=*/false,
                        ml_drift::CalculationsPrecision::kF16));
  EXPECT_THAT(sim_res.chunk_scan, Not(HasSubstr("s_sh4[512]")));

  // `LRT_GDN_CHUNK_NO_WM=1` disables WaveMatrix, while `=0` keeps it enabled.
  {
    ScopedEnv no_wm("LRT_GDN_CHUNK_NO_WM", "1");
    ASSERT_OK_AND_ASSIGN(
        const LoweredGdnResult disabled,
        LowerGdnForConfig(apple7_msl23, /*seq_len=*/128, /*head_dim=*/128,
                          /*sigmoid_gate=*/false,
                          ml_drift::CalculationsPrecision::kF16));
    EXPECT_THAT(disabled.chunk_scan, Not(HasSubstr("s_sh4[512]")));
  }
  {
    ScopedEnv no_wm_zero("LRT_GDN_CHUNK_NO_WM", "0");
    ASSERT_OK_AND_ASSIGN(
        const LoweredGdnResult enabled,
        LowerGdnForConfig(apple7_msl23, /*seq_len=*/128, /*head_dim=*/128,
                          /*sigmoid_gate=*/false,
                          ml_drift::CalculationsPrecision::kF16));
    EXPECT_THAT(enabled.chunk_scan, HasSubstr("s_sh4[512]"));
  }
}

TEST(GatedDeltaNetLoweringTest, DecodePostNormFusionSelectionAndFallbacks) {
  const ml_drift::GpuInfo apple7_msl23 =
      Apple7Metal(ml_drift::MetalLanguageVersion::kMetal2_3);

  for (const bool sigmoid_gate : {false, true}) {
    ASSERT_OK_AND_ASSIGN(
        const LoweredGdnResult fused,
        LowerGdnForConfig(apple7_msl23, /*seq_len=*/1, /*head_dim=*/128,
                          sigmoid_gate, ml_drift::CalculationsPrecision::kF16));
    EXPECT_THAT(fused.names, Contains("gdn_recurrence_post_norm_fused"));
    EXPECT_THAT(fused.names, Not(Contains("gdn_post_rmsnorm_gate")));
    ASSERT_FALSE(fused.fused_decode.empty());
    if (sigmoid_gate) {
      EXPECT_THAT(fused.fused_decode,
                  HasSubstr("float4(1.0f) / (float4(1.0f) + exp(-z_val))"));
      EXPECT_THAT(fused.fused_decode, Not(HasSubstr("z_val / (")));
    } else {
      EXPECT_THAT(fused.fused_decode, HasSubstr("z_val / ("));
    }
  }

  // iOS Simulator falls back to unfused recurrence + post-norm.
  ml_drift::GpuInfo sim = apple7_msl23;
  sim.metal_info.is_simulator = true;
  ASSERT_OK_AND_ASSIGN(
      const LoweredGdnResult sim_res,
      LowerGdnForConfig(sim, /*seq_len=*/1, /*head_dim=*/128,
                        /*sigmoid_gate=*/false,
                        ml_drift::CalculationsPrecision::kF16));
  EXPECT_THAT(sim_res.names, Not(Contains("gdn_recurrence_post_norm_fused")));
  EXPECT_THAT(sim_res.names, Contains("gdn_post_rmsnorm_gate"));

  // `LRT_GDN_FUSE_DECODE_POST_NORM=0` disables fusion.
  ScopedEnv disable_fuse("LRT_GDN_FUSE_DECODE_POST_NORM", "0");
  ASSERT_OK_AND_ASSIGN(
      const LoweredGdnResult unfused,
      LowerGdnForConfig(apple7_msl23, /*seq_len=*/1, /*head_dim=*/128,
                        /*sigmoid_gate=*/false,
                        ml_drift::CalculationsPrecision::kF16));
  EXPECT_THAT(unfused.names, Not(Contains("gdn_recurrence_post_norm_fused")));
  EXPECT_THAT(unfused.names, Contains("gdn_post_rmsnorm_gate"));
}

}  // namespace
}  // namespace litert::tensor::models::qwen3_5
