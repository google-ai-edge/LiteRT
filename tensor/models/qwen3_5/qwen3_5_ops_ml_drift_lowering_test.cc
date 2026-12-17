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
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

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

  {
    // Disable the 1-dispatch conv+recurrence+post_norm fusion to cover the
    // 2-dispatch `gdn_recurrence_post_norm_fused` fallback.
    ScopedEnv disable_conv_fuse("LRT_GDN_FUSE_DECODE_CONV", "0");
    for (const bool sigmoid_gate : {false, true}) {
      ASSERT_OK_AND_ASSIGN(
          const LoweredGdnResult fused,
          LowerGdnForConfig(apple7_msl23, /*seq_len=*/1, /*head_dim=*/128,
                            sigmoid_gate,
                            ml_drift::CalculationsPrecision::kF16));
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
  }

  // Disabling `LRT_GDN_FUSE_DECODE_CONV` covers the
  // `gdn_recurrence_post_norm_fused` fallback on iOS Simulator and when
  // `LRT_GDN_FUSE_DECODE_POST_NORM=0`.
  ScopedEnv disable_conv_fuse("LRT_GDN_FUSE_DECODE_CONV", "0");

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

  // Disabling both fusions falls back to `gdn_post_rmsnorm_gate`.
  ScopedEnv disable_fuse("LRT_GDN_FUSE_DECODE_POST_NORM", "0");
  ASSERT_OK_AND_ASSIGN(
      const LoweredGdnResult unfused,
      LowerGdnForConfig(apple7_msl23, /*seq_len=*/1, /*head_dim=*/128,
                        /*sigmoid_gate=*/false,
                        ml_drift::CalculationsPrecision::kF16));
  EXPECT_THAT(unfused.names, Not(Contains("gdn_recurrence_post_norm_fused")));
  EXPECT_THAT(unfused.names, Contains("gdn_post_rmsnorm_gate"));
}

TEST(GatedDeltaNetLoweringTest, FusesDecodeConvRecurrencePostNormSinglePass) {
  struct DecodeLowered {
    std::vector<std::string> names;
    std::string fused_code;
  };
  auto lower_decode = [](const ml_drift::GpuInfo& gpu_info, bool sigmoid_gate,
                         bool fuse_ab =
                             false) -> absl::StatusOr<DecodeLowered> {
    constexpr int kSeq = 1;
    constexpr int kKHeads = 2;
    constexpr int kVHeads = 4;
    constexpr int kHeadDim = 128;
    constexpr int kKernel = 4;
    Config cfg;
    cfg.linear_num_key_heads = kKHeads;
    cfg.linear_num_value_heads = kVHeads;
    cfg.linear_key_head_dim = kHeadDim;
    cfg.linear_value_head_dim = kHeadDim;
    cfg.linear_conv_kernel_dim = kKernel;
    cfg.rms_norm_eps = 1e-6f;
    const int conv_dim = cfg.LinearConvDim();

    TensorMLD mixed_qkv({.type = Type::kFP32, .shape = {1, kSeq, conv_dim}});
    TensorMLD conv_state(
        {.type = Type::kFP32, .shape = {1, kKernel - 1, conv_dim}});
    TensorMLD z({.type = Type::kFP32, .shape = {1, kSeq, kVHeads * kHeadDim}});
    TensorMLD a_in({.type = Type::kFP32, .shape = {1, kSeq, kVHeads}});
    TensorMLD b_in({.type = Type::kFP32, .shape = {1, kSeq, kVHeads}});
    TensorMLD ab_in({.type = Type::kFP32, .shape = {1, kSeq, 2 * kVHeads}});
    TensorMLD a = fuse_ab ? ab_in : a_in;
    TensorMLD b = fuse_ab ? ab_in : b_in;
    TensorMLD state(
        {.type = Type::kFP32, .shape = {1, kVHeads, kHeadDim, kHeadDim}});
    auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
        mixed_qkv, conv_state, Constant({1, 1, kKernel, conv_dim}, 0.1f), z, a,
        b, state, Constant({kVHeads}, 0.5f), Constant({kVHeads}, 0.1f),
        Constant({kHeadDim}, 1.0f), cfg, Constant({1}, 1e-6f), sigmoid_gate);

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
    std::vector<TensorMLD> inputs = {mixed_qkv, conv_state, z};
    if (fuse_ab) {
      inputs.push_back(ab_in);
    } else {
      inputs.push_back(a_in);
      inputs.push_back(b_in);
    }
    inputs.push_back(state);
    for (const TensorMLD& t : inputs) {
      input_ids.push_back(handles.at(t.GetRaw()).id);
    }
    std::vector<ml_drift::ValueId> output_ids;
    for (const TensorMLD& t : outputs) {
      output_ids.push_back(handles.at(t.GetRaw()).id);
    }
    ml_drift::GpuModel model;
    LRT_TENSOR_RETURN_IF_ERROR(
        builder.GetGpuModel(input_ids, output_ids, &model));
    DecodeLowered result;
    for (const ml_drift::GpuNode& node : model.nodes) {
      result.names.push_back(node.name);
      if (node.name == "gdn_conv_recurrence_post_norm" && node.gpu_operation) {
        result.fused_code = node.gpu_operation->code_;
      }
    }
    return result;
  };

  // Apple Metal: single fused dispatch using `simd_sum` without `red4`.
  ml_drift::GpuInfo apple_metal;
  apple_metal.gpu_api = ml_drift::GpuApi::kMetal;
  apple_metal.vendor = ml_drift::GpuVendor::kApple;
  apple_metal.apple_info.gpu_family = ml_drift::AppleInfo::Family::kApple9;
  apple_metal.metal_info.language_version =
      ml_drift::MetalLanguageVersion::kMetal3_0;
  apple_metal.supported_wave_sizes = {32};
  for (bool sigmoid_gate : {false, true}) {
    ASSERT_OK_AND_ASSIGN(const DecodeLowered metal,
                         lower_decode(apple_metal, sigmoid_gate));
    EXPECT_THAT(metal.names, Contains("gdn_conv_recurrence_post_norm"));
    EXPECT_THAT(metal.names, Not(Contains("gdn_conv_prep_qk_gates")));
    EXPECT_THAT(metal.names, Not(Contains("gdn_recurrence")));
    EXPECT_THAT(metal.names, Not(Contains("gdn_post_rmsnorm_gate")));
    EXPECT_THAT(metal.fused_code, HasSubstr("simd_sum"));
    EXPECT_THAT(metal.fused_code, Not(HasSubstr("red4[256]")));
    if (sigmoid_gate) {
      EXPECT_THAT(metal.fused_code,
                  HasSubstr("float4(1.0f) / (float4(1.0f) + exp(-z_val))"));
    } else {
      EXPECT_THAT(metal.fused_code, HasSubstr("z_val / ("));
    }
  }

  // Generic OpenCL: single fused dispatch using local reduction `red4[256]`.
  ASSERT_OK_AND_ASSIGN(const DecodeLowered opencl,
                       lower_decode(OpenClInfo(), /*sigmoid_gate=*/true));
  EXPECT_THAT(opencl.names, Contains("gdn_conv_recurrence_post_norm"));
  EXPECT_THAT(opencl.names, Not(Contains("gdn_conv_prep_qk_gates")));
  EXPECT_THAT(opencl.fused_code, HasSubstr("red4[256]"));

  // WebGPU below 13 storage buffers falls back cleanly to split kernels, while
  // 12 buffers with fused `ab` or 16 buffers with separate `a`/`b` fuse without
  // nested ternaries or WebGPU wave reductions.
  ASSERT_OK_AND_ASSIGN(const DecodeLowered webgpu8,
                       lower_decode(WebGpuInfo(8), /*sigmoid_gate=*/false));
  EXPECT_THAT(webgpu8.names, Not(Contains("gdn_conv_recurrence_post_norm")));
  EXPECT_THAT(webgpu8.names, Contains("gdn_conv_prep_qk_gates"));

  ml_drift::GpuInfo webgpu12 = WebGpuInfo(12);
  webgpu12.vendor = ml_drift::GpuVendor::kApple;
  webgpu12.webgpu_info.supports_subgroups = true;
  webgpu12.supported_wave_sizes = {32};
  ASSERT_OK_AND_ASSIGN(const DecodeLowered webgpu12_sep,
                       lower_decode(webgpu12, /*sigmoid_gate=*/false,
                                    /*fuse_ab=*/false));
  EXPECT_THAT(webgpu12_sep.names,
              Not(Contains("gdn_conv_recurrence_post_norm")));
  ASSERT_OK_AND_ASSIGN(const DecodeLowered webgpu12_fused_ab,
                       lower_decode(webgpu12, /*sigmoid_gate=*/false,
                                    /*fuse_ab=*/true));
  EXPECT_THAT(webgpu12_fused_ab.names,
              Contains("gdn_conv_recurrence_post_norm"));
  EXPECT_THAT(webgpu12_fused_ab.fused_code, HasSubstr("red4[256]"));
  EXPECT_THAT(webgpu12_fused_ab.fused_code, Not(HasSubstr("simd_sum")));
  EXPECT_THAT(webgpu12_fused_ab.fused_code, Not(HasSubstr("? (")));

  ASSERT_OK_AND_ASSIGN(const DecodeLowered webgpu16,
                       lower_decode(WebGpuInfo(16), /*sigmoid_gate=*/false));
  EXPECT_THAT(webgpu16.names, Contains("gdn_conv_recurrence_post_norm"));
  EXPECT_THAT(webgpu16.fused_code, HasSubstr("red4[256]"));

  // Devices with `< 256` max workgroup size fall back cleanly.
  ml_drift::GpuInfo small_wg = OpenClInfo();
  small_wg.opencl_info.max_work_group_size_x = 128;
  small_wg.opencl_info.max_work_group_total_size = 128;
  ASSERT_OK_AND_ASSIGN(const DecodeLowered small_wg_res,
                       lower_decode(small_wg, /*sigmoid_gate=*/false));
  EXPECT_THAT(small_wg_res.names,
              Not(Contains("gdn_conv_recurrence_post_norm")));

  // `LRT_GDN_FUSE_DECODE_POST_NORM=0` disables the fused single-pass decode op.
  {
    ScopedEnv disable_post_norm("LRT_GDN_FUSE_DECODE_POST_NORM", "0");
    ASSERT_OK_AND_ASSIGN(const DecodeLowered no_post_norm,
                         lower_decode(apple_metal, /*sigmoid_gate=*/false));
    EXPECT_THAT(no_post_norm.names,
                Not(Contains("gdn_conv_recurrence_post_norm")));
  }
}

TEST(GatedDeltaNetLoweringTest,
     SmallBatchVerifyFusesToSingleDispatchWithOptionalSnapshots) {
  struct LoweredVerify {
    std::vector<std::string> names;
    std::string fused_code;
    std::string recurrence_code;
  };
  auto lower_verify = [](const ml_drift::GpuInfo& gpu_info, int seq_len,
                         bool capture_snapshots,
                         bool sigmoid_gate) -> absl::StatusOr<LoweredVerify> {
    constexpr int kKeyHeads = 16;
    constexpr int kValHeads = 32;
    constexpr int kHeadDim = 128;
    constexpr int kKernel = 4;
    Config cfg;
    cfg.linear_num_key_heads = kKeyHeads;
    cfg.linear_num_value_heads = kValHeads;
    cfg.linear_key_head_dim = kHeadDim;
    cfg.linear_value_head_dim = kHeadDim;
    cfg.linear_conv_kernel_dim = kKernel;
    cfg.rms_norm_eps = 1e-6f;
    const int conv_dim = cfg.LinearConvDim();

    TensorMLD mixed_qkv({.type = Type::kFP32, .shape = {1, seq_len, conv_dim}});
    TensorMLD conv_state(
        {.type = Type::kFP32, .shape = {1, kKernel - 1, conv_dim}});
    TensorMLD z(
        {.type = Type::kFP32, .shape = {1, seq_len, kValHeads * kHeadDim}});
    TensorMLD a({.type = Type::kFP32, .shape = {1, seq_len, kValHeads}});
    TensorMLD b({.type = Type::kFP32, .shape = {1, seq_len, kValHeads}});
    TensorMLD state(
        {.type = Type::kFP32, .shape = {1, kValHeads, kHeadDim, kHeadDim}});

    std::vector<TensorMLD> outputs;
    if (capture_snapshots) {
      auto res = GatedDeltaNetConvRecurrentWithPackedSnapshots(
          mixed_qkv, conv_state, Constant({1, 1, kKernel, conv_dim}, 0.1f), z,
          a, b, state, Constant({kValHeads}, 0.5f), Constant({kValHeads}, 0.1f),
          Constant({kHeadDim}, 1.0f), cfg, Constant({1}, 1e-6f), sigmoid_gate);
      outputs = {res.output, res.conv_state_out, res.recurrent_state_out,
                 res.conv_snapshots_packed, res.recurrent_snapshots_packed};
    } else {
      auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
          mixed_qkv, conv_state, Constant({1, 1, kKernel, conv_dim}, 0.1f), z,
          a, b, state, Constant({kValHeads}, 0.5f), Constant({kValHeads}, 0.1f),
          Constant({kHeadDim}, 1.0f), cfg, Constant({1}, 1e-6f), sigmoid_gate);
      outputs = {o, conv_state_out, state_out};
    }

    ml_drift::GpuModelBuilder builder(gpu_info, {},
                                      ml_drift::CalculationsPrecision::kF16,
                                      ml_drift::TensorStorageType::kBuffer);
    MlDriftBuildContext ctx;
    ctx.gpu_model_builder = &builder;
    ctx.default_float_type = ml_drift::DataType::kFloat16;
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
    LoweredVerify result;
    for (const ml_drift::GpuNode& node : model.nodes) {
      result.names.push_back(node.name);
      if (node.name == "gdn_verify_conv_recurrence_post_norm" &&
          node.gpu_operation) {
        result.fused_code = node.gpu_operation->code_;
      }
      if (node.name == "gdn_recurrence" && node.gpu_operation) {
        result.recurrence_code = node.gpu_operation->code_;
      }
    }
    return result;
  };

  ml_drift::GpuInfo apple_metal;
  apple_metal.gpu_api = ml_drift::GpuApi::kMetal;
  apple_metal.vendor = ml_drift::GpuVendor::kApple;
  apple_metal.apple_info.gpu_family = ml_drift::AppleInfo::Family::kApple9;
  apple_metal.metal_info.language_version =
      ml_drift::MetalLanguageVersion::kMetal3_0;

  for (const bool capture_snapshots : {false, true}) {
    for (const bool sigmoid_gate : {false, true}) {
      ASSERT_OK_AND_ASSIGN(const LoweredVerify opencl,
                           lower_verify(OpenClInfo(), /*seq_len=*/5,
                                        capture_snapshots, sigmoid_gate));
      EXPECT_EQ(opencl.names.size(), 1);
      EXPECT_THAT(opencl.names,
                  Contains("gdn_verify_conv_recurrence_post_norm"));
      EXPECT_THAT(opencl.fused_code, HasSubstr("reqd_work_group_size(256"));
      EXPECT_THAT(opencl.fused_code, Not(HasSubstr("ucl_wave_simd")));
      if (capture_snapshots) {
        EXPECT_THAT(opencl.fused_code, HasSubstr("recurrent_snapshots_out"));
        EXPECT_THAT(opencl.fused_code, HasSubstr("conv_snapshots_out"));
      }

      ASSERT_OK_AND_ASSIGN(const LoweredVerify metal,
                           lower_verify(apple_metal, /*seq_len=*/5,
                                        capture_snapshots, sigmoid_gate));
      EXPECT_EQ(metal.names.size(), 1);
      EXPECT_THAT(metal.names,
                  Contains("gdn_verify_conv_recurrence_post_norm"));
      EXPECT_THAT(metal.fused_code, HasSubstr("simd_sum("));
      EXPECT_THAT(metal.fused_code, Not(HasSubstr("red_kv")));
    }
  }

  // WebGPU with strict 8-buffer limit falls back cleanly without failing.
  ASSERT_OK_AND_ASSIGN(
      const LoweredVerify webgpu8,
      lower_verify(WebGpuInfo(8), /*seq_len=*/5, /*capture_snapshots=*/true,
                   /*sigmoid_gate=*/true));
  EXPECT_THAT(webgpu8.names,
              Not(Contains("gdn_verify_conv_recurrence_post_norm")));
  EXPECT_THAT(webgpu8.names, Contains("gdn_conv_snapshots"));
  EXPECT_THAT(webgpu8.names, Contains("gdn_recurrence"));
  EXPECT_THAT(webgpu8.names, Contains("gdn_post_rmsnorm_gate"));

  // Disabling fused verify on Apple Metal exercises
  // `kGdnRecurrenceShuffleShader` snapshot writes in `gdn_recurrence`.
  {
    ScopedEnv disable_verify("LRT_GDN_FUSE_VERIFY", "0");
    ASSERT_OK_AND_ASSIGN(
        const LoweredVerify metal_fallback,
        lower_verify(apple_metal, /*seq_len=*/5, /*capture_snapshots=*/true,
                     /*sigmoid_gate=*/true));
    EXPECT_THAT(metal_fallback.names,
                Not(Contains("gdn_verify_conv_recurrence_post_norm")));
    EXPECT_THAT(metal_fallback.names, Contains("gdn_recurrence"));
    EXPECT_THAT(metal_fallback.recurrence_code,
                HasSubstr("recurrent_snapshots_out"));
  }

  // Vulkan with `GetMaxBufferArguments() = 12` falls back when 15 buffers are
  // needed (`capture_snapshots = true`, separate `a`/`b`).
  ml_drift::GpuInfo vulkan12;
  vulkan12.gpu_api = ml_drift::GpuApi::kVulkan;
  vulkan12.vulkan_info.max_per_stage_descriptor_storage_buffers = 12;
  vulkan12.vulkan_info.max_compute_work_group_size_x = 256;
  vulkan12.vulkan_info.max_compute_work_group_size_y = 256;
  vulkan12.vulkan_info.max_compute_work_group_size_z = 64;
  vulkan12.vulkan_info.max_compute_work_group_invocations = 256;
  ASSERT_OK_AND_ASSIGN(
      const LoweredVerify vk_fallback,
      lower_verify(vulkan12, /*seq_len=*/5, /*capture_snapshots=*/true,
                   /*sigmoid_gate=*/true));
  EXPECT_THAT(vk_fallback.names,
              Not(Contains("gdn_verify_conv_recurrence_post_norm")));
  EXPECT_THAT(vk_fallback.names, Contains("gdn_recurrence"));

  // WebGPU with 16 storage buffers and 16 KiB local memory fuses `seq_len = 2`
  // (`2 * 2088 + 8200 = 12376 <= 16384`).
  ml_drift::GpuInfo webgpu16 = WebGpuInfo(16);
  webgpu16.webgpu_info.max_compute_workgroup_size_x = 256;
  webgpu16.webgpu_info.max_compute_workgroup_size_y = 256;
  webgpu16.webgpu_info.max_compute_workgroup_size_z = 64;
  webgpu16.webgpu_info.max_compute_invocations_per_workgroup = 256;
  webgpu16.webgpu_info.max_compute_workgroup_storage_size = 16384;
  ASSERT_OK_AND_ASSIGN(
      const LoweredVerify webgpu_fused,
      lower_verify(webgpu16, /*seq_len=*/2, /*capture_snapshots=*/true,
                   /*sigmoid_gate=*/true));
  EXPECT_EQ(webgpu_fused.names.size(), 1);
  EXPECT_THAT(webgpu_fused.names,
              Contains("gdn_verify_conv_recurrence_post_norm"));
  EXPECT_THAT(webgpu_fused.fused_code, Not(HasSubstr("simd_sum(")));
}

TEST(Qwen35OpsMlDriftLoweringTest,
     ChunkedPrefillTiledPrepAndScanLoweringAcrossBackends) {
  struct LoweredChunked {
    std::string prep;
    std::string scan;
  };
  auto lower_chunked = [](const ml_drift::GpuInfo& gpu_info, int head_dim,
                          int seq_len = 128) -> absl::StatusOr<LoweredChunked> {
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
    TensorMLD z(
        {.type = Type::kFP32, .shape = {1, seq_len, kHeads * head_dim}});
    TensorMLD a({.type = Type::kFP32, .shape = {1, seq_len, kHeads}});
    TensorMLD b({.type = Type::kFP32, .shape = {1, seq_len, kHeads}});
    TensorMLD state(
        {.type = Type::kFP32, .shape = {1, kHeads, head_dim, head_dim}});
    auto [o, conv_state_out, state_out] = GatedDeltaNetConvRecurrent(
        mixed_qkv, conv_state, Constant({1, 1, kKernel, conv_dim}, 0.1f), z, a,
        b, state, Constant({kHeads}, 0.5f), Constant({kHeads}, 0.1f),
        Constant({head_dim}, 1.0f), cfg, Constant({1}, 1e-6f),
        /*use_sigmoid_gate=*/true);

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
    LoweredChunked result;
    for (const ml_drift::GpuNode& node : model.nodes) {
      if (node.name == "gdn_chunk_prep" && node.gpu_operation) {
        result.prep = node.gpu_operation->code_;
      }
      if (node.name == "gdn_chunk_scan" && node.gpu_operation) {
        result.scan = node.gpu_operation->code_;
      }
    }
    return result;
  };

  // OpenCL GPU: uses stride-33 block-inversion `gdn_chunk_prep` (wg=64) and
  // 2x2-tiled `vs=8` `gdn_chunk_scan` (wg=64, 20.0 KiB local memory).
  ml_drift::GpuInfo opencl_gpu;
  opencl_gpu.gpu_api = ml_drift::GpuApi::kOpenCl;
  opencl_gpu.opencl_info.max_work_group_size_x = 256;
  opencl_gpu.opencl_info.max_work_group_size_y = 256;
  opencl_gpu.opencl_info.max_work_group_size_z = 256;
  opencl_gpu.opencl_info.max_work_group_total_size = 256;
  ASSERT_OK_AND_ASSIGN(const LoweredChunked cl_code,
                       lower_chunked(opencl_gpu, /*head_dim=*/128));
  EXPECT_THAT(cl_code.prep, HasSubstr("reqd_work_group_size(64, 1, 1)"));
  EXPECT_THAT(cl_code.prep, HasSubstr("l_sh[1056]"));
  EXPECT_THAT(cl_code.scan, HasSubstr("reqd_work_group_size(64, 1, 1)"));
  EXPECT_THAT(cl_code.scan, HasSubstr("int v_slice_base = vt * 8;"));

  // WebGPU (16 KiB workgroup storage budget): selects `vs=4` (`10.0 KiB`)
  // 2x2-tiled `gdn_chunk_scan` (wg=32) and optimized `gdn_chunk_prep`.
  ml_drift::GpuInfo webgpu = WebGpuInfo(/*max_storage_buffers=*/10);
  webgpu.webgpu_info.max_compute_workgroup_size_x = 256;
  webgpu.webgpu_info.max_compute_workgroup_size_y = 256;
  webgpu.webgpu_info.max_compute_workgroup_size_z = 256;
  webgpu.webgpu_info.max_compute_invocations_per_workgroup = 256;
  ASSERT_OK_AND_ASSIGN(const LoweredChunked wg_code,
                       lower_chunked(webgpu, /*head_dim=*/128));
  EXPECT_THAT(wg_code.prep, HasSubstr("l_sh[1056]"));
  EXPECT_THAT(wg_code.scan, HasSubstr("int v_slice_base = vt * 4;"));

  // Vulkan/GLSL: capped at 16 KiB local memory (`vs=4`) for portability.
  ml_drift::GpuInfo vulkan;
  vulkan.gpu_api = ml_drift::GpuApi::kVulkan;
  vulkan.vulkan_info.max_compute_work_group_size_x = 256;
  vulkan.vulkan_info.max_compute_work_group_size_y = 256;
  vulkan.vulkan_info.max_compute_work_group_size_z = 64;
  vulkan.vulkan_info.max_compute_work_group_invocations = 256;
  ASSERT_OK_AND_ASSIGN(const LoweredChunked vk_code,
                       lower_chunked(vulkan, /*head_dim=*/128));
  EXPECT_THAT(vk_code.prep, HasSubstr("l_sh[1056]"));
  EXPECT_THAT(vk_code.scan, HasSubstr("int v_slice_base = vt * 4;"));

  // Real Apple Metal: gets optimized `gdn_chunk_prep` while keeping
  // single-SIMD `simdgroup_barrier` on `gdn_chunk_scan`.
  ml_drift::GpuInfo apple_metal;
  apple_metal.gpu_api = ml_drift::GpuApi::kMetal;
  apple_metal.vendor = ml_drift::GpuVendor::kApple;
  apple_metal.metal_info.language_version =
      ml_drift::MetalLanguageVersion::kMetal2_0;
  apple_metal.metal_info.max_work_group_size_x = 256;
  apple_metal.metal_info.max_work_group_size_y = 256;
  apple_metal.metal_info.max_work_group_size_z = 256;
  ASSERT_OK_AND_ASSIGN(const LoweredChunked apple_code,
                       lower_chunked(apple_metal, /*head_dim=*/128));
  EXPECT_THAT(apple_code.prep, HasSubstr("l_sh[1056]"));
  EXPECT_THAT(apple_code.scan,
              HasSubstr("simdgroup_barrier(mem_flags::mem_threadgroup)"));

  // Non-multiple-of-16 `k_slices` (`head_dim = 96`, `k_slices = 24`) under
  // `32x4` chunking (`row_lanes = 8`) falls back on `gdn_chunk_scan` while
  // keeping optimized `gdn_chunk_prep`.
  {
    ScopedEnv cfg_32x4("LRT_GDN_CHUNK_CFG", "32x4");
    ASSERT_OK_AND_ASSIGN(const LoweredChunked d96_code,
                         lower_chunked(opencl_gpu, /*head_dim=*/96));
    EXPECT_THAT(d96_code.prep, HasSubstr("l_sh[1056]"));
    EXPECT_THAT(d96_code.scan, Not(HasSubstr("int v_slice_base = vt * 8;")));
    EXPECT_THAT(d96_code.scan, Not(HasSubstr("int v_slice_base = vt * 4;")));
  }

  // `head_dim = 64` (`k_slices = 16`, `k_passes = 1`) uses both optimized
  // `gdn_chunk_prep` and 2x2-tiled `vs=8` `gdn_chunk_scan`.
  ASSERT_OK_AND_ASSIGN(const LoweredChunked d64_code,
                       lower_chunked(opencl_gpu, /*head_dim=*/64));
  EXPECT_THAT(d64_code.prep, HasSubstr("l_sh[1056]"));
  EXPECT_THAT(d64_code.scan, HasSubstr("int v_slice_base = vt * 8;"));

  // Tiny `k_slices < 4` (`head_dim = 8`, `k_slices = 2`) falls back on
  // `gdn_chunk_prep`.
  ASSERT_OK_AND_ASSIGN(const LoweredChunked d8_code,
                       lower_chunked(opencl_gpu, /*head_dim=*/8));
  EXPECT_THAT(d8_code.prep, Not(HasSubstr("l_sh[1056]")));

  // `< 64`-thread workgroup limit falls back on `gdn_chunk_prep` (needs 64)
  // and selects `vs=4` (wg=32) on `gdn_chunk_scan`.
  ml_drift::GpuInfo narrow_wg = opencl_gpu;
  narrow_wg.opencl_info.max_work_group_size_x = 32;
  narrow_wg.opencl_info.max_work_group_total_size = 32;
  ASSERT_OK_AND_ASSIGN(const LoweredChunked wg32_code,
                       lower_chunked(narrow_wg, /*head_dim=*/128));
  EXPECT_THAT(wg32_code.prep, Not(HasSubstr("l_sh[1056]")));
  EXPECT_THAT(wg32_code.scan, HasSubstr("int v_slice_base = vt * 4;"));

  // Partial trailing chunk (`seq_len = 130`) clamps indices to `seq_len - 1`
  // (`129`).
  ASSERT_OK_AND_ASSIGN(const LoweredChunked partial_code,
                       lower_chunked(opencl_gpu, /*head_dim=*/128,
                                     /*seq_len=*/130));
  EXPECT_THAT(partial_code.prep, HasSubstr("129"));
  EXPECT_THAT(partial_code.scan, HasSubstr("129"));

  // Opt-out env vars restore legacy `gdn_chunk_prep` and `gdn_chunk_scan`.
  {
    ScopedEnv disable_prep("LRT_GDN_CHUNK_PREP_OPT", "0");
    ScopedEnv disable_scan("LRT_GDN_CHUNK_TILED", "0");
    ASSERT_OK_AND_ASSIGN(const LoweredChunked legacy_code,
                         lower_chunked(opencl_gpu, /*head_dim=*/128));
    EXPECT_THAT(legacy_code.prep, Not(HasSubstr("l_sh[1056]")));
    EXPECT_THAT(legacy_code.scan, HasSubstr("reqd_work_group_size(32, 1, 1)"));
    EXPECT_THAT(legacy_code.scan, Not(HasSubstr("int v_slice_base = vt * 8;")));
  }
}

}  // namespace
}  // namespace litert::tensor::models::qwen3_5
