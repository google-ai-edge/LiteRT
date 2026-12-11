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

// Device-free checks of how shared transformer ops lower to ML Drift GPU
// operations for different GPU APIs (synthetic `GpuInfo`).

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/source_location.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/model_hints.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "tensor/arithmetic.h"
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_conversion.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/common/transformer_ops_graph.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common {
namespace {

using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::Not;

using ::litert::tensor::graph::ExceedsWebGpuStorageBufferLimit;
using ::litert::tensor::graph::GroupedMoeKernels;
using ::litert::tensor::graph::SelectGroupedMoeKernels;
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

TEST(ExceedsWebGpuStorageBufferLimitTest, OnlyAppliesToWebGpu) {
  EXPECT_FALSE(ExceedsWebGpuStorageBufferLimit(OpenClInfo(), 64));
  EXPECT_FALSE(ExceedsWebGpuStorageBufferLimit(WebGpuInfo(8), 8));
  EXPECT_TRUE(ExceedsWebGpuStorageBufferLimit(WebGpuInfo(8), 9));
  EXPECT_FALSE(ExceedsWebGpuStorageBufferLimit(WebGpuInfo(16), 11));
  // An unreported (0) or too small limit falls back to the spec minimum, 8.
  EXPECT_FALSE(ExceedsWebGpuStorageBufferLimit(WebGpuInfo(0), 8));
  EXPECT_TRUE(ExceedsWebGpuStorageBufferLimit(WebGpuInfo(4), 9));
}

// Names of the GPU nodes of a gated, unfused `GqaQkvPrep` (separate q / k / v
// projections, head_dim 256) lowered for `gpu_info`.
absl::StatusOr<std::vector<std::string>> GqaQkvPrepNodeNames(
    const ml_drift::GpuInfo& gpu_info) {
  constexpr int kSeq = 4;
  constexpr int kHeads = 4;
  constexpr int kKvHeads = 2;
  constexpr int kHeadDim = 256;
  constexpr int kRotary = 64;
  TensorMLD q_raw(
      {.type = Type::kFP32, .shape = {1, kSeq, 2 * kHeads * kHeadDim}});
  TensorMLD k_raw(
      {.type = Type::kFP32, .shape = {1, kSeq, kKvHeads * kHeadDim}});
  TensorMLD v_raw(
      {.type = Type::kFP32, .shape = {1, kSeq, kKvHeads * kHeadDim}});
  TensorMLD cos({.type = Type::kFP32, .shape = {1, 1, kSeq, kRotary}});
  TensorMLD sin({.type = Type::kFP32, .shape = {1, 1, kSeq, kRotary}});
  TensorMLD q_norm({.type = Type::kFP32,
                    .shape = {kHeadDim},
                    .buffer = std::vector<float>(kHeadDim, 1.0f)});
  TensorMLD k_norm({.type = Type::kFP32,
                    .shape = {kHeadDim},
                    .buffer = std::vector<float>(kHeadDim, 1.0f)});
  TensorMLD eps(
      {.type = Type::kFP32, .shape = {1}, .buffer = std::vector<float>{1e-6f}});
  auto res = GqaQkvPrep(q_raw, k_raw, v_raw, q_norm, k_norm, cos, sin, eps,
                        /*batch=*/1, kSeq, kHeads, kKvHeads, kHeadDim, kRotary,
                        /*gated_q_proj=*/true);

  ml_drift::GpuModelBuilder builder(gpu_info, {},
                                    ml_drift::CalculationsPrecision::kF32,
                                    ml_drift::TensorStorageType::kBuffer);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat32;
  const std::vector<TensorMLD> outputs = {res.q, res.gate, res.k, res.v};
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto handles, AppendGpuModelBuilder(ctx, absl::MakeConstSpan(outputs)));
  std::vector<ml_drift::ValueId> input_ids;
  for (const TensorMLD& t : {q_raw, k_raw, v_raw, cos, sin}) {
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

TEST(GqaQkvPrepLoweringTest, SplitsVAndGateOnlyAboveTheWebGpuLimit) {
  ASSERT_OK_AND_ASSIGN(const std::vector<std::string> webgpu,
                       GqaQkvPrepNodeNames(WebGpuInfo(8)));
  EXPECT_THAT(webgpu, Contains("gqa_v_prep_split"));
  EXPECT_THAT(webgpu, Contains("gqa_gate_prep_split"));

  // The fused kernel binds 11 storage buffers (q_raw, k_raw, v_raw, q_norm,
  // k_norm, cos, sin; q_out, gate_out, k_out, v_out); 9 without V.
  for (int limit : {9, 10}) {
    ASSERT_OK_AND_ASSIGN(const std::vector<std::string> v_only,
                         GqaQkvPrepNodeNames(WebGpuInfo(limit)));
    EXPECT_THAT(v_only, Contains("gqa_v_prep_split")) << limit;
    EXPECT_THAT(v_only, Not(Contains("gqa_gate_prep_split"))) << limit;
  }
  ASSERT_OK_AND_ASSIGN(const std::vector<std::string> webgpu_11,
                       GqaQkvPrepNodeNames(WebGpuInfo(11)));
  EXPECT_THAT(webgpu_11, Not(Contains("gqa_v_prep_split")));
  EXPECT_THAT(webgpu_11, Not(Contains("gqa_gate_prep_split")));

  ASSERT_OK_AND_ASSIGN(const std::vector<std::string> webgpu_16,
                       GqaQkvPrepNodeNames(WebGpuInfo(16)));
  EXPECT_THAT(webgpu_16, Not(Contains("gqa_v_prep_split")));
  EXPECT_THAT(webgpu_16, Not(Contains("gqa_gate_prep_split")));

  ASSERT_OK_AND_ASSIGN(const std::vector<std::string> opencl,
                       GqaQkvPrepNodeNames(OpenClInfo()));
  EXPECT_THAT(opencl, Not(Contains("gqa_v_prep_split")));
  EXPECT_THAT(opencl, Not(Contains("gqa_gate_prep_split")));
}

// Apple Metal GPU with 8x8 SIMD-group matrices (Apple9) or, with
// `mpp = true`, an M5 (Apple10, MSL 4.0) with MetalPerformancePrimitives.
ml_drift::GpuInfo AppleMetalInfo(bool mpp) {
  ml_drift::GpuInfo info;
  info.gpu_api = ml_drift::GpuApi::kMetal;
  info.vendor = ml_drift::GpuVendor::kApple;
  info.apple_info.gpu_family = mpp ? ml_drift::AppleInfo::Family::kApple10
                                   : ml_drift::AppleInfo::Family::kApple9;
  info.metal_info.language_version =
      mpp ? ml_drift::MetalLanguageVersion::kMetal4_0
          : ml_drift::MetalLanguageVersion::kMetal3_0;
  info.metal_info.supports_mpp_cooperative_tensor_inputs = mpp;
  info.wave_mat_mul_ops.push_back(ml_drift::WaveMatMulOpDescriptor{
      /*m_size=*/8, /*n_size=*/8, /*k_size=*/8,
      /*left_type=*/ml_drift::DataType::kFloat16,
      /*right_type=*/ml_drift::DataType::kFloat16,
      /*result_type=*/ml_drift::DataType::kFloat16});
  return info;
}

TEST(SelectGroupedMoeKernelsTest, ChoosesKernelsPerGpuAndExpertShape) {
  // Generic GPUs: scalar grouped kernels with 8-pair tiles.
  for (const ml_drift::GpuInfo& info : {OpenClInfo(), WebGpuInfo(8)}) {
    const GroupedMoeKernels k = SelectGroupedMoeKernels(
        info, /*int4_gate_up=*/true, /*int4_down=*/true, 256, 256);
    EXPECT_FALSE(k.mpp);
    EXPECT_FALSE(k.wave_up);
    EXPECT_FALSE(k.wave_down);
    EXPECT_EQ(k.tile, 8);
  }

  // Apple9: SIMD-group matrices for INT4 projections whose input width is a
  // multiple of 256 and output rows a multiple of 128.
  const ml_drift::GpuInfo apple9 = AppleMetalInfo(/*mpp=*/false);
  GroupedMoeKernels k = SelectGroupedMoeKernels(apple9, true, true, 256, 256);
  EXPECT_FALSE(k.mpp);
  EXPECT_TRUE(k.wave_up);
  EXPECT_TRUE(k.wave_down);
  EXPECT_EQ(k.tile, 16);
  // moe_inter = 128: the down projection's input is not a multiple of 256.
  k = SelectGroupedMoeKernels(apple9, true, true, 256, 128);
  EXPECT_TRUE(k.wave_up);
  EXPECT_FALSE(k.wave_down);
  EXPECT_EQ(k.tile, 8);
  // Non-INT4 down experts.
  k = SelectGroupedMoeKernels(apple9, true, false, 256, 256);
  EXPECT_TRUE(k.wave_up);
  EXPECT_FALSE(k.wave_down);
  // Without SIMD-group matrix support.
  ml_drift::GpuInfo apple_no_wave = apple9;
  apple_no_wave.wave_mat_mul_ops.clear();
  k = SelectGroupedMoeKernels(apple_no_wave, true, true, 256, 256);
  EXPECT_FALSE(k.wave_up);
  EXPECT_FALSE(k.wave_down);

  // Apple10 + MSL 4.0: MetalPerformancePrimitives with 32-pair tiles when both
  // projections are INT4, `hidden_size % 128 == 0`, `moe_inter % 64 == 0`.
  const ml_drift::GpuInfo apple10 = AppleMetalInfo(/*mpp=*/true);
  k = SelectGroupedMoeKernels(apple10, true, true, 256, 256);
  EXPECT_TRUE(k.mpp);
  EXPECT_EQ(k.tile, 32);
  EXPECT_FALSE(SelectGroupedMoeKernels(apple10, true, false, 256, 256).mpp);
  EXPECT_FALSE(SelectGroupedMoeKernels(apple10, true, true, 192, 256).mpp);
  EXPECT_FALSE(SelectGroupedMoeKernels(apple10, true, true, 256, 96).mpp);
  ml_drift::GpuInfo apple10_buggy = apple10;
  apple10_buggy.metal_info.has_bugs_with_mpp = true;
  k = SelectGroupedMoeKernels(apple10_buggy, true, true, 256, 256);
  EXPECT_FALSE(k.mpp);
  EXPECT_EQ(k.tile, 16);

  // Metal on a non-Apple GPU reporting the same features: scalar kernels.
  ml_drift::GpuInfo non_apple = apple10;
  non_apple.vendor = ml_drift::GpuVendor::kUnknown;
  k = SelectGroupedMoeKernels(non_apple, true, true, 256, 256);
  EXPECT_FALSE(k.mpp);
  EXPECT_FALSE(k.wave_up);
  EXPECT_FALSE(k.wave_down);
  EXPECT_EQ(k.tile, 8);
}

TEST(MlDriftConversionOrderTest, FusesLayer0PleGateSliceMulIntoFullyConnected) {
  constexpr int kHidden = 16;
  constexpr int kPleDim = 16;
  constexpr int kLayers = 2;
  TensorMLD hidden({.type = Type::kFP32, .shape = {1, 1, kHidden}});
  TensorMLD w_gate({.type = Type::kFP32,
                    .shape = {kPleDim, kHidden},
                    .buffer = std::vector<float>(kPleDim * kHidden, 0.1f)});
  TensorMLD ple_proj({.type = Type::kFP32, .shape = {1, 1, kLayers * kPleDim}});
  TensorMLD ple_emb({.type = Type::kFP32, .shape = {1, 1, kLayers * kPleDim}});
  TensorMLD ple_norm({.type = Type::kFP32,
                      .shape = {kPleDim},
                      .buffer = std::vector<float>(kPleDim, 1.0f)});
  TensorMLD eps(
      {.type = Type::kFP32, .shape = {1}, .buffer = std::vector<float>{1e-6f}});

  TensorMLD fc_gate = FullyConnected(hidden, w_gate);
  TensorMLD ple_all =
      PerLayerInputPrep(ple_proj, ple_emb, ple_norm, eps, /*batch=*/1,
                        /*seq_len=*/1, kLayers, kPleDim, kHidden,
                        /*rms_norm_eps=*/1e-6f);
  TensorMLD out = PleGateSliceMul(fc_gate, ple_all, /*layer_idx=*/0, kPleDim,
                                  /*batch=*/1, /*seq_len=*/1);

  ml_drift::GpuInfo gpu_info = OpenClInfo();
  gpu_info.opencl_info.max_work_group_size_x = 256;
  gpu_info.opencl_info.max_work_group_size_y = 256;
  gpu_info.opencl_info.max_work_group_size_z = 64;
  gpu_info.opencl_info.max_work_group_total_size = 256;

  ml_drift::GpuModelBuilder builder(gpu_info, {},
                                    ml_drift::CalculationsPrecision::kF32,
                                    ml_drift::TensorStorageType::kBuffer);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat32;
  ASSERT_OK_AND_ASSIGN(auto handles, AppendGpuModelBuilder(ctx, {out}));

  std::vector<ml_drift::ValueId> input_ids;
  for (const TensorMLD& t : {hidden, ple_proj, ple_emb}) {
    input_ids.push_back(handles.at(t.GetRaw()).id);
  }
  std::vector<ml_drift::ValueId> output_ids = {handles.at(out.GetRaw()).id};
  ml_drift::GpuModel model;
  ASSERT_OK(builder.GetGpuModel(input_ids, output_ids, &model));

  std::vector<std::string> names;
  for (const ml_drift::GpuNode& node : model.nodes) {
    names.push_back(node.name);
  }
  EXPECT_THAT(names, Contains("per_layer_input_prep"));
  EXPECT_THAT(names, Contains(HasSubstr(" -> ple_gate_slice_mul")));
  EXPECT_THAT(names, Not(Contains("ple_gate_slice_mul")));
}

struct LoweredGpuNodeSummary {
  std::string name;
  std::string code;
};

absl::StatusOr<std::vector<LoweredGpuNodeSummary>>
DecodeInlineQPrepHead128Nodes(const ml_drift::GpuInfo& gpu_info) {
  constexpr int kHeads = 4;
  constexpr int kKvHeads = 1;
  constexpr int kHeadDim = 128;
  constexpr int kCacheLen = 16;
  TensorMLD q_raw({.type = Type::kFP32, .shape = {1, 1, kHeads * kHeadDim}});
  TensorMLD k({.type = Type::kFP32, .shape = {1, kKvHeads, 1, kHeadDim}});
  TensorMLD v({.type = Type::kFP32, .shape = {1, kKvHeads, 1, kHeadDim}});
  TensorMLD k_cache(
      {.type = Type::kFP32, .shape = {1, kKvHeads, kCacheLen, kHeadDim}});
  TensorMLD v_cache(
      {.type = Type::kFP32, .shape = {1, kKvHeads, kCacheLen, kHeadDim}});
  TensorMLD mask({.type = Type::kFP32, .shape = {1, 1, 1, kCacheLen + 1}});
  TensorMLD q_norm({.type = Type::kFP32,
                    .shape = {kHeadDim},
                    .buffer = std::vector<float>(kHeadDim, 1.0f)});
  TensorMLD cos({.type = Type::kFP32, .shape = {1, 1, 1, kHeadDim}});
  TensorMLD sin({.type = Type::kFP32, .shape = {1, 1, 1, kHeadDim}});

  TensorMLD out = GqaSdpaGate(
      q_raw, k, v, k_cache, v_cache, mask, TensorMLD(TensorHandle::Invalid()),
      /*batch=*/1, /*seq_len=*/1, kHeads, kKvHeads, kHeadDim, /*scale=*/1.0f,
      /*sliding_window=*/0, q_norm, cos, sin, /*rotary_dim=*/kHeadDim,
      /*rms_norm_eps=*/1e-6f, /*rope_proportion=*/1.0f);

  ml_drift::GpuModelBuilder builder(gpu_info, {},
                                    ml_drift::CalculationsPrecision::kF32,
                                    ml_drift::TensorStorageType::kBuffer);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat32;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto handles, AppendGpuModelBuilder(ctx, {out}));

  std::vector<ml_drift::ValueId> input_ids;
  for (const TensorMLD& t : {q_raw, k, v, k_cache, v_cache, mask, cos, sin}) {
    input_ids.push_back(handles.at(t.GetRaw()).id);
  }
  std::vector<ml_drift::ValueId> output_ids = {handles.at(out.GetRaw()).id};
  ml_drift::GpuModel model;
  LRT_TENSOR_RETURN_IF_ERROR(
      builder.GetGpuModel(input_ids, output_ids, &model));
  std::vector<LoweredGpuNodeSummary> nodes;
  for (const ml_drift::GpuNode& node : model.nodes) {
    nodes.push_back({node.name, node.gpu_operation ? node.gpu_operation->code_
                                                   : std::string()});
  }
  return nodes;
}

std::vector<std::string> ExtractNodeNames(
    absl::Span<const LoweredGpuNodeSummary> nodes) {
  std::vector<std::string> names;
  names.reserve(nodes.size());
  for (const LoweredGpuNodeSummary& node : nodes) names.push_back(node.name);
  return names;
}

std::string FindNodeCode(absl::Span<const LoweredGpuNodeSummary> nodes,
                         absl::string_view name_substr) {
  for (const LoweredGpuNodeSummary& node : nodes) {
    if (node.name.find(name_substr) != std::string::npos) return node.code;
  }
  return "";
}

TEST(DecodeSdpaHead128LoweringTest,
     FusesInlineQPrepAtHeadDim128RespectingWebGpuBufferLimit) {
  auto make_opencl_256 = []() {
    ml_drift::GpuInfo info = OpenClInfo();
    info.opencl_info.max_work_group_size_x = 256;
    info.opencl_info.max_work_group_size_y = 256;
    info.opencl_info.max_work_group_size_z = 64;
    info.opencl_info.max_work_group_total_size = 256;
    return info;
  };
  auto make_webgpu_256 = [](int max_storage_buffers) {
    ml_drift::GpuInfo info = WebGpuInfo(max_storage_buffers);
    info.webgpu_info.max_compute_workgroup_size_x = 256;
    info.webgpu_info.max_compute_workgroup_size_y = 256;
    info.webgpu_info.max_compute_workgroup_size_z = 64;
    info.webgpu_info.max_compute_invocations_per_workgroup = 256;
    return info;
  };

  // Non-wave OpenCL (local-memory reduction and rotate-half exchange).
  ASSERT_OK_AND_ASSIGN(const auto opencl_nodes,
                       DecodeInlineQPrepHead128Nodes(make_opencl_256()));
  EXPECT_THAT(ExtractNodeNames(opencl_nodes),
              Not(Contains("gqa_q_prep_inline")));

  // Wave-32 OpenCL (hits the `WaveShuffleXor(..., 16u)` rotate-half branch).
  ml_drift::GpuInfo opencl_wave32 = make_opencl_256();
  opencl_wave32.supported_wave_sizes = {32};
  opencl_wave32.opencl_info.extensions = {"cl_khr_subgroups",
                                          "cl_khr_subgroup_shuffle",
                                          "cl_khr_subgroup_extended_types"};
  ASSERT_OK_AND_ASSIGN(const auto wave32_nodes,
                       DecodeInlineQPrepHead128Nodes(opencl_wave32));
  EXPECT_THAT(ExtractNodeNames(wave32_nodes),
              Not(Contains("gqa_q_prep_inline")));
  EXPECT_THAT(FindNodeCode(wave32_nodes, "gqa_sdpa_"),
              HasSubstr("sub_group_shuffle_xor"));

  // Intel OpenCL `wave16` with `head_dim = 128` (`red_stride` covers
  // `heads * 32` local-memory slots for cross-subgroup `tid ^ 16` rotate-half).
  ml_drift::GpuInfo intel_wave16 = make_opencl_256();
  intel_wave16.vendor = ml_drift::GpuVendor::kIntel;
  intel_wave16.supported_wave_sizes = {16};
  intel_wave16.opencl_info.extensions = {"cl_khr_subgroups",
                                         "cl_intel_required_subgroup_size"};
  ASSERT_OK_AND_ASSIGN(const auto wave16_nodes,
                       DecodeInlineQPrepHead128Nodes(intel_wave16));
  EXPECT_THAT(ExtractNodeNames(wave16_nodes),
              Not(Contains("gqa_q_prep_inline")));
  const std::string wave16_code = FindNodeCode(wave16_nodes, "gqa_sdpa_");
  EXPECT_THAT(wave16_code, HasSubstr("intel_reqd_sub_group_size(16)"));
  EXPECT_THAT(wave16_code, HasSubstr("tid ^ 16"));

  // Exact WebGPU per-stage storage-buffer boundary with cache (11 buffers
  // fused: q_raw, k, v, k_cache, v_cache, mask, q_norm, cos, sin, out + 1
  // scratch/metadata or 10 vs 11 threshold): 11 fuses, 10 splits.
  ASSERT_OK_AND_ASSIGN(const auto webgpu_11_nodes,
                       DecodeInlineQPrepHead128Nodes(make_webgpu_256(11)));
  EXPECT_THAT(ExtractNodeNames(webgpu_11_nodes),
              Not(Contains("gqa_q_prep_inline")));

  ASSERT_OK_AND_ASSIGN(const auto webgpu_10_nodes,
                       DecodeInlineQPrepHead128Nodes(make_webgpu_256(10)));
  EXPECT_THAT(ExtractNodeNames(webgpu_10_nodes), Contains("gqa_q_prep_inline"));

  ASSERT_OK_AND_ASSIGN(const auto webgpu_16_nodes,
                       DecodeInlineQPrepHead128Nodes(make_webgpu_256(16)));
  EXPECT_THAT(ExtractNodeNames(webgpu_16_nodes),
              Not(Contains("gqa_q_prep_inline")));

  ASSERT_OK_AND_ASSIGN(const auto webgpu_8_nodes,
                       DecodeInlineQPrepHead128Nodes(make_webgpu_256(8)));
  EXPECT_THAT(ExtractNodeNames(webgpu_8_nodes), Contains("gqa_q_prep_inline"));
}

// --- Shader lowering coverage for the Metal SDPA and MoE kernels -------------

// Sets the work-group limits `IsValidWorkgroup` reads for `info`'s API.
ml_drift::GpuInfo WithWorkGroupLimits(ml_drift::GpuInfo info) {
  info.metal_info.max_work_group_size_x = 1024;
  info.metal_info.max_work_group_size_y = 1024;
  info.metal_info.max_work_group_size_z = 64;
  info.opencl_info.max_work_group_size_x = 1024;
  info.opencl_info.max_work_group_size_y = 1024;
  info.opencl_info.max_work_group_size_z = 64;
  info.opencl_info.max_work_group_total_size = 1024;
  return info;
}

// Apple9 Metal GPU (exact 32-lane SIMD groups, MSL 3.0).
ml_drift::GpuInfo Apple9Metal() {
  return WithWorkGroupLimits(AppleMetalInfo(/*mpp=*/false));
}

// Apple10 (M5) Metal GPU with MetalPerformancePrimitives (MSL 4.0).
ml_drift::GpuInfo Apple10Metal() {
  return WithWorkGroupLimits(AppleMetalInfo(/*mpp=*/true));
}

// Non-Apple Metal GPU with 8/16-lane SIMD groups (e.g. Intel on macOS).
ml_drift::GpuInfo IntelMetal() {
  ml_drift::GpuInfo info;
  info.gpu_api = ml_drift::GpuApi::kMetal;
  info.vendor = ml_drift::GpuVendor::kIntel;
  info.supported_wave_sizes = {8, 16};
  info.metal_info.language_version = ml_drift::MetalLanguageVersion::kMetal2_4;
  return WithWorkGroupLimits(info);
}

// OpenCL GPU with 32-lane subgroups and subgroup shuffles.
ml_drift::GpuInfo Wave32OpenCl() {
  ml_drift::GpuInfo info = OpenClInfo();
  info.supported_wave_sizes = {32};
  info.opencl_info.cl_version = ml_drift::OpenClVersion::kCl2_0;
  info.opencl_info.extensions = {"cl_khr_subgroups", "cl_khr_subgroup_shuffle",
                                 "cl_khr_subgroup_extended_types"};
  return WithWorkGroupLimits(info);
}

// WebGPU GPU with 32-lane subgroups.
ml_drift::GpuInfo Wave32WebGpu() {
  ml_drift::GpuInfo info = WebGpuInfo(16);
  info.supported_wave_sizes = {32};
  info.webgpu_info.supports_subgroups = true;
  info.webgpu_info.min_subgroup_size = 32;
  return WithWorkGroupLimits(info);
}

// Concatenated code of every GPU node of `model`, keyed by node name.
absl::flat_hash_map<std::string, std::string> NodeCode(
    const ml_drift::GpuModel& model) {
  absl::flat_hash_map<std::string, std::string> code;
  for (const ml_drift::GpuNode& node : model.nodes) {
    if (node.gpu_operation != nullptr) {
      code[node.name] += node.gpu_operation->code_;
    } else {
      code[node.name];
    }
  }
  return code;
}

// Lowers `GqaSdpaGate` of `seq_len` new tokens over an optional `cache_len`
// KV cache prefix (FP32, 4 query / 2 KV heads) for `gpu_info`.
struct SdpaLoweringOptions {
  // FP16 tensors and `kF16` precision instead of FP32.
  bool fp16 = false;
  // Adds an output gate (`[1, seq_len, heads * head_dim]`).
  bool with_gate = false;
  int num_heads = 4;
  int num_kv_heads = 2;
};

absl::StatusOr<absl::flat_hash_map<std::string, std::string>> SdpaNodeCode(
    const ml_drift::GpuInfo& gpu_info, int seq_len, int cache_len,
    int head_dim, const SdpaLoweringOptions& options = {}) {
  const int kHeads = options.num_heads;
  const int kKvHeads = options.num_kv_heads;
  const Type type = options.fp16 ? Type::kFP16 : Type::kFP32;
  TensorMLD q({.type = type, .shape = {1, kHeads, seq_len, head_dim}});
  TensorMLD k({.type = type, .shape = {1, kKvHeads, seq_len, head_dim}});
  TensorMLD v({.type = type, .shape = {1, kKvHeads, seq_len, head_dim}});
  TensorMLD k_cache(
      {.type = type, .shape = {1, kKvHeads, cache_len, head_dim}});
  TensorMLD v_cache(
      {.type = type, .shape = {1, kKvHeads, cache_len, head_dim}});
  TensorMLD mask(
      {.type = type, .shape = {1, 1, seq_len, cache_len + seq_len}});
  const TensorMLD none = TensorHandle::Invalid();
  TensorMLD gate({.type = type, .shape = {1, seq_len, kHeads * head_dim}});
  TensorMLD out = GqaSdpaGate(q, k, v, cache_len > 0 ? k_cache : none,
                              cache_len > 0 ? v_cache : none, mask,
                              options.with_gate ? gate : none,
                              /*batch=*/1, seq_len, kHeads, kKvHeads, head_dim,
                              /*scale=*/0.125f);

  ml_drift::GpuModelBuilder builder(
      gpu_info, {},
      options.fp16 ? ml_drift::CalculationsPrecision::kF16
                   : ml_drift::CalculationsPrecision::kF32,
      ml_drift::TensorStorageType::kBuffer);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = options.fp16 ? ml_drift::DataType::kFloat16
                                        : ml_drift::DataType::kFloat32;
  const std::vector<TensorMLD> outputs = {out};
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto handles, AppendGpuModelBuilder(ctx, absl::MakeConstSpan(outputs)));
  std::vector<ml_drift::ValueId> input_ids;
  std::vector<TensorMLD> inputs = {q, k, v, mask};
  if (cache_len > 0) {
    inputs.push_back(k_cache);
    inputs.push_back(v_cache);
  }
  if (options.with_gate) inputs.push_back(gate);
  for (const TensorMLD& t : inputs) {
    input_ids.push_back(handles.at(t.GetRaw()).id);
  }
  ml_drift::GpuModel model;
  LRT_TENSOR_RETURN_IF_ERROR(builder.GetGpuModel(
      input_ids, {handles.at(out.GetRaw()).id}, &model));
  return NodeCode(model);
}

TEST(FlashPrefillSdpaLoweringTest, WaveReduceOnlyOnExactWave32Metal) {
  // `head_dim = 256` (`d_slices = 64`) selects the 256-thread, 8-key Wave32
  // configuration when register reduction is allowed.
  ASSERT_OK_AND_ASSIGN(auto apple,
                       SdpaNodeCode(Apple9Metal(), /*seq_len=*/32,
                                    /*cache_len=*/0, /*head_dim=*/256));
  ASSERT_TRUE(apple.contains("gqa_sdpa_flash_prefill"));
  const std::string& apple_code = apple["gqa_sdpa_flash_prefill"];
  EXPECT_THAT(apple_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(apple_code, Not(HasSubstr("partials[")));
  // With ping-pong V tiles and no intra-loop barriers, K tiles are
  // double-buffered too (no write-after-read race across SIMD groups).
  EXPECT_THAT(apple_code, HasSubstr("int kvb = vb;"));
  EXPECT_THAT(apple_code, HasSubstr("k_tile[kvb + "));

  // Raw Metal SIMD intrinsics must never reach other APIs or non-32-lane
  // Metal GPUs: they keep the `partials` / `scores` reduction.
  for (const ml_drift::GpuInfo& info :
       {Wave32OpenCl(), Wave32WebGpu(), IntelMetal()}) {
    ASSERT_OK_AND_ASSIGN(auto other, SdpaNodeCode(info, /*seq_len=*/32,
                                                  /*cache_len=*/0,
                                                  /*head_dim=*/256));
    ASSERT_TRUE(other.contains("gqa_sdpa_flash_prefill"));
    const std::string& code = other["gqa_sdpa_flash_prefill"];
    EXPECT_THAT(code, Not(HasSubstr("simd_shuffle_xor")));
    EXPECT_THAT(code, Not(HasSubstr("simd_max")));
    EXPECT_THAT(code, HasSubstr("partials["));
    EXPECT_THAT(code, HasSubstr("int kvb = 0;"));
  }
}

TEST(FlashPrefillSdpaLoweringTest, WaveReduceFallsBackWhenTilesExceedBudget) {
  // `head_dim = 512` (`d_slices = 128`) FP32 KV with a cache needs 32,800 B
  // for 8-key Wave32 tiles, above the 32 KiB budget: lowering must fall back
  // to 4-key tiles instead of bailing out of FlashPrefill.
  ASSERT_OK_AND_ASSIGN(auto apple,
                       SdpaNodeCode(Apple9Metal(), /*seq_len=*/16,
                                    /*cache_len=*/16, /*head_dim=*/512));
  ASSERT_TRUE(apple.contains("gqa_sdpa_flash_prefill"));
  // Still the Wave32 reduction and cached-key scan, just with 4-key tiles.
  const std::string& code = apple["gqa_sdpa_flash_prefill"];
  EXPECT_THAT(code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(code, HasSubstr("simd_max"));
  EXPECT_THAT(code, Not(HasSubstr("s4")));
}

TEST(GemmPrefillSdpaLoweringTest, CachedGemmPrefillOnlyOnAppleM5) {
  // FP16 on an M5 with MSL 4.0 MPP cooperative tensor inputs.
  ASSERT_OK_AND_ASSIGN(auto m5,
                       SdpaNodeCode(Apple10Metal(), /*seq_len=*/64,
                                    /*cache_len=*/64, /*head_dim=*/128,
                                    {.fp16 = true}));
  EXPECT_TRUE(m5.contains("gqa_sdpa_pack_kv"));
  EXPECT_FALSE(m5.contains("gqa_sdpa_flash_prefill"));

  // FP32 activations, missing cooperative tensor inputs, or pre-M5 GPUs keep
  // FlashPrefill.
  ASSERT_OK_AND_ASSIGN(auto m5_fp32,
                       SdpaNodeCode(Apple10Metal(), /*seq_len=*/64,
                                    /*cache_len=*/64, /*head_dim=*/128));
  EXPECT_FALSE(m5_fp32.contains("gqa_sdpa_pack_kv"));
  ml_drift::GpuInfo m5_no_coop = Apple10Metal();
  m5_no_coop.metal_info.supports_mpp_cooperative_tensor_inputs = false;
  ASSERT_OK_AND_ASSIGN(auto no_coop,
                       SdpaNodeCode(m5_no_coop, /*seq_len=*/64,
                                    /*cache_len=*/64, /*head_dim=*/128,
                                    {.fp16 = true}));
  EXPECT_FALSE(no_coop.contains("gqa_sdpa_pack_kv"));
  ASSERT_OK_AND_ASSIGN(auto apple9,
                       SdpaNodeCode(Apple9Metal(), /*seq_len=*/64,
                                    /*cache_len=*/64, /*head_dim=*/128,
                                    {.fp16 = true}));
  EXPECT_FALSE(apple9.contains("gqa_sdpa_pack_kv"));
}

TEST(DecodeSdpaLoweringTest, MetalCoalescedDecodeRequiresExactWave32) {
  ASSERT_OK_AND_ASSIGN(auto apple,
                       SdpaNodeCode(Apple9Metal(), /*seq_len=*/1,
                                    /*cache_len=*/128, /*head_dim=*/128));
  bool apple_coalesced = false;
  for (const auto& [name, code] : apple) {
    if (absl::StrContains(name, "metal_coalesced")) apple_coalesced = true;
  }
  EXPECT_TRUE(apple_coalesced);

  // A short cache (`kv_len = 65`, 3 key blocks) runs a single KV split, which
  // applies the output gate in the decode kernel itself (no reduce pass).
  ASSERT_OK_AND_ASSIGN(auto single_split,
                       SdpaNodeCode(Apple9Metal(), /*seq_len=*/1,
                                    /*cache_len=*/64, /*head_dim=*/128,
                                    {.with_gate = true}));
  ASSERT_TRUE(single_split.contains("gqa_sdpa_decode_metal_coalesced"));
  EXPECT_FALSE(single_split.contains("gqa_sdpa_split_kv_metal_coalesced"));
  EXPECT_THAT(single_split["gqa_sdpa_decode_metal_coalesced"],
              HasSubstr("args.gate_buffer["));

  ASSERT_OK_AND_ASSIGN(auto intel,
                       SdpaNodeCode(IntelMetal(), /*seq_len=*/1,
                                    /*cache_len=*/128, /*head_dim=*/128));
  for (const auto& [name, code] : intel) {
    EXPECT_THAT(name, Not(HasSubstr("metal_coalesced")));
    EXPECT_THAT(code, Not(HasSubstr("simd_any")));
  }
}

// Sets an environment variable for the lifetime of the object, then restores
// its previous value (or unsets it).
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name); old != nullptr) {
      prev_ = old;
    }
    setenv(name, value, /*overwrite=*/1);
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

TEST(DecodeSdpaLoweringTest, MetalCoalescedDecodeHonorsDecodeGroupOverride) {
  // Default `gqa_ratio = 4` picks 2 grouped heads on Apple Metal coalesced
  // decode; numeric `LRT_SDPA_DECODE_GROUP` overrides (`0` -> 1, `4` -> 4)
  // change the generated unrolled head group count.
  const SdpaLoweringOptions opts{.num_heads = 8, .num_kv_heads = 2};
  ASSERT_OK_AND_ASSIGN(auto default_code,
                       SdpaNodeCode(Apple9Metal(), /*seq_len=*/1,
                                    /*cache_len=*/64, /*head_dim=*/128, opts));
  ASSERT_TRUE(default_code.contains("gqa_sdpa_decode_metal_coalesced"));
  EXPECT_THAT(default_code["gqa_sdpa_decode_metal_coalesced"],
              HasSubstr("reserved_group_id.y) * 2"));

  {
    ScopedEnv group_zero("LRT_SDPA_DECODE_GROUP", "0");
    ASSERT_OK_AND_ASSIGN(
        auto g1, SdpaNodeCode(Apple9Metal(), /*seq_len=*/1,
                              /*cache_len=*/64, /*head_dim=*/128, opts));
    ASSERT_TRUE(g1.contains("gqa_sdpa_decode_metal_coalesced"));
    EXPECT_THAT(g1["gqa_sdpa_decode_metal_coalesced"],
                HasSubstr("reserved_group_id.y) * 1"));
  }
  {
    ScopedEnv group_four("LRT_SDPA_DECODE_GROUP", "4");
    ASSERT_OK_AND_ASSIGN(
        auto g4, SdpaNodeCode(Apple9Metal(), /*seq_len=*/1,
                              /*cache_len=*/64, /*head_dim=*/128, opts));
    ASSERT_TRUE(g4.contains("gqa_sdpa_decode_metal_coalesced"));
    EXPECT_THAT(g4["gqa_sdpa_decode_metal_coalesced"],
                HasSubstr("reserved_group_id.y) * 4"));
  }
}

// Builds a blockwise INT4 `[rows, cols]` expert weight stack.
TensorMLD MakeQ4ExpertWeight(int rows, int cols, int block_size,
                             bool with_zp) {
  const int blocks = rows * (cols / block_size);
  auto buf = OwningCpuBuffer::Allocate<Type::kI4>(rows * cols);
  int4_t* packed = buf->Span<int4_t>().data();
  for (int i = 0; i < rows * cols / 2; ++i) {
    packed[i].a = 1;
    packed[i].b = -1;
  }
  auto quant = std::make_shared<BlockwiseQuantization>(
      std::vector<float>(blocks, 0.05f),
      with_zp ? ZeroPoints::Float(std::vector<float>(blocks, 0.5f))
              : ZeroPoints(),
      block_size, /*quantized_dimension=*/0);
  return TensorMLD({
      .type = Type::kI4,
      .shape = {rows, cols},
      .buffer = std::move(buf),
      .quantization = std::move(quant),
  });
}

struct MoeLoweringParams {
  int experts = 64;
  int top_k = 2;
  int seq_len = 64;
  int hidden = 128;
  int inter = 128;
  int block_size = 32;
  bool with_zp = false;
  // Adds the `expert_bias` and `per_expert_scale` routing inputs.
  bool with_bias_and_scale = false;
};

// Lowers a `SparseMoeGatedMlp` with FP32 router and INT4 experts for
// `gpu_info` and returns the code of every GPU node, keyed by node name.
absl::StatusOr<absl::flat_hash_map<std::string, std::string>> MoeNodeCode(
    const ml_drift::GpuInfo& gpu_info, const MoeLoweringParams& p) {
  ml_drift::GpuModelBuilder builder(gpu_info, ml_drift::ModelHints(),
                                    ml_drift::CalculationsPrecision::kF16,
                                    ml_drift::TensorStorageType::kBuffer);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat16;

  auto op = std::make_shared<graph::SparseMoeGatedMlpOperation>();
  RegisterMixins<MlDriftMixinTag>(op);
  op->num_experts = p.experts;
  op->num_experts_per_tok = p.top_k;
  op->hidden_size = p.hidden;
  op->moe_intermediate_size = p.inter;
  op->has_expert_bias = p.with_bias_and_scale;
  op->has_per_expert_scale = p.with_bias_and_scale;

  TensorMLD input({.type = Type::kFP16, .shape = {1, p.seq_len, p.hidden}});
  TensorMLD router({.type = Type::kFP32,
                    .shape = {p.experts, p.hidden},
                    .buffer = std::vector<float>(p.experts * p.hidden, 0.01f)});
  TensorMLD gate = MakeQ4ExpertWeight(p.experts * p.inter, p.hidden,
                                      p.block_size, p.with_zp);
  TensorMLD up = MakeQ4ExpertWeight(p.experts * p.inter, p.hidden,
                                    p.block_size, p.with_zp);
  TensorMLD down = MakeQ4ExpertWeight(p.experts * p.hidden, p.inter,
                                      p.block_size, p.with_zp);
  op->inputs = {input.GetRaw(), router.GetRaw(), gate.GetRaw(), up.GetRaw(),
                down.GetRaw()};
  TensorMLD expert_bias({.type = Type::kFP32,
                         .shape = {p.experts},
                         .buffer = std::vector<float>(p.experts, 0.1f)});
  TensorMLD per_expert_scale({.type = Type::kFP32,
                              .shape = {p.experts},
                              .buffer = std::vector<float>(p.experts, 1.5f)});
  if (p.with_bias_and_scale) {
    op->inputs.push_back(expert_bias.GetRaw());
    op->inputs.push_back(per_expert_scale.GetRaw());
  }
  TensorMLD out(AddOutput(op, absl::SourceLocation::current()));
  LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & out_info,
                              graph::GetInfo(out.GetRaw()));
  out_info.shape = {1, p.seq_len, p.hidden};
  out_info.type = Type::kFP16;

  const std::vector<TensorMLD> outputs = {out};
  LRT_TENSOR_ASSIGN_OR_RETURN(
      auto handles, AppendGpuModelBuilder(ctx, absl::MakeConstSpan(outputs)));
  ml_drift::GpuModel model;
  LRT_TENSOR_RETURN_IF_ERROR(
      builder.GetGpuModel({handles.at(input.GetRaw()).id},
                          {handles.at(out.GetRaw()).id}, &model));
  return NodeCode(model);
}

TEST(SparseMoeLoweringTest,
     Apple10MetalMppMoeAliasesThreadgroupMemoryAndSupportsAffineZeroPoints) {
  // The MPP router is opt-in until its prefill-vs-decode top-k agreement is
  // measured.
  {
    ASSERT_OK_AND_ASSIGN(auto code, MoeNodeCode(Apple10Metal(), {}));
    EXPECT_FALSE(code.contains("moe_router_mpp"));
    EXPECT_TRUE(code.contains("moe_up_swiglu_mpp"));
  }
  ScopedEnv router_mpp("LRT_MOE_ROUTER_MPP", "1");
  for (bool with_zp : {false, true}) {
    // 64 experts: `num_experts % 64 == 0` selects `moe_router_mpp`.
    ASSERT_OK_AND_ASSIGN(auto code,
                         MoeNodeCode(Apple10Metal(), {.with_zp = with_zp}));
    ASSERT_TRUE(code.contains("moe_up_swiglu_mpp")) << "with_zp=" << with_zp;
    ASSERT_TRUE(code.contains("moe_down_mpp")) << "with_zp=" << with_zp;
    ASSERT_TRUE(code.contains("moe_gather_x")) << "with_zp=" << with_zp;
    ASSERT_TRUE(code.contains("moe_group_tokens")) << "with_zp=" << with_zp;
    ASSERT_TRUE(code.contains("moe_router_mpp")) << "with_zp=" << with_zp;
    ASSERT_TRUE(code.contains("moe_router_topk")) << "with_zp=" << with_zp;
    ASSERT_TRUE(code.contains("moe_combine")) << "with_zp=" << with_zp;
    for (const std::string& name : {"moe_up_swiglu_mpp", "moe_down_mpp"}) {
      const std::string& c = code[name];
      // Default `kCoal128`: single 16 KiB aliased threadgroup buffer (`tg_mem`)
      // with direct MPP `a_mat.slice` (zero `a_loc` staging), M=64 double
      // sub-tiles, and Apple FP16 INT4 dequant.
      EXPECT_THAT(c, HasSubstr("threadgroup uint4 tg_mem[1024]"));
      EXPECT_THAT(c, HasSubstr("has_hi"));
      EXPECT_THAT(c, HasSubstr("c_tile1"));
      EXPECT_THAT(c, HasSubstr("a_mat.slice("));
      EXPECT_THAT(c, Not(HasSubstr("threadgroup half a_loc[")));
      EXPECT_THAT(c, Not(HasSubstr("threadgroup half w_loc[")));
      EXPECT_THAT(c, Not(HasSubstr("threadgroup int tok_t[")));
      EXPECT_THAT(c, HasSubstr("0x88888888u"));
      EXPECT_THAT(c, HasSubstr("floor(bh * 0.0625h)"));
      EXPECT_THAT(c, HasSubstr("w_dst4["));
      if (with_zp) {
        EXPECT_THAT(c, HasSubstr("zpv_cache"));
      }
    }
    // MPP router: FP16-staged operands with FP32 accumulation.
    EXPECT_THAT(code["moe_router_mpp"], HasSubstr("matmul2d"));
    EXPECT_THAT(code["moe_router_mpp"],
                HasSubstr("threadgroup half4* w_loc0_4"));
    // Parallel atomic histogram + SIMD prefix sum in moe_group_tokens.
    EXPECT_THAT(code["moe_group_tokens"],
                HasSubstr("atomic_fetch_add_explicit"));
    EXPECT_THAT(code["moe_group_tokens"],
                HasSubstr("simd_prefix_exclusive_sum"));
    // Register-only Wave32 moe_router_topk (no __local arrays, no barriers).
    EXPECT_THAT(code["moe_router_topk"], HasSubstr("simd_shuffle_xor"));
    EXPECT_THAT(code["moe_router_topk"],
                Not(HasSubstr("__local float logits[")));
    EXPECT_THAT(code["moe_router_topk"], Not(HasSubstr("SyncThreads")));
    // Coalesced-token moe_combine.
    EXPECT_THAT(code["moe_combine"],
                HasSubstr("int t = static_cast<int>(reserved_gid.x)"));
  }
}

TEST(SparseMoeLoweringTest, Apple10MetalMppMoeSupportsLargerInt4Blocks) {
  ASSERT_OK_AND_ASSIGN(
      auto block32,
      MoeNodeCode(Apple10Metal(), {.hidden = 256, .inter = 256}));
  ASSERT_TRUE(block32.contains("moe_up_swiglu_mpp"));
  for (int block_size : {64, 128, 256}) {
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(Apple10Metal(),
                    {.hidden = 256, .inter = 256, .block_size = block_size}));
    ASSERT_TRUE(code.contains("moe_up_swiglu_mpp")) << block_size;
    ASSERT_TRUE(code.contains("moe_down_mpp")) << block_size;
    EXPECT_THAT(code["moe_up_swiglu_mpp"], HasSubstr("sv_cache"));
    // Larger scale blocks reload scales less often than block 32.
    EXPECT_NE(code["moe_up_swiglu_mpp"], block32["moe_up_swiglu_mpp"])
        << block_size;
  }
}

TEST(SparseMoeLoweringTest, GroupTokensFallsBackWithoutExactWave32) {
  ASSERT_OK_AND_ASSIGN(auto code, MoeNodeCode(IntelMetal(), {}));
  ASSERT_TRUE(code.contains("moe_group_tokens"));
  EXPECT_THAT(code["moe_group_tokens"],
              Not(HasSubstr("simd_prefix_exclusive_sum")));
  EXPECT_THAT(code["moe_group_tokens"], Not(HasSubstr("sg_p[8]")));
}

TEST(SparseMoeLoweringTest,
     AppleMetalDecodeMoeUsesWave32ShuffleAndFp16PipeInt4Dequant) {
  ASSERT_OK_AND_ASSIGN(
      auto code, MoeNodeCode(Apple10Metal(), {.experts = 4, .seq_len = 1}));
  ASSERT_TRUE(code.contains("moe_router_gemv"));
  EXPECT_FALSE(code.contains("moe_router_topk"));
  ASSERT_TRUE(code.contains("moe_up_swiglu"));
  ASSERT_TRUE(code.contains("moe_down_accum"));
  const std::string& router_code = code["moe_router_gemv"];
  const std::string& up_code = code["moe_up_swiglu"];
  const std::string& down_code = code["moe_down_accum"];
  EXPECT_THAT(router_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(router_code, HasSubstr("red[4]"));
  EXPECT_THAT(up_code, HasSubstr("tg_exp_id"));
  EXPECT_THAT(up_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(up_code, Not(HasSubstr("g_red[")));
  EXPECT_THAT(up_code, Not(HasSubstr("SyncThreads")));
  EXPECT_THAT(up_code, HasSubstr("0x88888888u"));
  EXPECT_THAT(up_code, HasSubstr("floor(bh * 0.0625h)"));
  EXPECT_THAT(down_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(down_code, HasSubstr("acc_red[32]"));
  EXPECT_THAT(down_code, HasSubstr("0x88888888u"));
  EXPECT_THAT(down_code, HasSubstr("floor(bh * 0.0625h)"));

  // iOS Simulator must not use Wave32 fused decode top-k.
  ml_drift::GpuInfo apple10_sim = Apple10Metal();
  apple10_sim.metal_info.is_simulator = true;
  ASSERT_OK_AND_ASSIGN(auto sim_code,
                       MoeNodeCode(apple10_sim, {.experts = 4, .seq_len = 1}));
  EXPECT_TRUE(sim_code.contains("moe_router_topk"));
  EXPECT_THAT(sim_code["moe_up_swiglu"], Not(HasSubstr("tg_exp_id")));
}

TEST(SparseMoeLoweringTest, Apple10MetalCoal128EnvVariantsAndFp32AccDefault) {
  const MoeLoweringParams p{.hidden = 256, .inter = 256};
  ASSERT_OK_AND_ASSIGN(auto base, MoeNodeCode(Apple10Metal(), p));
  ASSERT_TRUE(base.contains("moe_up_swiglu_mpp"));
  ASSERT_TRUE(base.contains("moe_down_mpp"));
  // Default `kCoal128` keeps FP32 accumulation for numerical safety.
  EXPECT_THAT(base["moe_up_swiglu_mpp"], HasSubstr("threadgroup float* tmp"));
  EXPECT_THAT(base["moe_down_mpp"], HasSubstr("threadgroup float* tmp"));

  {
    ScopedEnv f16_acc("LRT_MOE_MPP_F16_ACC", "1");
    ASSERT_OK_AND_ASSIGN(auto code, MoeNodeCode(Apple10Metal(), p));
    EXPECT_THAT(code["moe_up_swiglu_mpp"], HasSubstr("threadgroup half* tmp"));
    EXPECT_THAT(code["moe_down_mpp"], HasSubstr("threadgroup half* tmp"));
  }
  {
    ScopedEnv burst("LRT_MOE_MPP_BURST128", "1");
    ASSERT_OK_AND_ASSIGN(auto code, MoeNodeCode(Apple10Metal(), p));
    ASSERT_TRUE(code.contains("moe_up_swiglu_mpp"));
    EXPECT_NE(code["moe_up_swiglu_mpp"], base["moe_up_swiglu_mpp"]);
  }
  {
    ScopedEnv dbuf("LRT_MOE_MPP_DBUF", "1");
    ASSERT_OK_AND_ASSIGN(auto code, MoeNodeCode(Apple10Metal(), p));
    ASSERT_TRUE(code.contains("moe_up_swiglu_mpp"));
    EXPECT_THAT(code["moe_up_swiglu_mpp"],
                HasSubstr("threadgroup uint4 tg_mem[1536]"));
  }
  {
    ScopedEnv tile32("LRT_MOE_MPP_TILE", "32");
    ASSERT_OK_AND_ASSIGN(auto code, MoeNodeCode(Apple10Metal(), p));
    ASSERT_TRUE(code.contains("moe_up_swiglu_mpp"));
    EXPECT_THAT(code["moe_up_swiglu_mpp"], Not(HasSubstr("c_tile1")));
  }
}

TEST(SparseMoeLoweringTest, AppleMetalDecodeMoeSupportsLargerInt4Blocks) {
  ASSERT_OK_AND_ASSIGN(
      auto block32, MoeNodeCode(Apple10Metal(), {.experts = 4,
                                                 .seq_len = 1,
                                                 .hidden = 256,
                                                 .inter = 256}));
  ASSERT_TRUE(block32.contains("moe_down_accum"));
  ASSERT_OK_AND_ASSIGN(
      auto block64, MoeNodeCode(Apple10Metal(), {.experts = 4,
                                                 .seq_len = 1,
                                                 .hidden = 256,
                                                 .inter = 256,
                                                 .block_size = 64}));
  ASSERT_TRUE(block64.contains("moe_up_swiglu"));
  ASSERT_TRUE(block64.contains("moe_down_accum"));
  // Block 64 indexes one scale per two 32-element sub-blocks.
  EXPECT_NE(block64["moe_down_accum"], block32["moe_down_accum"]);
  EXPECT_NE(block64["moe_up_swiglu"], block32["moe_up_swiglu"]);
}

TEST(SparseMoeLoweringTest, RouterFoldsExpertBiasAndPerExpertScale) {
  for (const int seq_len : {1, 64}) {
    SCOPED_TRACE(seq_len);
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(Apple10Metal(), {.experts = seq_len == 1 ? 4 : 64,
                                     .seq_len = seq_len,
                                     .with_bias_and_scale = true}));
    // At `seq_len == 1` on Apple Metal, top-k routing folds into
    // `moe_up_swiglu` (eliminating `moe_router_topk`).
    const std::string router_node =
        seq_len == 1 ? "moe_up_swiglu" : "moe_router_topk";
    ASSERT_TRUE(code.contains(router_node)) << "missing " << router_node;
    EXPECT_THAT(code[router_node], HasSubstr("args.expert_bias_buffer["));
    EXPECT_THAT(code[router_node], HasSubstr("args.per_expert_scale_buffer["));
  }
}

// TODO(b/594799841): Add numerical GPU tests for the new MoE paths (FP16-pipe
// INT4 unpack, block 64/128/256 scales, affine zero points on MPP, and
// `moe_router_mpp` top-k agreement with the decode router). These lowering
// tests only check the generated code.

}  // namespace
}  // namespace litert::tensor::models::common
