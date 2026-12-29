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

#include <cstdint>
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
#include "ml_drift/common/shape.h"  // from @ml_drift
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
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common {
namespace {

using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Pair;
using ::testing::UnorderedElementsAre;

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
  // Adds an output gate (`[batch, seq_len, heads * head_dim]`).
  bool with_gate = false;
  int num_heads = 4;
  int num_kv_heads = 2;
  // Batch size (`>= 1`).
  int batch = 1;
  // Override mask batch size (`-1` matches `batch`).
  int mask_batch = -1;
  // Force `Layout::kBHWC` on `mask` even when `mask_batch == 1`.
  bool force_mask_bhwc = false;
  MlDriftSdpaStats* sdpa_stats = nullptr;
};

absl::StatusOr<absl::flat_hash_map<std::string, std::string>> SdpaNodeCode(
    const ml_drift::GpuInfo& gpu_info, int seq_len, int cache_len,
    int head_dim, const SdpaLoweringOptions& options = {}) {
  const int kHeads = options.num_heads;
  const int kKvHeads = options.num_kv_heads;
  const int batch = options.batch;
  const int mask_batch =
      options.mask_batch >= 0 ? options.mask_batch : options.batch;
  const Type type = options.fp16 ? Type::kFP16 : Type::kFP32;
  TensorMLD q({.type = type, .shape = {batch, kHeads, seq_len, head_dim}});
  TensorMLD k({.type = type, .shape = {batch, kKvHeads, seq_len, head_dim}});
  TensorMLD v({.type = type, .shape = {batch, kKvHeads, seq_len, head_dim}});
  TensorMLD k_cache(
      {.type = type, .shape = {batch, kKvHeads, cache_len, head_dim}});
  TensorMLD v_cache(
      {.type = type, .shape = {batch, kKvHeads, cache_len, head_dim}});
  TensorMLD mask(
      {.type = type, .shape = {mask_batch, 1, seq_len, cache_len + seq_len}});
  const TensorMLD none = TensorHandle::Invalid();
  TensorMLD gate({.type = type, .shape = {batch, seq_len, kHeads * head_dim}});
  TensorMLD out = GqaSdpaGate(q, k, v, cache_len > 0 ? k_cache : none,
                              cache_len > 0 ? v_cache : none, mask,
                              options.with_gate ? gate : none, batch, seq_len,
                              kHeads, kKvHeads, head_dim,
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
  ctx.sdpa_stats = options.sdpa_stats;
  if (options.force_mask_bhwc) {
    ml_drift::TensorDescriptor mask_desc(ctx.default_float_type,
                                         ml_drift::TensorStorageType::kBuffer,
                                         ml_drift::Layout::kBHWC);
    mask_desc.SetBHWCShape(
        ml_drift::BHWC(mask_batch, 1, seq_len, cache_len + seq_len));
    ctx.graph_tensor_to_handle[TensorHandle(mask).GetRaw()] =
        builder.AddTensor(mask_desc);
  }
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

TEST(FlashPrefillSdpaLoweringTest, WaveReduceAcrossExactWave32Apis) {
  // `head_dim = 256` (`d_slices = 64`) selects the 256-thread, 8-key,
  // `q_per_thread = 2` Wave32 configuration on exact 32-lane GPUs.
  ASSERT_OK_AND_ASSIGN(auto apple,
                       SdpaNodeCode(Apple9Metal(), /*seq_len=*/32,
                                    /*cache_len=*/0, /*head_dim=*/256));
  ASSERT_TRUE(apple.contains("gqa_sdpa_flash_prefill"));
  const std::string& apple_code = apple["gqa_sdpa_flash_prefill"];
  EXPECT_THAT(apple_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(apple_code, Not(HasSubstr("partials[")));
  EXPECT_THAT(apple_code, HasSubstr("q1_0"));
  // With ping-pong V tiles and no intra-loop barriers, K tiles are
  // double-buffered too (no write-after-read race across SIMD groups).
  EXPECT_THAT(apple_code, HasSubstr("int kvb = vb;"));
  EXPECT_THAT(apple_code, HasSubstr("k_tile[kvb + "));

  // Wave32 OpenCL and WebGPU lower cross-API `ucl::WaveShuffleXor` /
  // `ucl::WaveMax` to their native subgroup intrinsics (never Metal `simd_*`).
  ASSERT_OK_AND_ASSIGN(auto ocl_wave,
                       SdpaNodeCode(Wave32OpenCl(), /*seq_len=*/32,
                                    /*cache_len=*/0, /*head_dim=*/256));
  ASSERT_TRUE(ocl_wave.contains("gqa_sdpa_flash_prefill"));
  const std::string& ocl_wave_code = ocl_wave["gqa_sdpa_flash_prefill"];
  EXPECT_THAT(ocl_wave_code, Not(HasSubstr("simd_shuffle_xor")));
  EXPECT_THAT(ocl_wave_code, Not(HasSubstr("simd_max")));
  EXPECT_THAT(ocl_wave_code, HasSubstr("sub_group_shuffle_xor"));
  EXPECT_THAT(ocl_wave_code, Not(HasSubstr("partials[")));

  ASSERT_OK_AND_ASSIGN(auto webgpu_wave,
                       SdpaNodeCode(Wave32WebGpu(), /*seq_len=*/32,
                                    /*cache_len=*/0, /*head_dim=*/256));
  ASSERT_TRUE(webgpu_wave.contains("gqa_sdpa_flash_prefill"));
  const std::string& webgpu_wave_code = webgpu_wave["gqa_sdpa_flash_prefill"];
  EXPECT_THAT(webgpu_wave_code, Not(HasSubstr("simd_shuffle_xor")));
  EXPECT_THAT(webgpu_wave_code, Not(HasSubstr("simd_max")));
  EXPECT_THAT(webgpu_wave_code, HasSubstr("subgroupShuffleXor"));
  EXPECT_THAT(webgpu_wave_code, Not(HasSubstr("partials[")));

  // Non-32-lane GPUs (e.g. Intel Metal) never emit Wave32 intrinsics: they
  // select the 2D outer-product Flash2 kernel for `seq_len >= 16` and fall
  // back to the `partials` reduction for short prompts.
  ASSERT_OK_AND_ASSIGN(auto intel,
                       SdpaNodeCode(IntelMetal(), /*seq_len=*/32,
                                    /*cache_len=*/0, /*head_dim=*/256));
  ASSERT_TRUE(intel.contains("gqa_sdpa_flash_prefill"));
  const std::string& intel_code = intel["gqa_sdpa_flash_prefill"];
  EXPECT_THAT(intel_code, Not(HasSubstr("simd_shuffle_xor")));
  EXPECT_THAT(intel_code, Not(HasSubstr("simd_max")));
  EXPECT_THAT(intel_code, HasSubstr("smem[1088]"));
  EXPECT_THAT(intel_code, HasSubstr("s_tile[1056]"));

  ASSERT_OK_AND_ASSIGN(auto intel_short,
                       SdpaNodeCode(IntelMetal(), /*seq_len=*/8,
                                    /*cache_len=*/0, /*head_dim=*/256));
  ASSERT_TRUE(intel_short.contains("gqa_sdpa_flash_prefill"));
  const std::string& intel_short_code = intel_short["gqa_sdpa_flash_prefill"];
  EXPECT_THAT(intel_short_code, Not(HasSubstr("simd_shuffle_xor")));
  EXPECT_THAT(intel_short_code, HasSubstr("partials["));
  EXPECT_THAT(intel_short_code, HasSubstr("int kvb = 0;"));
}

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

TEST(FlashPrefillSdpaLoweringTest,
     Flash2SelectionMaskSkippingBatchAndCacheScan) {
  const ml_drift::GpuInfo generic_ocl = WithWorkGroupLimits(OpenClInfo());
  // Non-subgroup OpenCL with `cache_len > 0` selects Flash2 with unified
  // `smem[1088]`, super-tile mask skipping (`tile_active[32]`), per-`q_tile`
  // `cache_end` scan across `[q_t0, q_t1)`, and batch-indexed mask reads.
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(auto flash2,
                       SdpaNodeCode(generic_ocl, /*seq_len=*/32,
                                    /*cache_len=*/64, /*head_dim=*/256,
                                    {.with_gate = true,
                                     .batch = 2,
                                     .sdpa_stats = &stats}));
  EXPECT_THAT(stats.counts, UnorderedElementsAre(Pair("gemm_skip_batch", 1),
                                                 Pair("prefill_flash2", 1)));
  ASSERT_TRUE(flash2.contains("gqa_sdpa_flash_prefill"));
  const std::string& f2_code = flash2["gqa_sdpa_flash_prefill"];
  EXPECT_THAT(f2_code, HasSubstr("smem[1088]"));
  EXPECT_THAT(f2_code, HasSubstr("s_tile[1056]"));
  EXPECT_THAT(f2_code, HasSubstr("tile_active[32]"));
  EXPECT_THAT(f2_code, HasSubstr("for (int tm = q_t0; tm < q_t1; ++tm)"));
  EXPECT_THAT(f2_code, HasSubstr("int mask_b = min(B, args.mask_batch - 1);"));

  // Disabling Flash2 (`LRT_SDPA_FLASH2=0`) falls back to Flash1 with
  // `partials[` and still keeps super-tile mask skipping and `batch = 2`.
  {
    ScopedEnv disable_flash2("LRT_SDPA_FLASH2", "0");
    ASSERT_OK_AND_ASSIGN(
        auto flash1, SdpaNodeCode(generic_ocl, /*seq_len=*/32, /*cache_len=*/64,
                                  /*head_dim=*/256, {.batch = 2}));
    ASSERT_TRUE(flash1.contains("gqa_sdpa_flash_prefill"));
    const std::string& f1_code = flash1["gqa_sdpa_flash_prefill"];
    EXPECT_THAT(f1_code, HasSubstr("partials["));
    EXPECT_THAT(f1_code, HasSubstr("tile_active[32]"));
    EXPECT_THAT(f1_code, HasSubstr("for (int tm = q_t0; tm < q_t1; ++tm)"));
    EXPECT_THAT(f1_code,
                HasSubstr("int mask_b = min(B, args.mask_batch - 1);"));
  }

  // Disabling super-tile mask skipping omits `tile_active[`.
  {
    ScopedEnv disable_skip("LRT_SDPA_FLASH_SKIP_MASK", "0");
    ASSERT_OK_AND_ASSIGN(auto no_skip,
                         SdpaNodeCode(generic_ocl, /*seq_len=*/32,
                                      /*cache_len=*/64, /*head_dim=*/256));
    ASSERT_TRUE(no_skip.contains("gqa_sdpa_flash_prefill"));
    EXPECT_THAT(no_skip["gqa_sdpa_flash_prefill"],
                Not(HasSubstr("tile_active[")));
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

TEST(FlashPrefillSdpaLoweringTest, ReportsBothRejectionsOnFusedFallback) {
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(auto code,
                       SdpaNodeCode(Wave32OpenCl(), /*seq_len=*/32,
                                    /*cache_len=*/65, /*head_dim=*/128,
                                    {.sdpa_stats = &stats}));
  EXPECT_TRUE(code.contains("gqa_sdpa_gate_fused"));
  EXPECT_THAT(stats.counts,
              UnorderedElementsAre(Pair("gemm_skip_short_sequence", 1),
                                   Pair("flash_skip_cache_alignment", 1),
                                   Pair("prefill_fused_32", 1)));
}

TEST(GemmPrefillSdpaLoweringTest, CachedGemmPrefillOnlyOnAppleM5) {
  // FP16 on an M5 with MSL 4.0 MPP cooperative tensor inputs.
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(auto m5,
                       SdpaNodeCode(Apple10Metal(), /*seq_len=*/64,
                                    /*cache_len=*/64, /*head_dim=*/128,
                                    {.fp16 = true, .sdpa_stats = &stats}));
  // A GEMM win does not attempt Flash or count a Flash rejection.
  EXPECT_THAT(stats.counts,
              UnorderedElementsAre(Pair("prefill_gemm_cached", 1)));
  EXPECT_TRUE(m5.contains("gqa_sdpa_pack_kv"));
  EXPECT_FALSE(m5.contains("gqa_sdpa_flash_prefill"));

  // FP32 activations, missing cooperative tensor inputs, or pre-M5 GPUs keep
  // FlashPrefill.
  MlDriftSdpaStats fp32_stats;
  ASSERT_OK_AND_ASSIGN(auto m5_fp32,
                       SdpaNodeCode(Apple10Metal(), /*seq_len=*/64,
                                    /*cache_len=*/64, /*head_dim=*/128,
                                    {.sdpa_stats = &fp32_stats}));
  EXPECT_THAT(fp32_stats.counts,
              UnorderedElementsAre(Pair("gemm_skip_cache_precision", 1),
                                   Pair("prefill_flash", 1),
                                   Pair("prefill_tile_128x8x8x1", 1)));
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

TEST(DecodeSdpaLoweringTest, ReportsSelectedDesktopParameters) {
  ScopedEnv splits("LRT_SDPA_DECODE_SPLITS", "8");
  ScopedEnv group("LRT_SDPA_DECODE_GROUP", "1");
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(
      auto code, SdpaNodeCode(WithWorkGroupLimits(OpenClInfo()), 1, 1024, 256,
                              {.sdpa_stats = &stats}));
  EXPECT_THAT(code.at("gqa_sdpa_split_kv_d128"), HasSubstr("b_idx += 8"));
  EXPECT_THAT(stats.counts,
              UnorderedElementsAre(Pair("decode_d128", 1),
                                   Pair("decode_splits_8", 1),
                                   Pair("decode_heads_1", 1),
                                   Pair("decode_threads_32", 1)));
}

TEST(FlashPrefillSdpaLoweringTest, ReportsOnlyEffectiveTile) {
  ScopedEnv flash("LRT_SDPA_PREFILL", "flash");
  ScopedEnv tile("LRT_SDPA_FLASH_CFG", "128x8x8x1");
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(
      auto code, SdpaNodeCode(WithWorkGroupLimits(OpenClInfo()), 64, 0, 256,
                              {.sdpa_stats = &stats}));
  EXPECT_TRUE(code.contains("gqa_sdpa_flash_prefill"));
  EXPECT_THAT(stats.counts,
              UnorderedElementsAre(Pair("gemm_skip_override", 1),
                                   Pair("prefill_flash", 1),
                                   Pair("prefill_tile_128x8x8x1", 1)));
}

TEST(DecodeSdpaLoweringTest, AdrenoWideUsesResolvedGroupAndSplitCount) {
  ml_drift::GpuInfo adreno = Wave32OpenCl();
  adreno.vendor = ml_drift::GpuVendor::kQualcomm;
  ScopedEnv heads("LRT_SDPA_DECODE_HEADS", "3");
  ScopedEnv splits("LRT_SDPA_DECODE_SPLITS", "8");
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(
      auto code, SdpaNodeCode(adreno, /*seq_len=*/1, /*cache_len=*/256,
                              /*head_dim=*/256,
                              {.fp16 = true, .num_heads = 8, .num_kv_heads = 2,
                               .sdpa_stats = &stats}));
  // Three does not divide the four query heads per KV head. The kernel
  // falls back to two heads, not the requested cap of three.
  EXPECT_TRUE(code.contains("gqa_sdpa_split_kv_wg_wide"));
  EXPECT_THAT(stats.counts,
              UnorderedElementsAre(Pair("decode_wg_wide", 1),
                                   Pair("decode_splits_8", 1),
                                   Pair("decode_heads_2", 1),
                                   Pair("decode_threads_64", 1)));
}

TEST(DecodeSdpaLoweringTest, MetalClampsSplitsToAvailableBlocks) {
  ScopedEnv splits("LRT_SDPA_DECODE_SPLITS", "32");
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(
      auto code, SdpaNodeCode(Apple9Metal(), /*seq_len=*/1, /*cache_len=*/256,
                              /*head_dim=*/256, {.sdpa_stats = &stats}));
  // 257 keys occupy nine 32-key blocks. No extra empty splits are launched.
  EXPECT_TRUE(code.contains("gqa_sdpa_split_kv_metal_coalesced"));
  EXPECT_THAT(stats.counts,
              UnorderedElementsAre(Pair("decode_metal_coalesced", 1),
                                   Pair("decode_splits_9", 1),
                                   Pair("decode_heads_2", 1),
                                   Pair("decode_threads_256", 1)));
}

TEST(DecodeSdpaLoweringTest, MetalCoalescedDecodeRequiresExactWave32) {
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(auto apple,
                       SdpaNodeCode(Apple9Metal(), /*seq_len=*/1,
                                    /*cache_len=*/128, /*head_dim=*/128,
                                    {.sdpa_stats = &stats}));
  EXPECT_THAT(stats.counts,
              UnorderedElementsAre(Pair("decode_metal_coalesced", 1),
                                   Pair("decode_splits_2", 1),
                                   Pair("decode_heads_2", 1),
                                   Pair("decode_threads_128", 1)));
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

TEST(DecodeSdpaLoweringTest, DesktopOpenClAndMetalGqa8HighOccupancyLowering) {
  // Desktop OpenCL `16Q/2KV` (`gqa_ratio = 8`, `head_dim = 256`) groups all 8
  // query heads per KV head, uses the 4-way `red` fold, odd high-occupancy
  // splits, `-8000.0f` QSA mask skip, clamped `mask.SetBatchRef`, and 2D
  // parallel split-KV reduction.
  const SdpaLoweringOptions qwen4_opts{
      .with_gate = true, .num_heads = 16, .num_kv_heads = 2};
  ml_drift::GpuInfo desktop_cl = WithWorkGroupLimits(OpenClInfo());
  desktop_cl.opencl_info.compute_units_count = 16;

  ASSERT_OK_AND_ASSIGN(auto cl_opt, SdpaNodeCode(desktop_cl, /*seq_len=*/1,
                                                 /*cache_len=*/2048,
                                                 /*head_dim=*/256, qwen4_opts));
  ASSERT_TRUE(cl_opt.contains("gqa_sdpa_split_kv_d128"));
  ASSERT_TRUE(cl_opt.contains("gqa_sdpa_reduce_kv_d128"));
  EXPECT_THAT(cl_opt["gqa_sdpa_split_kv_d128"], HasSubstr("* 8;"));
  EXPECT_THAT(cl_opt["gqa_sdpa_split_kv_d128"], HasSubstr("-8000.0f"));
  EXPECT_THAT(cl_opt["gqa_sdpa_split_kv_d128"], HasSubstr("tid >> 2"));
  EXPECT_THAT(cl_opt["gqa_sdpa_split_kv_d128"], HasSubstr("b_idx += 63"));
  EXPECT_THAT(cl_opt["gqa_sdpa_reduce_kv_d128"], HasSubstr("sh_acc["));

  // `LRT_SDPA_DECODE_OPT=0` restores legacy `heads = 2` and `-1e4f` threshold.
  {
    ScopedEnv opt_off("LRT_SDPA_DECODE_OPT", "0");
    ASSERT_OK_AND_ASSIGN(
        auto cl_legacy,
        SdpaNodeCode(desktop_cl, /*seq_len=*/1,
                     /*cache_len=*/2048, /*head_dim=*/256, qwen4_opts));
    ASSERT_TRUE(cl_legacy.contains("gqa_sdpa_split_kv_d128"));
    EXPECT_THAT(cl_legacy["gqa_sdpa_split_kv_d128"], HasSubstr("* 2;"));
    EXPECT_THAT(cl_legacy["gqa_sdpa_split_kv_d128"], HasSubstr("-1e4f"));
    EXPECT_THAT(cl_legacy["gqa_sdpa_split_kv_d128"], HasSubstr("b_idx += 16"));
  }

  // Apple Metal `gqa_ratio = 8` upgrades default grouping to 4 heads per KV
  // head and skips QSA `-9000.0f` blocks via `-8000.0f`.
  ASSERT_OK_AND_ASSIGN(
      auto apple_gqa8,
      SdpaNodeCode(Apple9Metal(), /*seq_len=*/1,
                   /*cache_len=*/2048, /*head_dim=*/256, qwen4_opts));
  ASSERT_TRUE(apple_gqa8.contains("gqa_sdpa_split_kv_metal_coalesced"));
  EXPECT_THAT(apple_gqa8["gqa_sdpa_split_kv_metal_coalesced"],
              HasSubstr("reserved_group_id.y) * 4"));
  EXPECT_THAT(apple_gqa8["gqa_sdpa_split_kv_metal_coalesced"],
              HasSubstr("-8000.0f"));

  // Intel OpenCL (`wave16` GRF budget) does not select `heads = 8` at
  // `head_dim = 256` (`d_slices = 64`).
  ml_drift::GpuInfo intel_cl = WithWorkGroupLimits(OpenClInfo());
  intel_cl.vendor = ml_drift::GpuVendor::kIntel;
  intel_cl.opencl_info.compute_units_count = 16;
  ASSERT_OK_AND_ASSIGN(
      auto intel_gqa8,
      SdpaNodeCode(intel_cl, /*seq_len=*/1,
                   /*cache_len=*/2048, /*head_dim=*/256, qwen4_opts));
  ASSERT_TRUE(intel_gqa8.contains("gqa_sdpa_split_kv_d128"));
  EXPECT_THAT(intel_gqa8["gqa_sdpa_split_kv_d128"], Not(HasSubstr("* 8;")));

  // Batched (`batch = 2`) decode lowering with batched `mask`, unbatched
  // `kHWC` `mask`, generic fallback (`LRT_SDPA_DECODE=generic`), and rejection
  // of mismatched `kBHWC` `mask` (`b = 1` with batch axis, or `1 < b < batch`).
  {
    SdpaLoweringOptions batch_opts = qwen4_opts;
    batch_opts.batch = 2;
    ASSERT_OK_AND_ASSIGN(
        auto cl_b2,
        SdpaNodeCode(desktop_cl, /*seq_len=*/1,
                     /*cache_len=*/2048, /*head_dim=*/256, batch_opts));
    ASSERT_TRUE(cl_b2.contains("gqa_sdpa_split_kv_d128"));
    EXPECT_THAT(cl_b2["gqa_sdpa_split_kv_d128"],
                HasSubstr("min(B, args.mask_batch - 1)"));

    // Unbatched `kHWC` mask (`mask_batch = 1` without `Axis::kBatch`) succeeds.
    SdpaLoweringOptions unbatched_mask = batch_opts;
    unbatched_mask.mask_batch = 1;
    ASSERT_OK_AND_ASSIGN(
        auto cl_b2_unbatched,
        SdpaNodeCode(desktop_cl, /*seq_len=*/1,
                     /*cache_len=*/2048, /*head_dim=*/256, unbatched_mask));
    ASSERT_TRUE(cl_b2_unbatched.contains("gqa_sdpa_split_kv_d128"));

    // Generic fallback paths (`gqa_sdpa_split_kv`, `gqa_sdpa_gate_fused`) also
    // lower cleanly with a batched `mask`.
    {
      ScopedEnv force_generic("LRT_SDPA_DECODE", "generic");
      ASSERT_OK_AND_ASSIGN(
          auto gen_split,
          SdpaNodeCode(desktop_cl, /*seq_len=*/1,
                       /*cache_len=*/2048, /*head_dim=*/256, batch_opts));
      ASSERT_TRUE(gen_split.contains("gqa_sdpa_split_kv"));
      EXPECT_THAT(gen_split["gqa_sdpa_split_kv"],
                  HasSubstr("min(B, args.mask_batch - 1)"));

      ASSERT_OK_AND_ASSIGN(
          auto gen_fused,
          SdpaNodeCode(desktop_cl, /*seq_len=*/1,
                       /*cache_len=*/16, /*head_dim=*/64, batch_opts));
      ASSERT_TRUE(gen_fused.contains("gqa_sdpa_gate_fused"));
      EXPECT_THAT(gen_fused["gqa_sdpa_gate_fused"],
                  HasSubstr("min(B, args.mask_batch - 1)"));
    }

    // Mismatched `kBHWC` mask (`b = 1` with `Axis::kBatch`, or `1 < b < batch`)
    // is rejected.
    SdpaLoweringOptions bad_bhwc1 = batch_opts;
    bad_bhwc1.mask_batch = 1;
    bad_bhwc1.force_mask_bhwc = true;
    EXPECT_FALSE(SdpaNodeCode(desktop_cl, /*seq_len=*/1, /*cache_len=*/2048,
                              /*head_dim=*/256, bad_bhwc1)
                     .ok());

    SdpaLoweringOptions bad_b2_of_3 = qwen4_opts;
    bad_b2_of_3.batch = 3;
    bad_b2_of_3.mask_batch = 2;
    EXPECT_FALSE(SdpaNodeCode(desktop_cl, /*seq_len=*/1, /*cache_len=*/2048,
                              /*head_dim=*/256, bad_b2_of_3)
                     .ok());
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

TensorMLD MakeI8PerChannelExpertWeight(int rows, int cols) {
  std::vector<int8_t> vals(static_cast<size_t>(rows) * cols, 1);
  auto quant = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>(rows, 0.05f),
      ZeroPoints::Int(std::vector<int64_t>(rows, 0)),
      /*quantized_dimension=*/0);
  return TensorMLD({
      .type = Type::kI8,
      .shape = {rows, cols},
      .buffer = std::move(vals),
      .quantization = std::move(quant),
  });
}

TensorMLD MakeI8Block32ExpertWeight(int rows, int cols, bool with_zp) {
  std::vector<int8_t> vals(static_cast<size_t>(rows) * cols, 1);
  const int blocks = rows * (cols / 32);
  auto quant = std::make_shared<BlockwiseQuantization>(
      std::vector<float>(blocks, 0.05f),
      with_zp ? ZeroPoints::Float(std::vector<float>(blocks, 0.5f))
              : ZeroPoints(),
      /*block_size=*/32, /*quantized_dimension=*/0);
  return TensorMLD({
      .type = Type::kI8,
      .shape = {rows, cols},
      .buffer = std::move(vals),
      .quantization = std::move(quant),
  });
}

enum class MoeWeightKind {
  kQ4Blockwise,
  kI8PerChannel,
  kI8Block32,
};

struct MoeLoweringParams {
  int batch = 1;
  int experts = 64;
  int top_k = 2;
  int seq_len = 64;
  int hidden = 128;
  int inter = 128;
  int block_size = 32;
  bool with_zp = false;
  // Adds the `expert_bias` and `per_expert_scale` routing inputs.
  bool with_bias_and_scale = false;
  MoeWeightKind weight_kind = MoeWeightKind::kQ4Blockwise;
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

  TensorMLD input(
      {.type = Type::kFP16, .shape = {p.batch, p.seq_len, p.hidden}});
  TensorMLD router({.type = Type::kFP32,
                    .shape = {p.experts, p.hidden},
                    .buffer = std::vector<float>(p.experts * p.hidden, 0.01f)});
  auto make_w = [&](int rows, int cols) {
    switch (p.weight_kind) {
      case MoeWeightKind::kQ4Blockwise:
        return MakeQ4ExpertWeight(rows, cols, p.block_size, p.with_zp);
      case MoeWeightKind::kI8PerChannel:
        return MakeI8PerChannelExpertWeight(rows, cols);
      case MoeWeightKind::kI8Block32:
        return MakeI8Block32ExpertWeight(rows, cols, p.with_zp);
    }
    return MakeQ4ExpertWeight(rows, cols, p.block_size, p.with_zp);
  };
  TensorMLD gate = make_w(p.experts * p.inter, p.hidden);
  TensorMLD up = make_w(p.experts * p.inter, p.hidden);
  TensorMLD down = make_w(p.experts * p.hidden, p.inter);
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
  out_info.shape = {p.batch, p.seq_len, p.hidden};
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
  // `.inter = 32` (`inter_slices = 8 < 16`) exercises the barrier-free
  // non-SMEM Wave32 decode up/gate path.
  ASSERT_OK_AND_ASSIGN(
      auto code,
      MoeNodeCode(Apple10Metal(), {.experts = 4, .seq_len = 1, .inter = 32}));
  ASSERT_TRUE(code.contains("moe_router_gemv"));
  EXPECT_FALSE(code.contains("moe_router_topk"));
  ASSERT_TRUE(code.contains("moe_up_swiglu"));
  ASSERT_TRUE(code.contains("moe_down_accum"));
  const std::string& router_code = code["moe_router_gemv"];
  const std::string& up_code = code["moe_up_swiglu"];
  const std::string& down_code = code["moe_down_accum"];
  EXPECT_THAT(router_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(router_code, Not(HasSubstr("red[4]")));
  EXPECT_THAT(up_code, HasSubstr("tg_exp_id"));
  EXPECT_THAT(up_code, HasSubstr("+ e) * args.logits_width"));
  EXPECT_THAT(up_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(up_code, Not(HasSubstr("g_red[")));
  EXPECT_THAT(up_code, Not(HasSubstr("SyncThreads")));
  EXPECT_THAT(up_code, HasSubstr("0x88888888u"));
  EXPECT_THAT(up_code, HasSubstr("floor(bh * 0.0625h)"));
  EXPECT_THAT(down_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(down_code, HasSubstr("acc_red[64]"));
  EXPECT_THAT(down_code, HasSubstr("0x88888888u"));
  EXPECT_THAT(down_code, HasSubstr("floor(bh * 0.0625h)"));

  // `.inter = 128` (`inter_slices = 32 >= 16`) routes to the SMEM-staged
  // decode up/gate path.
  ASSERT_OK_AND_ASSIGN(
      auto smem_code,
      MoeNodeCode(Apple10Metal(), {.experts = 4, .seq_len = 1}));
  ASSERT_TRUE(smem_code.contains("moe_up_swiglu"));
  EXPECT_THAT(smem_code["moe_up_swiglu"], HasSubstr("x_even"));
  EXPECT_THAT(smem_code["moe_up_swiglu"], HasSubstr("tg_exp_id"));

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

TEST(SparseMoeLoweringTest, AppleMetalDecodeMoeUsesSmemUpAndFused2SliceDown) {
  ASSERT_OK_AND_ASSIGN(auto code,
                       MoeNodeCode(Apple10Metal(), {.experts = 4,
                                                    .seq_len = 1,
                                                    .hidden = 2048,
                                                    .inter = 512,
                                                    .block_size = 256}));
  ASSERT_TRUE(code.contains("moe_up_swiglu"));
  ASSERT_TRUE(code.contains("moe_down_accum"));
  const std::string& up_code = code["moe_up_swiglu"];
  const std::string& down_code = code["moe_down_accum"];
  // 128-thread WG SoA `__local` x staging + Wave32 reduction without `g_red`.
  EXPECT_THAT(up_code, HasSubstr("x_even["));
  EXPECT_THAT(up_code, HasSubstr("x_odd["));
  EXPECT_THAT(up_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(up_code, Not(HasSubstr("g_red[")));
  EXPECT_THAT(up_code, HasSubstr("floor(bh * 0.0625h)"));
  // 2-slice (8-row) fused `down` with vectorized block-256 scale loads.
  EXPECT_THAT(down_code, HasSubstr("simd_shuffle_xor"));
  EXPECT_THAT(down_code, HasSubstr("acc_red[64]"));
  EXPECT_THAT(down_code, HasSubstr("float4 ds01"));
  EXPECT_THAT(down_code, HasSubstr("float4 ds23"));
  EXPECT_THAT(down_code, HasSubstr("floor(bh * 0.0625h)"));
}

TEST(SparseMoeLoweringTest, OpenClDecodeMoeUsesBitmaskUnpackWithoutFloor) {
  ml_drift::GpuInfo opencl = OpenClInfo();
  opencl.opencl_info.max_work_group_size_x = 256;
  opencl.opencl_info.max_work_group_size_y = 256;
  opencl.opencl_info.max_work_group_size_z = 64;
  opencl.opencl_info.max_work_group_total_size = 256;
  ASSERT_OK_AND_ASSIGN(auto code, MoeNodeCode(opencl, {.experts = 4,
                                                       .seq_len = 1,
                                                       .hidden = 2048,
                                                       .inter = 512,
                                                       .block_size = 256}));
  ASSERT_TRUE(code.contains("moe_up_swiglu"));
  ASSERT_TRUE(code.contains("moe_down_accum"));
  for (const std::string& name : {"moe_up_swiglu", "moe_down_accum"}) {
    EXPECT_THAT(code[name], HasSubstr("0x0F0F0F0Fu")) << name;
    EXPECT_THAT(code[name], HasSubstr("x_sum")) << name;
    EXPECT_THAT(code[name], Not(HasSubstr("floor(bh * 0.0625f)"))) << name;
  }

  // WebGPU 8-buffer device at hidden=2048, inter=512, block_size=256 uses
  // `AddFused2SliceDecodeMoeDownInt4Op` with `vec2_scales` and `acc_red0[256]`.
  ml_drift::GpuInfo webgpu = WebGpuInfo(8);
  webgpu.webgpu_info.max_compute_workgroup_size_x = 256;
  webgpu.webgpu_info.max_compute_invocations_per_workgroup = 256;
  ASSERT_OK_AND_ASSIGN(auto wg_code, MoeNodeCode(webgpu, {.experts = 4,
                                                          .seq_len = 1,
                                                          .hidden = 2048,
                                                          .inter = 512,
                                                          .block_size = 256}));
  ASSERT_TRUE(wg_code.contains("moe_down_accum"));
  EXPECT_THAT(wg_code["moe_down_accum"], HasSubstr("float4 ds01"));
  EXPECT_THAT(wg_code["moe_down_accum"], HasSubstr("acc_red0[256]"));

  // Explicit `LRT_MOE_*=0` opt-outs restore fallback decode paths.
  {
    ScopedEnv no_smem("LRT_MOE_DECODE_SMEM_UP", "0");
    ScopedEnv no_2slice("LRT_MOE_DECODE_DOWN_2SLICE", "0");
    ScopedEnv no_bitmask("LRT_MOE_INT4_BITMASK_UNPACK", "0");
    ASSERT_OK_AND_ASSIGN(auto fb, MoeNodeCode(opencl, {.experts = 4,
                                                       .seq_len = 1,
                                                       .hidden = 2048,
                                                       .inter = 512,
                                                       .block_size = 256}));
    EXPECT_THAT(fb["moe_up_swiglu"], Not(HasSubstr("x_even[")));
    EXPECT_THAT(fb["moe_up_swiglu"], Not(HasSubstr("0x0F0F0F0Fu")));
    EXPECT_THAT(fb["moe_down_accum"], Not(HasSubstr("acc_red0[256]")));
    EXPECT_THAT(fb["moe_down_accum"], Not(HasSubstr("0x0F0F0F0Fu")));
  }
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

TEST(SparseMoeLoweringTest,
     SmallBatchVerifyDedupExpertsLoweringOnMetalAndWebGpu) {
  for (const int seq_len : {2, 5}) {
    for (const bool with_zp : {false, true}) {
      SCOPED_TRACE(seq_len);
      ASSERT_OK_AND_ASSIGN(
          auto code,
          MoeNodeCode(Apple10Metal(), {.experts = 64,
                                       .top_k = 8,
                                       .seq_len = seq_len,
                                       .hidden = 256,
                                       .inter = 256,
                                       .block_size = with_zp ? 32 : 256,
                                       .with_zp = with_zp}));
      ASSERT_TRUE(code.contains("moe_dedup_small_batch"));
      ASSERT_TRUE(code.contains("moe_up_swiglu_dedup"));
      ASSERT_TRUE(code.contains("moe_down_dedup"));
      ASSERT_TRUE(code.contains("moe_combine"));
      EXPECT_FALSE(code.contains("moe_up_swiglu"));
      EXPECT_FALSE(code.contains("moe_down_accum"));
      for (const std::string& name :
           {"moe_up_swiglu_dedup", "moe_down_dedup"}) {
        EXPECT_THAT(code[name], HasSubstr("simd_shuffle_xor"));
        EXPECT_THAT(code[name], Not(HasSubstr("SyncThreads")));
        EXPECT_THAT(code[name], Not(HasSubstr("g_red[")));
        EXPECT_THAT(code[name], Not(HasSubstr("d_red[")));
        EXPECT_THAT(code[name], HasSubstr("0x88888888u"));
        EXPECT_THAT(code[name], HasSubstr("0.0625h"));
      }
      if (seq_len > 4) {
        EXPECT_THAT(code["moe_up_swiglu_dedup"], HasSubstr("pk1"));
      } else {
        EXPECT_THAT(code["moe_up_swiglu_dedup"], Not(HasSubstr("pk1")));
      }
    }
  }
  // Env override disables small-batch deduplication.
  {
    ScopedEnv disable_dedup("LRT_MOE_DEDUP_SMALL_BATCH", "0");
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(Apple10Metal(), {.experts = 64, .top_k = 8, .seq_len = 5}));
    EXPECT_FALSE(code.contains("moe_dedup_small_batch"));
    EXPECT_TRUE(code.contains("moe_up_swiglu"));
    EXPECT_TRUE(code.contains("moe_down_accum"));
  }
  // Symmetric INT4 fits within WebGPU's 8-storage-buffer limit; affine ZP
  // needs 10 buffers (falling back at 8 and staying on dedup at 10).
  {
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(WebGpuInfo(8), {.experts = 16, .top_k = 4, .seq_len = 4}));
    EXPECT_TRUE(code.contains("moe_dedup_small_batch"));
    EXPECT_TRUE(code.contains("moe_up_swiglu_dedup"));
    EXPECT_TRUE(code.contains("moe_down_dedup"));
    EXPECT_TRUE(code.contains("moe_combine"));

    ASSERT_OK_AND_ASSIGN(auto zp_fallback,
                         MoeNodeCode(WebGpuInfo(9), {.experts = 16,
                                                     .top_k = 4,
                                                     .seq_len = 4,
                                                     .hidden = 256,
                                                     .inter = 256,
                                                     .block_size = 256,
                                                     .with_zp = true}));
    EXPECT_FALSE(zp_fallback.contains("moe_dedup_small_batch"));
    EXPECT_TRUE(zp_fallback.contains("moe_up_swiglu"));
    EXPECT_TRUE(zp_fallback.contains("moe_down_accum"));

    ASSERT_OK_AND_ASSIGN(auto zp_dedup,
                         MoeNodeCode(WebGpuInfo(10), {.experts = 16,
                                                      .top_k = 4,
                                                      .seq_len = 4,
                                                      .hidden = 256,
                                                      .inter = 256,
                                                      .block_size = 256,
                                                      .with_zp = true}));
    EXPECT_TRUE(zp_dedup.contains("moe_dedup_small_batch"));
    EXPECT_TRUE(zp_dedup.contains("moe_up_swiglu_dedup"));
    EXPECT_TRUE(zp_dedup.contains("moe_down_dedup"));
  }
  // Coarse block (`block_size = 256`) with `with_zp = true` on Apple Metal.
  {
    ASSERT_OK_AND_ASSIGN(auto code,
                         MoeNodeCode(Apple10Metal(), {.experts = 16,
                                                      .top_k = 4,
                                                      .seq_len = 4,
                                                      .hidden = 256,
                                                      .inter = 256,
                                                      .block_size = 256,
                                                      .with_zp = true}));
    EXPECT_TRUE(code.contains("moe_up_swiglu_dedup"));
    EXPECT_TRUE(code.contains("moe_down_dedup"));
  }
  // Non-Wave32 (iOS Simulator) uses local reduction (`g_red[`/`d_red[` +
  // `SyncThreads`) without `simd_shuffle_xor`.
  {
    ml_drift::GpuInfo sim = Apple10Metal();
    sim.metal_info.is_simulator = true;
    ASSERT_OK_AND_ASSIGN(
        auto code, MoeNodeCode(sim, {.experts = 16, .top_k = 4, .seq_len = 4}));
    ASSERT_TRUE(code.contains("moe_up_swiglu_dedup"));
    ASSERT_TRUE(code.contains("moe_down_dedup"));
    EXPECT_THAT(code["moe_up_swiglu_dedup"], HasSubstr("g_red["));
    EXPECT_THAT(code["moe_up_swiglu_dedup"], HasSubstr("threadgroup_barrier"));
    EXPECT_THAT(code["moe_up_swiglu_dedup"],
                Not(HasSubstr("simd_shuffle_xor")));
    EXPECT_THAT(code["moe_down_dedup"], HasSubstr("d_red["));
    EXPECT_THAT(code["moe_down_dedup"], HasSubstr("threadgroup_barrier"));
  }
  // `seq_len * top_k > 64` falls back out of small-batch deduplication.
  {
    ASSERT_OK_AND_ASSIGN(
        auto code, MoeNodeCode(Apple10Metal(),
                               {.experts = 16, .top_k = 10, .seq_len = 8}));
    EXPECT_FALSE(code.contains("moe_dedup_small_batch"));
  }
}

TEST(DecodeSdpaLoweringTest,
     SmallBatchVerifyUsesStridedGroupedAndMetalCoalesced) {
  // Apple Metal small-batch verify (`W = 5`, cached `head_dim = 256`) routes to
  // coalesced-W strided split-KV + multi-token reduce rather than legacy
  // contiguous `gqa_sdpa_split_kv`.
  ASSERT_OK_AND_ASSIGN(auto apple,
                       SdpaNodeCode(Apple10Metal(), /*seq_len=*/5,
                                    /*cache_len=*/2048, /*head_dim=*/256,
                                    {.fp16 = true, .with_gate = true}));
  ASSERT_TRUE(apple.contains("gqa_sdpa_split_kv_metal_coalesced"));
  ASSERT_TRUE(apple.contains("gqa_sdpa_reduce_kv_d128"));
  EXPECT_FALSE(apple.contains("gqa_sdpa_split_kv"));
  EXPECT_THAT(apple["gqa_sdpa_split_kv_metal_coalesced"],
              HasSubstr("int t_q = "));
  EXPECT_THAT(apple["gqa_sdpa_split_kv_metal_coalesced"],
              HasSubstr("simd_max("));
  EXPECT_THAT(apple["gqa_sdpa_reduce_kv_d128"], HasSubstr("args.gate_buffer["));

  // Short cache on Apple Metal (`W = 3`, `cache_len = 64`) keeps single-split
  // coalesced-W decode with inline gate and zero reduce pass.
  ASSERT_OK_AND_ASSIGN(auto apple_single,
                       SdpaNodeCode(Apple10Metal(), /*seq_len=*/3,
                                    /*cache_len=*/64, /*head_dim=*/128,
                                    {.fp16 = true, .with_gate = true}));
  ASSERT_TRUE(apple_single.contains("gqa_sdpa_decode_metal_coalesced"));
  EXPECT_FALSE(apple_single.contains("gqa_sdpa_reduce_kv_d128"));
  EXPECT_THAT(apple_single["gqa_sdpa_decode_metal_coalesced"],
              HasSubstr("args.gate_buffer["));

  // Wave32 OpenCL small-batch verify (`W = 5`, `head_dim = 256`) lowers to
  // strided Wave32 `gqa_sdpa_split_kv_d128` + `gqa_sdpa_reduce_kv_d128`, with
  // `LRT_SDPA_VERIFY_DECODE_PATH=0` restoring the legacy fallback.
  MlDriftSdpaStats stats;
  ASSERT_OK_AND_ASSIGN(auto ocl,
                       SdpaNodeCode(Wave32OpenCl(), /*seq_len=*/5,
                                    /*cache_len=*/2048, /*head_dim=*/256,
                                    {.fp16 = true,
                                     .with_gate = true,
                                     .sdpa_stats = &stats}));
  // The split and reduce nodes implement a single verify decision.
  EXPECT_THAT(stats.counts, UnorderedElementsAre(Pair("verify_d128", 1)));
  ASSERT_TRUE(ocl.contains("gqa_sdpa_split_kv_d128"));
  ASSERT_TRUE(ocl.contains("gqa_sdpa_reduce_kv_d128"));
  EXPECT_FALSE(ocl.contains("gqa_sdpa_split_kv"));
  EXPECT_THAT(ocl["gqa_sdpa_split_kv_d128"], HasSubstr("int t_q = "));
  EXPECT_THAT(ocl["gqa_sdpa_split_kv_d128"], HasSubstr("sub_group_shuffle"));

  {
    ScopedEnv disable("LRT_SDPA_VERIFY_DECODE_PATH", "0");
    ASSERT_OK_AND_ASSIGN(auto legacy,
                         SdpaNodeCode(Wave32OpenCl(), /*seq_len=*/5,
                                      /*cache_len=*/2048, /*head_dim=*/256,
                                      {.fp16 = true, .with_gate = true}));
    ASSERT_TRUE(legacy.contains("gqa_sdpa_split_kv"));
    EXPECT_FALSE(legacy.contains("gqa_sdpa_split_kv_d128"));
  }

  // Wave32 OpenCL `gqa_ratio = 4` (`num_heads = 8, num_kv_heads = 2`) at
  // `head_dim = 256` groups 4 heads per WG by default and honors
  // `LRT_SDPA_DECODE_GROUP=2`.
  ASSERT_OK_AND_ASSIGN(auto ocl_g4, SdpaNodeCode(Wave32OpenCl(), /*seq_len=*/5,
                                                 /*cache_len=*/2048,
                                                 /*head_dim=*/256,
                                                 {.fp16 = true,
                                                  .with_gate = true,
                                                  .num_heads = 8,
                                                  .num_kv_heads = 2}));
  ASSERT_TRUE(ocl_g4.contains("gqa_sdpa_split_kv_d128"));
  EXPECT_THAT(ocl_g4["gqa_sdpa_split_kv_d128"], HasSubstr("q3_0"));
  {
    ScopedEnv group2("LRT_SDPA_DECODE_GROUP", "2");
    ASSERT_OK_AND_ASSIGN(
        auto ocl_g2,
        SdpaNodeCode(Wave32OpenCl(), /*seq_len=*/5, /*cache_len=*/2048,
                     /*head_dim=*/256,
                     {.fp16 = true,
                      .with_gate = true,
                      .num_heads = 8,
                      .num_kv_heads = 2}));
    ASSERT_TRUE(ocl_g2.contains("gqa_sdpa_split_kv_d128"));
    EXPECT_THAT(ocl_g2["gqa_sdpa_split_kv_d128"], Not(HasSubstr("q3_0")));
    EXPECT_THAT(ocl_g2["gqa_sdpa_split_kv_d128"], HasSubstr("q1_0"));
  }

  // WebGPU small-batch verify stays within the 8-storage-buffer minimum for
  // both multi-split and single-split cached+gated passes.
  ml_drift::GpuInfo webgpu8 = Wave32WebGpu();
  webgpu8.webgpu_info.max_storage_buffers_per_shader_stage = 8;
  ASSERT_OK_AND_ASSIGN(
      auto webgpu,
      SdpaNodeCode(webgpu8, /*seq_len=*/5, /*cache_len=*/256,
                   /*head_dim=*/256, {.fp16 = true, .with_gate = true}));
  EXPECT_TRUE(webgpu.contains("gqa_sdpa_split_kv_d128"));
  EXPECT_TRUE(webgpu.contains("gqa_sdpa_reduce_kv_d128"));
  ASSERT_OK_AND_ASSIGN(
      auto webgpu_single,
      SdpaNodeCode(webgpu8, /*seq_len=*/5, /*cache_len=*/64,
                   /*head_dim=*/256, {.fp16 = true, .with_gate = true}));
  EXPECT_TRUE(webgpu_single.contains("gqa_sdpa_decode_d128"));
}

TEST(SparseMoeLoweringTest,
     TiledRouterGemmLowersOnPrefillAndRespectsEnvAndMpp) {
  for (const ml_drift::GpuInfo& info :
       {Wave32OpenCl(), Apple10Metal(), Wave32WebGpu()}) {
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(
            info, {.experts = 64, .seq_len = 64, .hidden = 128, .inter = 128}));
    EXPECT_TRUE(code.contains("moe_router_gemm"));
    EXPECT_FALSE(code.contains("moe_router_gemv"));
    EXPECT_FALSE(code.contains("moe_router_mpp"));
    EXPECT_THAT(code["moe_router_gemm"], HasSubstr("__local float4 xs[256]"));
    EXPECT_THAT(code["moe_router_gemm"], HasSubstr("__local float4 ws[512]"));
  }
  // Non-multiple `seq_len`/`experts` and `batch > 1` lower cleanly.
  ASSERT_OK_AND_ASSIGN(auto tail_batch,
                       MoeNodeCode(Wave32OpenCl(), {.batch = 2,
                                                    .experts = 36,
                                                    .seq_len = 33,
                                                    .hidden = 128,
                                                    .inter = 128}));
  EXPECT_TRUE(tail_batch.contains("moe_router_gemm"));
  EXPECT_THAT(tail_batch["moe_router_gemm"], HasSubstr("args.logits_batch"));
  {
    ScopedEnv tiled_off("LRT_MOE_ROUTER_TILED", "0");
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(
            Wave32OpenCl(),
            {.experts = 64, .seq_len = 64, .hidden = 128, .inter = 128}));
    EXPECT_FALSE(code.contains("moe_router_gemm"));
    EXPECT_TRUE(code.contains("moe_router_gemv"));
  }
  {
    ScopedEnv mpp_on("LRT_MOE_ROUTER_MPP", "1");
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(
            Apple10Metal(),
            {.experts = 64, .seq_len = 64, .hidden = 128, .inter = 128}));
    EXPECT_TRUE(code.contains("moe_router_mpp"));
    EXPECT_FALSE(code.contains("moe_router_gemm"));
  }
  // Decode (`seq_len = 1`) keeps the GEMV path.
  ASSERT_OK_AND_ASSIGN(
      auto dec,
      MoeNodeCode(Wave32OpenCl(),
                  {.experts = 64, .seq_len = 1, .hidden = 128, .inter = 128}));
  EXPECT_FALSE(dec.contains("moe_router_gemm"));
  EXPECT_TRUE(dec.contains("moe_router_gemv"));
}

TEST(SparseMoeLoweringTest,
     CoalescedTiledGroupedMoeInt4LowersAndRespectsGuards) {
  ASSERT_OK_AND_ASSIGN(
      auto b32,
      MoeNodeCode(Wave32OpenCl(),
                  {.experts = 64, .seq_len = 64, .hidden = 256, .inter = 256}));
  ASSERT_TRUE(b32.contains("moe_up_swiglu_grouped"));
  ASSERT_TRUE(b32.contains("moe_down_grouped"));
  EXPECT_THAT(b32["moe_up_swiglu_grouped"], HasSubstr("w_raw[256]"));
  EXPECT_THAT(b32["moe_up_swiglu_grouped"], HasSubstr("ws[1024]"));
  EXPECT_THAT(b32["moe_up_swiglu_grouped"], HasSubstr("s_raw[256]"));
  EXPECT_THAT(b32["moe_down_grouped"], HasSubstr("w_raw[256]"));
  EXPECT_THAT(b32["moe_down_grouped"], HasSubstr("ws[1024]"));

  for (const auto [bs, expected_s_raw] :
       std::vector<std::pair<int, std::string>>{
           {64, "s_raw[128]"}, {128, "s_raw[128]"}, {256, "s_raw[128]"}}) {
    ASSERT_OK_AND_ASSIGN(auto b_code,
                         MoeNodeCode(Wave32OpenCl(), {.experts = 64,
                                                      .seq_len = 64,
                                                      .hidden = 256,
                                                      .inter = 256,
                                                      .block_size = bs}));
    EXPECT_THAT(b_code["moe_up_swiglu_grouped"], HasSubstr("w_raw[256]"));
    EXPECT_THAT(b_code["moe_up_swiglu_grouped"], HasSubstr(expected_s_raw));
    EXPECT_THAT(b_code["moe_down_grouped"], HasSubstr(expected_s_raw));
  }

  // Opt-out env var falls back to the legacy scalar grouped kernel.
  {
    ScopedEnv off("LRT_MOE_GROUPED_TILED", "0");
    ASSERT_OK_AND_ASSIGN(
        auto fallback,
        MoeNodeCode(
            Wave32OpenCl(),
            {.experts = 64, .seq_len = 64, .hidden = 256, .inter = 256}));
    EXPECT_THAT(fallback["moe_up_swiglu_grouped"],
                Not(HasSubstr("w_raw[256]")));
    EXPECT_THAT(fallback["moe_down_grouped"], Not(HasSubstr("w_raw[256]")));
  }

  // Affine zero points disable grouped lowering on OpenCL and fall back to the
  // per-token `moe_up_swiglu` kernel.
  ASSERT_OK_AND_ASSIGN(auto zp, MoeNodeCode(Wave32OpenCl(), {.experts = 64,
                                                             .seq_len = 64,
                                                             .hidden = 256,
                                                             .inter = 256,
                                                             .with_zp = true}));
  EXPECT_FALSE(zp.contains("moe_up_swiglu_grouped"));
  EXPECT_TRUE(zp.contains("moe_up_swiglu"));

  // WebGPU respects the workgroup storage size budget (16 KiB default skips,
  // 32 KiB enables).
  ml_drift::GpuInfo webgpu_16k = Wave32WebGpu();
  webgpu_16k.webgpu_info.max_compute_workgroup_storage_size = 16384;
  ASSERT_OK_AND_ASSIGN(
      auto wg16,
      MoeNodeCode(webgpu_16k,
                  {.experts = 64, .seq_len = 64, .hidden = 256, .inter = 256}));
  EXPECT_THAT(wg16["moe_up_swiglu_grouped"], Not(HasSubstr("w_raw[256]")));

  ml_drift::GpuInfo webgpu_32k = Wave32WebGpu();
  webgpu_32k.webgpu_info.max_compute_workgroup_storage_size = 32768;
  ASSERT_OK_AND_ASSIGN(
      auto wg32,
      MoeNodeCode(webgpu_32k,
                  {.experts = 64, .seq_len = 64, .hidden = 256, .inter = 256}));
  EXPECT_THAT(wg32["moe_up_swiglu_grouped"], HasSubstr("w_raw[256]"));

  // Apple9 SIMD-group wave and Apple10 MPP kernels remain selected over tiled
  // scalar grouped MoE.
  ASSERT_OK_AND_ASSIGN(
      auto apple9,
      MoeNodeCode(Apple9Metal(),
                  {.experts = 64, .seq_len = 64, .hidden = 256, .inter = 256}));
  EXPECT_TRUE(apple9.contains("moe_up_swiglu_wave"));
  EXPECT_TRUE(apple9.contains("moe_down_wave"));
  ASSERT_OK_AND_ASSIGN(
      auto apple10,
      MoeNodeCode(Apple10Metal(),
                  {.experts = 64, .seq_len = 64, .hidden = 256, .inter = 256}));
  EXPECT_TRUE(apple10.contains("moe_up_swiglu_mpp"));
  EXPECT_TRUE(apple10.contains("moe_down_mpp"));
}

TEST(SparseMoeLoweringTest,
     OpenClUsesAtomicGroupTokensCoalescedCombineAndRegisterTopK) {
  ml_drift::GpuInfo cl = OpenClInfo();
  cl.opencl_info.cl_version = ml_drift::OpenClVersion::kCl1_2;
  cl.opencl_info.max_work_group_size_x = 1024;
  cl.opencl_info.max_work_group_size_y = 1024;
  cl.opencl_info.max_work_group_size_z = 64;
  cl.opencl_info.max_work_group_total_size = 1024;

  // Prefill (seq_len=64, 64 experts): all three optimized OpenCL paths active.
  ASSERT_OK_AND_ASSIGN(
      auto code,
      MoeNodeCode(cl,
                  {.experts = 64, .seq_len = 64, .with_bias_and_scale = true}));
  ASSERT_TRUE(code.contains("moe_group_tokens"));
  ASSERT_TRUE(code.contains("moe_combine"));
  ASSERT_TRUE(code.contains("moe_router_topk"));
  EXPECT_THAT(code["moe_group_tokens"], HasSubstr("atomic_inc(&cnt["));
  EXPECT_THAT(code["moe_group_tokens"], HasSubstr("toff[256]"));
  EXPECT_THAT(code["moe_group_tokens"], Not(HasSubstr("stage[256]")));
  EXPECT_THAT(code["moe_combine"], HasSubstr("reqd_work_group_size(32, 4, 1)"));
  EXPECT_THAT(code["moe_combine"], HasSubstr("int t = get_global_id(0)"));
  EXPECT_THAT(code["moe_router_topk"], HasSubstr("__local float red_p[32]"));
  EXPECT_THAT(code["moe_router_topk"], Not(HasSubstr("__local float logits[")));
  EXPECT_THAT(code["moe_router_topk"], HasSubstr("args.expert_bias_buffer["));
  EXPECT_THAT(code["moe_router_topk"],
              HasSubstr("args.per_expert_scale_buffer["));

  // Decode (seq_len=1, 256 experts): register-resident OpenCL top-k active.
  ASSERT_OK_AND_ASSIGN(auto dec_code,
                       MoeNodeCode(cl, {.experts = 256, .seq_len = 1}));
  ASSERT_TRUE(dec_code.contains("moe_router_topk"));
  EXPECT_THAT(dec_code["moe_router_topk"],
              HasSubstr("__local float red_p[32]"));
  EXPECT_THAT(dec_code["moe_router_topk"],
              Not(HasSubstr("__local float logits[")));

  // Explicit opt-out env knobs restore legacy fallback kernels.
  {
    ScopedEnv no_atomic("LRT_MOE_GROUP_ATOMIC", "0");
    ScopedEnv no_coalesced("LRT_MOE_COMBINE_COALESCED", "0");
    ScopedEnv no_reg_topk("LRT_MOE_TOPK_REG", "0");
    ASSERT_OK_AND_ASSIGN(auto fb,
                         MoeNodeCode(cl, {.experts = 64, .seq_len = 64}));
    EXPECT_THAT(fb["moe_group_tokens"], HasSubstr("stage[256]"));
    EXPECT_THAT(fb["moe_group_tokens"], Not(HasSubstr("atomic_inc")));
    EXPECT_THAT(fb["moe_combine"], HasSubstr("int s = get_global_id(0)"));
    EXPECT_THAT(fb["moe_router_topk"], HasSubstr("__local float logits["));
  }

  // WebGPU grouped prefill (`seq_len >= 16`, here `64`) uses coalesced
  // `moe_combine` (`wg_y = 4` with `s >= args.d_slices` guard when
  // `int3(32, 4, 1)` fits, `wg_y = 1` without `s >= args.d_slices` when
  // `max_compute_workgroup_size_y < 4`).
  {
    ml_drift::GpuInfo wg4 = Wave32WebGpu();
    ASSERT_OK_AND_ASSIGN(auto c4,
                         MoeNodeCode(wg4, {.experts = 64, .seq_len = 64}));
    ASSERT_TRUE(c4.contains("moe_combine"));
    EXPECT_THAT(c4["moe_combine"], HasSubstr("s >= args.d_slices"));

    ml_drift::GpuInfo wg1 = Wave32WebGpu();
    wg1.webgpu_info.max_compute_workgroup_size_y = 2;
    ASSERT_OK_AND_ASSIGN(auto c1,
                         MoeNodeCode(wg1, {.experts = 64, .seq_len = 64}));
    ASSERT_TRUE(c1.contains("moe_combine"));
    EXPECT_THAT(c1["moe_combine"], HasSubstr("t >= args.seq_len"));
    EXPECT_THAT(c1["moe_combine"], Not(HasSubstr("s >= args.d_slices")));
  }
}

TEST(SparseMoeLoweringTest, TiledGroupedInt8PerChannelAndBlock32Selection) {
  // Per-channel INT8 activates the 32-accumulator split-half kernel (`tile =
  // 8`, `chunk = 256`, `0x80808080u` uchar4 unpack, scales hoisted into
  // epilogue) across OpenCL, Apple Metal, and 16 KiB WebGPU (`xs[512]` = 8 KiB
  // + `ex[256]` = 4 KiB <= 12.1 KiB).
  ml_drift::GpuInfo wgpu_16k = Wave32WebGpu();
  wgpu_16k.webgpu_info.max_compute_workgroup_storage_size = 16 * 1024;
  for (const ml_drift::GpuInfo& info :
       {Wave32OpenCl(), Apple10Metal(), wgpu_16k}) {
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(info, {.hidden = 256,
                           .inter = 128,
                           .weight_kind = MoeWeightKind::kI8PerChannel}));
    ASSERT_TRUE(code.contains("moe_up_swiglu_grouped"));
    ASSERT_TRUE(code.contains("moe_down_grouped"));
    EXPECT_THAT(code["moe_up_swiglu_grouped"], HasSubstr("0x80808080u"));
    EXPECT_THAT(code["moe_up_swiglu_grouped"], Not(HasSubstr("int blk32")));
    EXPECT_THAT(code["moe_down_grouped"], HasSubstr("0x80808080u"));
    EXPECT_THAT(code["moe_down_grouped"], Not(HasSubstr("int blk32")));
    EXPECT_THAT(code["moe_up_swiglu_grouped"], HasSubstr("xs[512]"));
  }

  // Symmetric block-32 INT8 (Q8_0) routes into the split-half grouped kernel
  // with per-32-channel scale loads instead of the ungrouped decode loop.
  for (const ml_drift::GpuInfo& info :
       {Wave32OpenCl(), Apple10Metal(), wgpu_16k}) {
    ASSERT_OK_AND_ASSIGN(
        auto code,
        MoeNodeCode(info, {.hidden = 256,
                           .inter = 64,
                           .weight_kind = MoeWeightKind::kI8Block32}));
    ASSERT_TRUE(code.contains("moe_up_swiglu_grouped"));
    ASSERT_TRUE(code.contains("moe_down_grouped"));
    EXPECT_THAT(code["moe_up_swiglu_grouped"], HasSubstr("int blk32"));
    EXPECT_THAT(code["moe_down_grouped"], HasSubstr("int blk32"));
  }

  // `k % 32 == 0 && k % 64 != 0` (`hidden = 96`) selects `chunk = 32`
  // (`xs[64]`) and keeps `s_out` tail clamping.
  ASSERT_OK_AND_ASSIGN(
      auto k96,
      MoeNodeCode(Wave32OpenCl(), {.hidden = 96,
                                   .inter = 64,
                                   .weight_kind = MoeWeightKind::kI8Block32}));
  ASSERT_TRUE(k96.contains("moe_up_swiglu_grouped"));
  EXPECT_THAT(k96["moe_up_swiglu_grouped"], HasSubstr("xs[64]"));
  EXPECT_THAT(k96["moe_up_swiglu_grouped"],
              HasSubstr("min(s_out, args.n_slices - 1)"));

  // Affine block-32 INT8 with zero points falls back to the ungrouped decode
  // path (no grouped kernel emitted).
  ASSERT_OK_AND_ASSIGN(
      auto affine_q8,
      MoeNodeCode(Wave32OpenCl(), {.hidden = 256,
                                   .inter = 64,
                                   .with_zp = true,
                                   .weight_kind = MoeWeightKind::kI8Block32}));
  EXPECT_FALSE(affine_q8.contains("moe_up_swiglu_grouped"));
  EXPECT_TRUE(affine_q8.contains("moe_up_swiglu"));

  // `LRT_MOE_GROUPED_INT8_TILED=0` opts out cleanly for both INT8 modes.
  ScopedEnv opt_out("LRT_MOE_GROUPED_INT8_TILED", "0");
  ASSERT_OK_AND_ASSIGN(
      auto pc_off, MoeNodeCode(Wave32OpenCl(),
                               {.hidden = 256,
                                .inter = 128,
                                .weight_kind = MoeWeightKind::kI8PerChannel}));
  ASSERT_TRUE(pc_off.contains("moe_up_swiglu_grouped"));
  EXPECT_THAT(pc_off["moe_up_swiglu_grouped"], Not(HasSubstr("0x80808080u")));
  ASSERT_OK_AND_ASSIGN(
      auto b32_off,
      MoeNodeCode(Wave32OpenCl(), {.hidden = 256,
                                   .inter = 64,
                                   .weight_kind = MoeWeightKind::kI8Block32}));
  EXPECT_FALSE(b32_off.contains("moe_up_swiglu_grouped"));
  EXPECT_TRUE(b32_off.contains("moe_up_swiglu"));
}

// TODO(b/594799841): Add numerical GPU tests for the new MoE paths (FP16-pipe
// INT4 unpack, block 64/128/256 scales, affine zero points on MPP, and
// `moe_router_mpp` top-k agreement with the decode router). These lowering
// tests only check the generated code.

absl::StatusOr<std::vector<LoweredGpuNodeSummary>> SparseMoeRouterNodes(
    const ml_drift::GpuInfo& gpu_info, int seq_len, int hidden = 32) {
  const int kHidden = hidden;
  constexpr int kInter = 16;
  constexpr int kExperts = 8;
  constexpr int kTopK = 2;
  TensorMLD input({.type = Type::kFP32, .shape = {1, seq_len, kHidden}});
  TensorMLD router_w({.type = Type::kFP32,
                      .shape = {kExperts, kHidden},
                      .buffer = std::vector<float>(kExperts * kHidden, 0.1f)});
  TensorMLD gate_w(
      {.type = Type::kFP32,
       .shape = {kExperts * kInter, kHidden},
       .buffer = std::vector<float>(kExperts * kInter * kHidden, 0.1f)});
  TensorMLD up_w(
      {.type = Type::kFP32,
       .shape = {kExperts * kInter, kHidden},
       .buffer = std::vector<float>(kExperts * kInter * kHidden, 0.1f)});
  TensorMLD down_w(
      {.type = Type::kFP32,
       .shape = {kExperts * kHidden, kInter},
       .buffer = std::vector<float>(kExperts * kHidden * kInter, 0.1f)});
  SparseMoeGatedMlpConfig cfg;
  cfg.num_experts = kExperts;
  cfg.num_experts_per_tok = kTopK;
  cfg.hidden_size = kHidden;
  cfg.moe_intermediate_size = kInter;
  cfg.use_sigmoid_gating = false;
  cfg.norm_topk_prob = true;
  cfg.routed_scaling_factor = 1.0f;
  SparseMoeGatedMlpWeights<MlDriftMixinTag> weights;
  weights.router_gate = router_w;
  weights.gate_exps = gate_w;
  weights.up_exps = up_w;
  weights.down_exps = down_w;
  TensorMLD out = SparseMoeGatedMlp(input, cfg, weights);

  ml_drift::GpuModelBuilder builder(gpu_info, {},
                                    ml_drift::CalculationsPrecision::kF32,
                                    ml_drift::TensorStorageType::kBuffer);
  MlDriftBuildContext ctx;
  ctx.gpu_model_builder = &builder;
  ctx.default_float_type = ml_drift::DataType::kFloat32;
  LRT_TENSOR_ASSIGN_OR_RETURN(auto handles, AppendGpuModelBuilder(ctx, {out}));
  std::vector<ml_drift::ValueId> input_ids = {handles.at(input.GetRaw()).id};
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

TEST(SparseMoeRouterLoweringTest,
     UsesScalarOneExpertPerWorkgroupForShortSequences) {
  // Apple Metal with exact Wave32: `seq_len = 1` and `seq_len = 5` emit
  // barrier-free `simd_shuffle_xor` scalar writes (`logits_height` =
  // `num_experts`, 32-thread workgroups) with zero `__local` reduction memory.
  ml_drift::GpuInfo apple_metal = AppleMetalInfo(/*mpp=*/false);
  apple_metal.metal_info.max_work_group_size_x = 1024;
  apple_metal.metal_info.max_work_group_size_y = 1024;
  apple_metal.metal_info.max_work_group_size_z = 64;
  apple_metal.supported_wave_sizes = {32};
  for (int seq_len : {1, 5}) {
    ASSERT_OK_AND_ASSIGN(const auto nodes,
                         SparseMoeRouterNodes(apple_metal, seq_len));
    const std::string gemv = FindNodeCode(nodes, "moe_router_gemv");
    const std::string topk =
        FindNodeCode(nodes, seq_len == 1 ? "moe_up_swiglu" : "moe_router_topk");
    ASSERT_FALSE(gemv.empty());
    ASSERT_FALSE(topk.empty());
    EXPECT_THAT(gemv, HasSubstr("simd_shuffle_xor"));
    EXPECT_THAT(gemv, HasSubstr("int e = "));
    EXPECT_THAT(gemv, Not(HasSubstr("__local float red[")));
    EXPECT_THAT(topk, HasSubstr("+ e) * args.logits_width"));
    if (seq_len == 5) {
      EXPECT_THAT(gemv, HasSubstr("float p4 = 0.0f;"));
    }
  }

  // `seq_len = 8` stays on the 4-expert packed prefill router kernel.
  ASSERT_OK_AND_ASSIGN(const auto prefill_nodes,
                       SparseMoeRouterNodes(apple_metal, /*seq_len=*/8));
  const std::string prefill_gemv =
      FindNodeCode(prefill_nodes, "moe_router_gemv");
  EXPECT_THAT(prefill_gemv, HasSubstr("int es = "));

  // Non-wave OpenCL also lowers `seq_len = 1` to the scalar 1-expert-per-WG
  // layout using a 32-element local reduction.
  ml_drift::GpuInfo opencl_256 = OpenClInfo();
  opencl_256.opencl_info.max_work_group_size_x = 256;
  opencl_256.opencl_info.max_work_group_size_y = 256;
  opencl_256.opencl_info.max_work_group_size_z = 64;
  opencl_256.opencl_info.max_work_group_total_size = 256;
  ASSERT_OK_AND_ASSIGN(const auto opencl_nodes,
                       SparseMoeRouterNodes(opencl_256, /*seq_len=*/1));
  const std::string opencl_gemv = FindNodeCode(opencl_nodes, "moe_router_gemv");
  EXPECT_THAT(opencl_gemv, HasSubstr("int e = "));
  EXPECT_THAT(opencl_gemv, HasSubstr("__local float red[32]"));

  // Odd `d_slices` (`hidden = 36`, `d_slices = 9`) exercises the un-unrolled
  // scalar loop (`s += 32`).
  ASSERT_OK_AND_ASSIGN(
      const auto odd_nodes,
      SparseMoeRouterNodes(apple_metal, /*seq_len=*/2, /*hidden=*/36));
  const std::string odd_gemv = FindNodeCode(odd_nodes, "moe_router_gemv");
  EXPECT_THAT(odd_gemv, HasSubstr("s += 32"));
  EXPECT_THAT(odd_gemv, HasSubstr("float p1 = 0.0f;"));

  // `LRT_ROUTER_GEMV_SCALAR=0` forces the 4-expert packed kernel even for
  // `seq_len = 1`.
  {
    ScopedEnv disable_scalar("LRT_ROUTER_GEMV_SCALAR", "0");
    ASSERT_OK_AND_ASSIGN(const auto packed_nodes,
                         SparseMoeRouterNodes(apple_metal, /*seq_len=*/1));
    EXPECT_THAT(FindNodeCode(packed_nodes, "moe_router_gemv"),
                HasSubstr("int es = "));
  }
}

}  // namespace
}  // namespace litert::tensor::models::common
