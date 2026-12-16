// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/delegate/composite/custom_transformations.h"

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/deduplicate_kronecker_rotations.h"
#include "ml_drift_delegate/delegate/composite/fuse_generic_kronecker_rotations.h"
#include "ml_drift_delegate/delegate/composite/fuse_qkv_norm_rope.h"
#include "ml_drift_delegate/delegate/composite/fuse_sdpa_transposed_reshape.h"
#include "ml_drift_delegate/delegate/composite/fuse_short_conv_step.h"
#include "ml_drift_delegate/delegate/composite/fuse_split_sdpa_cache_update.h"
#include "ml_drift_delegate/delegate/composite/simplify_quantize_and_layout.h"
#include "ml_drift_delegate/delegate/delegate_options.h"

namespace litert::ml_drift {
namespace {

// `fused_sdpa_cache_update_kernel` is verified on Metal, OpenCL, and WebGPU;
// skip rewriting on Vulkan/OpenGL until kernel coverage is established there.
bool SupportsSplitSdpaCacheUpdateFusion(const ::ml_drift::GpuInfo* gpu_info) {
  if (gpu_info == nullptr) {
    return true;
  }
  return gpu_info->IsApiMetal() || gpu_info->IsApiOpenCl() ||
         gpu_info->IsApiWebGpu();
}

}  // namespace

absl::Status ApplyCustomTransformations(
    ::ml_drift::GraphFloat32* graph, const MlDriftDelegateOptions& options,
    const CustomTransformationsContext& context) {
  // Sequentially apply independent custom graph fusions across attention and
  // convolution blocks.
  if (options.enable_qkv_norm_rope_fusion) {
    ABSL_RETURN_IF_ERROR(FuseQkvNormRoPE(graph));
  }
  if (options.enable_short_conv_step_fusion) {
    ABSL_RETURN_IF_ERROR(FuseShortConvStep(graph));
  }
  // TODO(b/585686521): Upstream the generic QDQ and layout cleanup passes to
  // third_party/ml_drift/common/transformations/.
  ABSL_RETURN_IF_ERROR(SimplifyQuantizeAndLayout(graph));
  ABSL_RETURN_IF_ERROR(FuseSdpaTransposedReshape(graph));
  if (SupportsSplitSdpaCacheUpdateFusion(context.gpu_info)) {
    ABSL_RETURN_IF_ERROR(
        FuseSplitSdpaCacheUpdate(graph, context.is_buffer_storage_tensor));
  }
  ABSL_RETURN_IF_ERROR(FuseGenericKroneckerRotations(
      graph, context.tflite_context, context.shared_tensors,
      context.read_external_weight_bytes));
  ABSL_RETURN_IF_ERROR(DeduplicateKroneckerRotations(graph));
  return absl::OkStatus();
}

absl::Status ApplyCustomTransformations(
    ::ml_drift::ir::IrModel* ir_model, const MlDriftDelegateOptions& options,
    const CustomTransformationsContext& context) {
  if (options.enable_short_conv_step_fusion) {
    ABSL_RETURN_IF_ERROR(ir::FuseShortConvStep(ir_model));
  }
  ABSL_RETURN_IF_ERROR(ir::SimplifyQuantizeAndLayout(ir_model));
  ABSL_RETURN_IF_ERROR(ir::FuseSdpaTransposedReshape(ir_model));
  if (SupportsSplitSdpaCacheUpdateFusion(context.gpu_info)) {
    ABSL_RETURN_IF_ERROR(ir::FuseSplitSdpaCacheUpdate(
        ir_model, context.is_buffer_storage_tensor));
  }
  ABSL_RETURN_IF_ERROR(ir::FuseGenericKroneckerRotations(
      ir_model, context.tflite_context, context.shared_tensors,
      context.read_external_weight_bytes));
  ABSL_RETURN_IF_ERROR(ir::DeduplicateKroneckerRotations(ir_model));
  return absl::OkStatus();
}

}  // namespace litert::ml_drift
