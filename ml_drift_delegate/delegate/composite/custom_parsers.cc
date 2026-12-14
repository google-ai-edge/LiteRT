// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ml_drift_delegate/delegate/composite/custom_parsers.h"

#include <memory>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/block_ffw_parser.h"
#include "ml_drift_delegate/delegate/composite/fused_sdpa_cache_update_parser.h"
#include "ml_drift_delegate/delegate/composite/gated_delta_update_parser.h"
#include "ml_drift_delegate/delegate/composite/glu_parser.h"
#include "ml_drift_delegate/delegate/composite/l2_clip_parser.h"
#include "ml_drift_delegate/delegate/composite/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/qkv_norm_rope_parser.h"
#include "ml_drift_delegate/delegate/composite/qsa_indexer_update_parser.h"
#include "ml_drift_delegate/delegate/composite/rope_parser.h"
#include "ml_drift_delegate/delegate/composite/rotated_linear_parser.h"
#include "ml_drift_delegate/delegate/composite/runtime_batched_matmul_parser.h"
#include "ml_drift_delegate/delegate/composite/sdpa_transposed_parser.h"
#include "ml_drift_delegate/delegate/composite/short_conv_step_parser.h"
#include "ml_drift_delegate/delegate/composite/sparse_sdpa_transposed_parser.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "ml_drift_delegate/tflite/unimplemented_operation_parser.h"

namespace litert::ml_drift {
namespace {

bool IsBlockedFfwCompositeName(absl::string_view op_name) {
  return op_name == kBlockedFfwCompositeName ||
         op_name == kBlockFfwCompositeName;
}

}  // namespace

std::unique_ptr<TFLiteOperationParser> CustomOperationParserFactory::Create(
    std::string_view op_name) {
  if (op_name == "odml.cache_update") {
    return std::make_unique<AddValuesToCacheOperationParser>();
  }
  if (op_name == "odml.runtime_bmm") {
    return std::make_unique<RuntimeBatchedMatMulOperationParser>();
  }
  if (op_name == "odml.sdpa_transposed") {
    return std::make_unique<SdpaTransposedOperationParser>(gpu_info_);
  }
  if (op_name == "moe") {
    return std::make_unique<MoeExpertsOperationParser>();
  }
  if (op_name == "odml.rope") {
    return std::make_unique<RopeOperationParser>();
  }
  if (op_name == "odml.swiglu") {
    return std::make_unique<GluOperationParser>();
  }
  if (op_name == kQkvNormRopeType) {
    return std::make_unique<QkvNormRopeOperationParser>();
  }
  if (op_name == kShortConvStepType) {
    return std::make_unique<ShortConvStepOperationParser>();
  }
  if (op_name == kL2ClipType) {
    return std::make_unique<L2ClipOperationParser>();
  }
  if (op_name == "gated_delta_update") {
    return std::make_unique<GatedDeltaUpdateOperationParser>();
  }
  if (op_name == kGatedDeltaBlockCompositeName) {
    return std::make_unique<GatedDeltaUpdateOperationParser>(
        /*block_form=*/true);
  }
  if (op_name == kFusedSdpaCacheUpdateCompositeName) {
    return std::make_unique<FusedSdpaCacheUpdateOperationParser>();
  }
  if (IsBlockedFfwCompositeName(op_name)) {
    return std::make_unique<BlockFfwOperationParser>();
  }
  if (op_name == kQsaIndexerUpdateCompositeName) {
    return std::make_unique<QsaIndexerUpdateOperationParser>();
  }
  if (op_name == kSparseSdpaTransposedCompositeName) {
    return std::make_unique<SparseSdpaTransposedOperationParser>();
  }
  if (op_name == kRotatedLinearCompositeName) {
    return std::make_unique<RotatedLinearOperationParser>();
  }
  return std::make_unique<UnimplementedOperationParser>(op_name);
}

bool CustomOperationParserFactory::SupportsIntegerTypes(
    std::string_view op_name) {
  bool res = op_name == "odml.cache_update" || op_name == "odml.runtime_bmm" ||
             op_name == "moe" || op_name == "odml.rope" ||
             op_name == "odml.sdpa_transposed" || op_name == "odml.swiglu" ||
             op_name == "gated_delta_update" ||
             op_name == kGatedDeltaBlockCompositeName ||
             op_name == kQkvNormRopeType || op_name == kShortConvStepType ||
             op_name == kL2ClipType ||
             op_name == kFusedSdpaCacheUpdateCompositeName ||
             op_name == kQsaIndexerUpdateCompositeName ||
             op_name == kSparseSdpaTransposedCompositeName ||
             op_name == kRotatedLinearCompositeName ||
             IsBlockedFfwCompositeName(op_name);
  return res;
}

bool CustomOperationParserFactory::SupportsBoolTypes(std::string_view op_name) {
  return op_name == "odml.sdpa_transposed" ||
         op_name == kFusedSdpaCacheUpdateCompositeName ||
         op_name == kQsaIndexerUpdateCompositeName ||
         op_name == kSparseSdpaTransposedCompositeName;
}

}  // namespace litert::ml_drift
