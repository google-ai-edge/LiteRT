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

#include "ml_drift_delegate/delegate/composite/ir/custom_parsers.h"

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "ml_drift_delegate/delegate/composite/block_ffw_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/block_ffw_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/fused_sdpa_cache_update_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/gated_delta_update_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/glu_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/l2_clip_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/moe_experts_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/qkv_norm_rope_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/qsa_indexer_update_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/rope_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/rotated_linear_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/runtime_batched_matmul_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/sdpa_transposed_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/short_conv_step_parser.h"
#include "ml_drift_delegate/delegate/composite/ir/sparse_sdpa_transposed_parser.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"

namespace litert::ml_drift::ir {

CustomIrOpMap GetCustomParsers() {
  CustomIrOpMap parsers;

  parsers["odml.cache_update"] = GetAddValuesToCacheParser();
  parsers[kBlockedFfwCompositeName] = GetBlockFfwParser();
  parsers[kBlockFfwCompositeName] = GetBlockFfwParser();
  parsers["odml.fused_sdpa_cache_update"] = GetFusedSdpaCacheUpdateParser();
  parsers["moe"] = GetMoeExpertsParser();
  parsers["odml.runtime_bmm"] = GetRuntimeBatchedMatMulParser();
  parsers["odml.sdpa_transposed"] = GetSdpaTransposedParser();
  parsers["odml.rope"] = GetRopeParser();
  parsers["odml.swiglu"] = GetGluParser();
  parsers["odml.qkv_norm_rope"] = GetQkvNormRopeParser();
  parsers["odml.short_conv_step"] = GetShortConvStepParser();
  parsers["odml.l2_clip"] = GetL2ClipParser();
  parsers["gated_delta_update"] = GetGatedDeltaUpdateParser();
  parsers["odml.gated_delta_block"] = GetGatedDeltaBlockParser();
  parsers["odml.qsa_indexer_update"] = GetQsaIndexerUpdateParser();
  parsers["odml.sparse_sdpa_transposed"] = GetSparseSdpaTransposedParser();
  parsers["odml.rotated_linear"] = GetRotatedLinearParser();

  return parsers;
}

}  // namespace litert::ml_drift::ir
