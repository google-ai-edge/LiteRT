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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SPARSE_SDPA_TRANSPOSED_PARSER_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SPARSE_SDPA_TRANSPOSED_PARSER_H_

#include <optional>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {

constexpr const char kSparseSdpaTransposedCompositeName[] =
    "odml.sparse_sdpa_transposed";
constexpr const char kSparseSdpaTransposedType[] = "sparse_sdpa_transposed";

// `odml.sparse_sdpa_transposed` computes GQA attention over only the KV
// micro-blocks selected by `topk_block_indices` plus trailing incomplete-block
// tokens.
//
// Inputs:
//   0 query               [B, H_q, S, D]
//   1 key_cache           [B, H_kv, cache_len, D] (or seq at k_ts_idx)
//   2 value_cache         [B, H_kv, D, cache_len] (or seq at v_ts_idx)
//   3 topk_block_indices  [B, S, block_topk] (int32)
//   4 attention_mask      [B_m, 1, S, cache_len] (bool or float)
//   5 params              (optional, GPU graph only) int32 runtime params of
//                         the linear `odml.cache_update` that produced the KV
//                         caches. `params[query_start_param_idx]` is the cache
//                         position of query row 0.
// Outputs:
//   0 attn_out            [B, S, H_q, D]
//
// When `params` is present, `SparsePrepareBlocksOp` restricts its scan for
// partially visible 4-token slices to tokens `[query_start, query_start + S]`
// instead of scanning all `cache_len` mask entries of every query row. This
// requires every query row's visible range to start at token 0 and end at or
// before `query_start + S` (global causal, vision-bidirectional, or padded
// prefix masks); models using non-prefix masks can set `is_causal = false` to
// keep the full scan.
struct SparseSdpaTransposedAttributes {
  int compress_ratio = 4;
  int block_topk = 512;
  float scale = 1.0f;
  int k_ts_idx = 2;
  int v_ts_idx = 3;
  bool from_cache_update = false;
  // Whether the attention mask has prefix visibility ending within the current
  // step's cache write range. Defaults to true to match existing exports;
  // explicit `is_causal = false` keeps the full-cache boundary scan.
  bool is_causal = true;
  // Element type of quantized K/V caches written by `odml.cache_update`:
  // kInt8 (stored as unsigned bytes with offset +128). kUnknown for float.
  ::ml_drift::DataType kv_cache_dtype = ::ml_drift::DataType::kUnknown;
  // Dequantization scales of symmetric per-tensor INT8 K and V caches; absent
  // for float caches.
  std::optional<float> scale_k;
  std::optional<float> scale_v;
  // Index into the optional `params` input of the cache position of query row
  // 0 (the write offset of the producing `odml.cache_update`).
  int query_start_param_idx = 0;
};

// Index of the runtime params tensor among the GPU inputs of
// `odml.cache_update`, and of the optional params input of
// `odml.sparse_sdpa_transposed`.
inline constexpr int kCacheUpdateParamsGpuInput = 2;
inline constexpr int kSparseSdpaParamsGpuInput = 5;

// Returns whether the producing `odml.cache_update` ops provide a valid linear
// runtime params tensor whose write offset matches the query rows of
// `odml.sparse_sdpa_transposed`.
bool CanBindSparseSdpaCacheUpdateParams(
    const SparseSdpaTransposedAttributes& attr,
    const AddValuesToCacheAttributes* k_cache_update_attr,
    const AddValuesToCacheAttributes* v_cache_update_attr,
    const ::ml_drift::BHWC& query_shape, const ::ml_drift::BHWC& k_update_shape,
    bool same_params_tensor);

// Populates `kv_cache_dtype`, `scale_k`, `scale_v`, and `from_cache_update`
// when `k_tensor` and `v_tensor` are symmetric per-tensor INT8 KV caches.
// Prefers the scale recorded on the producing `odml.cache_update` op when
// present, falling back to each tensor's affine quantization scale.
void PopulateSparseSdpaTransposedQuantAttributes(
    const TfLiteTensor& k_tensor, const TfLiteTensor& v_tensor,
    const AddValuesToCacheAttributes* k_cache_update_attr,
    const AddValuesToCacheAttributes* v_cache_update_attr,
    SparseSdpaTransposedAttributes& attr);

// Parses composite attributes, returning defaults when attributes are absent
// and `InvalidArgumentError` if the FlexBuffers buffer is malformed or does not
// have a map root.
absl::StatusOr<SparseSdpaTransposedAttributes>
ParseSparseSdpaTransposedAttributes(const TfLiteNode& tflite_node);

class SparseSdpaTransposedOperationParser : public TFLiteOperationParser {
 public:
  absl::Status IsSupported(const TfLiteContext* context,
                           const TfLiteNode* tflite_node,
                           const TfLiteRegistration*) final;

  void Parse(const TfLiteNode* tflite_node, const TfLiteRegistration*,
             ::ml_drift::GraphFloat32* graph, ObjectReader* reader) final;
};

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_SPARSE_SDPA_TRANSPOSED_PARSER_H_
