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

#include "ml_drift_delegate/delegate/composite/sparse_sdpa_transposed_parser.h"

#include <any>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/qsa_parser_utils.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {
namespace {

constexpr int kQuery = 0;
constexpr int kKeyCache = 1;
constexpr int kValueCache = 2;
constexpr int kTopkBlockIndices = 3;
constexpr int kAttentionMask = 4;
constexpr int kNumInputs = 5;
constexpr int kNumOutputs = 1;

std::optional<float> GetSymmetricPerTensorQuantScale(
    const TfLiteTensor& tensor) {
  if (tensor.quantization.type != kTfLiteAffineQuantization ||
      tensor.quantization.params == nullptr) {
    return std::nullopt;
  }
  const auto* affine_quant =
      static_cast<const TfLiteAffineQuantization*>(tensor.quantization.params);
  if (affine_quant->scale == nullptr || affine_quant->scale->size != 1 ||
      !std::isfinite(affine_quant->scale->data[0]) ||
      affine_quant->scale->data[0] <= 0.0f) {
    return std::nullopt;
  }
  if (affine_quant->zero_point != nullptr &&
      affine_quant->zero_point->size > 0 &&
      (affine_quant->zero_point->size != 1 ||
       affine_quant->zero_point->data[0] != 0)) {
    return std::nullopt;
  }
  return affine_quant->scale->data[0];
}

float GetQuantizedCacheScale(const TfLiteTensor& tensor,
                             const std::optional<float>& cache_update_scale,
                             bool from_cache_update_producer) {
  const std::optional<float> tensor_scale =
      GetSymmetricPerTensorQuantScale(tensor);
  if (!from_cache_update_producer) {
    return tensor_scale.value_or(1.0f);
  }
  const float scale = cache_update_scale.value_or(1.0f);
  if (tensor_scale.has_value() && scale != *tensor_scale) {
    ABSL_LOG(WARNING) << "odml.sparse_sdpa_transposed: quantized cache '"
                      << (tensor.name ? tensor.name : "")
                      << "' is quantized by odml.cache_update with scale "
                      << scale << " but carries quantization scale "
                      << *tensor_scale << "; using " << scale << ".";
  }
  return scale;
}

void RetagQuantizedCacheValue(::ml_drift::Value* value, int tflite_tensor_idx) {
  if (value->tensor.type == ::ml_drift::DataType::kUint8) {
    return;
  }
  value->tensor.ref = tflite_tensor_idx;
  value->quant_params.reset();
  value->tensor.type = ::ml_drift::DataType::kUint8;
}

}  // namespace

bool CanBindSparseSdpaCacheUpdateParams(
    const SparseSdpaTransposedAttributes& attr,
    const AddValuesToCacheAttributes* k_cache_update_attr,
    const AddValuesToCacheAttributes* v_cache_update_attr,
    const ::ml_drift::BHWC& query_shape, const ::ml_drift::BHWC& k_update_shape,
    bool same_params_tensor) {
  if (!attr.is_causal || k_cache_update_attr == nullptr ||
      v_cache_update_attr == nullptr || !same_params_tensor) {
    return false;
  }
  if (k_cache_update_attr->is_ring_buffer.value_or(false) ||
      v_cache_update_attr->is_ring_buffer.value_or(false)) {
    return false;
  }
  if (k_cache_update_attr->token_index_offset_param_idx !=
      v_cache_update_attr->token_index_offset_param_idx) {
    return false;
  }
  const int k_update_seq_len = k_cache_update_attr->k_update_ts_idx == 3
                                   ? k_update_shape.c
                                   : k_update_shape.w;
  return query_shape.w > 0 && k_update_seq_len == query_shape.w;
}

void PopulateSparseSdpaTransposedQuantAttributes(
    const TfLiteTensor& k_tensor, const TfLiteTensor& v_tensor,
    const AddValuesToCacheAttributes* k_cache_update_attr,
    const AddValuesToCacheAttributes* v_cache_update_attr,
    SparseSdpaTransposedAttributes& attr) {
  if (k_tensor.type != kTfLiteInt8) {
    return;
  }
  attr.kv_cache_dtype = ::ml_drift::DataType::kInt8;
  // Quantized cache bytes are stored in the packed layout written by
  // `odml.cache_update`.
  attr.from_cache_update = true;
  const bool k_from_producer = k_cache_update_attr != nullptr;
  const bool v_from_producer = v_cache_update_attr != nullptr;
  attr.scale_k = GetQuantizedCacheScale(
      k_tensor, k_from_producer ? k_cache_update_attr->scale_k : std::nullopt,
      k_from_producer);
  attr.scale_v = GetQuantizedCacheScale(
      v_tensor, v_from_producer ? v_cache_update_attr->scale_v : std::nullopt,
      v_from_producer);
}

absl::StatusOr<SparseSdpaTransposedAttributes>
ParseSparseSdpaTransposedAttributes(const TfLiteNode& tflite_node) {
  SparseSdpaTransposedAttributes attr;
  ABSL_ASSIGN_OR_RETURN(const std::optional<flexbuffers::Map> fb_map,
                        GetQsaCompositeAttrMap(tflite_node));
  if (fb_map.has_value()) {
    const flexbuffers::Map& attr_map = *fb_map;
    if (!attr_map["compress_ratio"].IsNull()) {
      attr.compress_ratio = attr_map["compress_ratio"].AsInt32();
    }
    if (!attr_map["block_topk"].IsNull()) {
      attr.block_topk = attr_map["block_topk"].AsInt32();
    }
    if (!attr_map["scale"].IsNull()) {
      attr.scale = attr_map["scale"].AsFloat();
    }
    if (!attr_map["k_ts_idx"].IsNull()) {
      attr.k_ts_idx = attr_map["k_ts_idx"].AsInt32();
    }
    if (!attr_map["v_ts_idx"].IsNull()) {
      attr.v_ts_idx = attr_map["v_ts_idx"].AsInt32();
    }
    if (!attr_map["from_cache_update"].IsNull()) {
      attr.from_cache_update = attr_map["from_cache_update"].AsBool();
    }
    if (!attr_map["is_causal"].IsNull()) {
      attr.is_causal = attr_map["is_causal"].AsBool();
    }
  }
  return attr;
}

absl::Status SparseSdpaTransposedOperationParser::IsSupported(
    const TfLiteContext* context, const TfLiteNode* tflite_node,
    const TfLiteRegistration*) {
  if (context == nullptr || tflite_node == nullptr ||
      tflite_node->inputs == nullptr || tflite_node->outputs == nullptr ||
      tflite_node->inputs->size != kNumInputs ||
      tflite_node->outputs->size != kNumOutputs) {
    return absl::UnavailableError(
        "odml.sparse_sdpa_transposed expects 5 inputs and 1 output.");
  }
  for (int i : {kQuery, kKeyCache, kValueCache}) {
    ABSL_RETURN_IF_ERROR(PreCheckQsaRuntimeOnlyInput(context, tflite_node, i));
  }
  for (int i : {kTopkBlockIndices, kAttentionMask}) {
    ABSL_RETURN_IF_ERROR(
        PreCheckQsaRuntimeOrConstantInput(context, tflite_node, i));
  }
  ABSL_RETURN_IF_ERROR(PreCheckQsaOutputs(context, tflite_node));

  ABSL_ASSIGN_OR_RETURN(const SparseSdpaTransposedAttributes attr,
                        ParseSparseSdpaTransposedAttributes(*tflite_node));
  if (attr.compress_ratio != 4 || attr.block_topk <= 0 || attr.k_ts_idx != 2 ||
      attr.v_ts_idx != 3) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed requires compress_ratio == 4, "
        "block_topk > 0, k_ts_idx == 2, and v_ts_idx == 3.");
  }

  auto input = [&](int i) -> const TfLiteTensor& {
    return context->tensors[tflite_node->inputs->data[i]];
  };
  auto output = [&](int i) -> const TfLiteTensor& {
    return context->tensors[tflite_node->outputs->data[i]];
  };

  ABSL_RETURN_IF_ERROR(CheckQsaTensorRank(
      input(kQuery), 4, kSparseSdpaTransposedCompositeName, "query"));
  ABSL_RETURN_IF_ERROR(CheckQsaTensorRank(
      input(kKeyCache), 4, kSparseSdpaTransposedCompositeName, "key_cache"));
  ABSL_RETURN_IF_ERROR(
      CheckQsaTensorRank(input(kValueCache), 4,
                         kSparseSdpaTransposedCompositeName, "value_cache"));
  ABSL_RETURN_IF_ERROR(CheckQsaTensorRank(
      input(kTopkBlockIndices), 3, kSparseSdpaTransposedCompositeName,
      "topk_block_indices"));
  ABSL_RETURN_IF_ERROR(CheckQsaTensorRank(input(kAttentionMask), 4,
                                          kSparseSdpaTransposedCompositeName,
                                          "attention_mask"));
  ABSL_RETURN_IF_ERROR(CheckQsaTensorRank(
      output(0), 4, kSparseSdpaTransposedCompositeName, "attn_out"));

  if (!IsQsaFloatType(input(kQuery).type)) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed expects a float query tensor.");
  }
  const TfLiteTensor& kc_tensor = input(kKeyCache);
  const TfLiteTensor& vc_tensor = input(kValueCache);
  if (kc_tensor.type != vc_tensor.type) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed expects matching K and V cache types.");
  }
  const bool quant_kv = kc_tensor.type == kTfLiteInt8;
  if (!IsQsaFloatType(kc_tensor.type) && !quant_kv) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed supports only float or symmetric "
        "per-tensor INT8 KV caches.");
  }
  if (quant_kv && (!GetSymmetricPerTensorQuantScale(kc_tensor).has_value() ||
                   !GetSymmetricPerTensorQuantScale(vc_tensor).has_value())) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed expects symmetric per-tensor "
        "quantization on INT8 KV caches.");
  }
  if (!IsQsaFloatType(output(0).type)) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed expects float attn_out tensor.");
  }
  if (input(kTopkBlockIndices).type != kTfLiteInt32) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed expects int32 topk_block_indices.");
  }
  if (input(kAttentionMask).type != kTfLiteBool &&
      !IsQsaFloatType(input(kAttentionMask).type)) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed expects bool or float attention_mask.");
  }

  const int32_t* q = input(kQuery).dims->data;
  const int32_t* kc = input(kKeyCache).dims->data;
  const int32_t* vc = input(kValueCache).dims->data;
  const int32_t* topk = input(kTopkBlockIndices).dims->data;
  const int32_t* mask = input(kAttentionMask).dims->data;
  const int32_t* out = output(0).dims->data;

  const int num_q_heads = q[1];
  const int seq_len = q[2];
  const int head_dim = q[3];
  const int num_kv_heads = kc[1];
  const int cache_len = kc[2];

  if (q[0] != 1 || kc[0] != 1 || vc[0] != 1 || topk[0] != 1 || mask[0] != 1 ||
      out[0] != 1) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed currently supports batch_size == 1.");
  }
  if (head_dim <= 0 || head_dim > 256 || head_dim % 4 != 0) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed requires head_dim in (0, 256] and "
        "divisible by 4.");
  }
  if (cache_len <= 0 || cache_len % 4 != 0) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed requires cache_len > 0 and divisible "
        "by 4.");
  }
  if (num_kv_heads <= 0 || num_q_heads < num_kv_heads ||
      num_q_heads % num_kv_heads != 0) {
    return absl::InvalidArgumentError(
        "odml.sparse_sdpa_transposed requires num_q_heads divisible by "
        "num_kv_heads.");
  }
  if (kc[3] != head_dim || vc[1] != num_kv_heads || vc[2] != head_dim ||
      vc[3] != cache_len) {
    return absl::InvalidArgumentError(
        "odml.sparse_sdpa_transposed has inconsistent K/V cache shapes.");
  }
  if (topk[1] != seq_len || topk[2] != attr.block_topk) {
    return absl::InvalidArgumentError(
        "odml.sparse_sdpa_transposed topk_block_indices shape must match "
        "[1, S, block_topk].");
  }
  if (mask[1] != 1 || mask[2] != seq_len || mask[3] != cache_len) {
    return absl::InvalidArgumentError(
        "odml.sparse_sdpa_transposed attention_mask must have shape "
        "[1, 1, S, cache_len].");
  }
  if (out[1] != seq_len || out[2] != num_q_heads || out[3] != head_dim) {
    return absl::InvalidArgumentError(
        "odml.sparse_sdpa_transposed output must have shape [1, S, H_q, D].");
  }
  ABSL_ASSIGN_OR_RETURN(
      const TfLiteTensorUsage k_usage,
      GetTfLiteTensorUsage(context, tflite_node->inputs->data[kKeyCache]));
  ABSL_ASSIGN_OR_RETURN(
      const TfLiteTensorUsage v_usage,
      GetTfLiteTensorUsage(context, tflite_node->inputs->data[kValueCache]));
  const bool k_from_cache_update =
      k_usage.producer != nullptr &&
      IsStablehloComposite(k_usage.producer, k_usage.producer_registration,
                           "odml.cache_update");
  const bool v_from_cache_update =
      v_usage.producer != nullptr &&
      IsStablehloComposite(v_usage.producer, v_usage.producer_registration,
                           "odml.cache_update");
  if (k_from_cache_update != v_from_cache_update) {
    return absl::UnimplementedError(
        "odml.sparse_sdpa_transposed expects K and V caches to have matching "
        "odml.cache_update provenance.");
  }
  // Quantized caches are read in the packed layout written by
  // `odml.cache_update`, so they must be graph inputs (external GPU cache
  // buffers) or GPU-supported `odml.cache_update` outputs, and must have a
  // single consumer so in-place kUint8 retagging cannot affect other ops.
  if (quant_kv) {
    AddValuesToCacheOperationParser cache_update_parser;
    for (const TfLiteTensorUsage& usage : {k_usage, v_usage}) {
      if (usage.num_consumers != 1) {
        return absl::UnimplementedError(
            "odml.sparse_sdpa_transposed expects quantized KV caches to be "
            "consumed only by this node.");
      }
      if (usage.producer != nullptr) {
        if (!IsStablehloComposite(usage.producer, usage.producer_registration,
                                  "odml.cache_update")) {
          return absl::UnimplementedError(
              "odml.sparse_sdpa_transposed expects quantized KV caches to be "
              "graph inputs or odml.cache_update outputs.");
        }
        if (!cache_update_parser
                 .IsSupported(context, usage.producer,
                              usage.producer_registration)
                 .ok()) {
          return absl::UnimplementedError(
              "odml.sparse_sdpa_transposed expects producing "
              "odml.cache_update to be GPU-supported.");
        }
      }
    }
  }
  return absl::OkStatus();
}

void SparseSdpaTransposedOperationParser::Parse(
    const TfLiteNode* tflite_node, const TfLiteRegistration*,
    ::ml_drift::GraphFloat32* graph, ObjectReader* reader) {
  ::ml_drift::Value* key_cache_val = reader->ReadValue(kKeyCache);
  ::ml_drift::Value* value_cache_val = reader->ReadValue(kValueCache);
  const TfLiteTensor* k_tensor = reader->GetInputTensor(kKeyCache);
  const TfLiteTensor* v_tensor = reader->GetInputTensor(kValueCache);

  ::ml_drift::Node* key_producer = graph->FindProducer(key_cache_val->id);
  const AddValuesToCacheAttributes* k_cache_update_attr = nullptr;
  if (key_producer != nullptr &&
      key_producer->operation.type == kAddValuesToCacheType) {
    k_cache_update_attr = &std::any_cast<const AddValuesToCacheAttributes&>(
        key_producer->operation.attributes);
  }
  ::ml_drift::Node* value_producer = graph->FindProducer(value_cache_val->id);
  const AddValuesToCacheAttributes* v_cache_update_attr = nullptr;
  if (value_producer != nullptr &&
      value_producer->operation.type == kAddValuesToCacheType) {
    v_cache_update_attr = &std::any_cast<const AddValuesToCacheAttributes&>(
        value_producer->operation.attributes);
  }

  const bool quant_kv = k_tensor != nullptr && k_tensor->type == kTfLiteInt8;
  // Quantized caches entering the GPU partition directly (IsSupported() checked
  // that they are single-consumer graph inputs or GPU-supported
  // odml.cache_update outputs).
  if (quant_kv && key_producer == nullptr) {
    RetagQuantizedCacheValue(key_cache_val,
                             tflite_node->inputs->data[kKeyCache]);
  }
  if (quant_kv && value_producer == nullptr) {
    RetagQuantizedCacheValue(value_cache_val,
                             tflite_node->inputs->data[kValueCache]);
  }

  SparseSdpaTransposedAttributes attr =
      ParseSparseSdpaTransposedAttributes(*tflite_node)
          .value_or(SparseSdpaTransposedAttributes{});
  if (k_cache_update_attr != nullptr && v_cache_update_attr != nullptr) {
    attr.from_cache_update = true;
  }
  if (quant_kv) {
    PopulateSparseSdpaTransposedQuantAttributes(
        *k_tensor, *v_tensor, k_cache_update_attr, v_cache_update_attr, attr);
  }

  ::ml_drift::Node* node = graph->NewNode();
  node->operation.type = kSparseSdpaTransposedType;
  AddQsaRuntimeOrConstInputs(*tflite_node, node, graph, reader);
  // Append the runtime params of the producing linear `odml.cache_update` so
  // the GPU kernel can bound its mask scan to the tokens written by this step.
  const std::vector<::ml_drift::Value*> node_inputs =
      graph->FindInputs(node->id);
  if (k_cache_update_attr != nullptr && v_cache_update_attr != nullptr &&
      node_inputs.size() == kSparseSdpaParamsGpuInput) {
    const std::vector<::ml_drift::Value*> k_producer_inputs =
        graph->FindInputs(key_producer->id);
    const std::vector<::ml_drift::Value*> v_producer_inputs =
        graph->FindInputs(value_producer->id);
    if (k_producer_inputs.size() > kCacheUpdateParamsGpuInput &&
        v_producer_inputs.size() > kCacheUpdateParamsGpuInput &&
        CanBindSparseSdpaCacheUpdateParams(
            attr, k_cache_update_attr, v_cache_update_attr,
            node_inputs[kQuery]->tensor.shape,
            k_producer_inputs[0]->tensor.shape,
            k_producer_inputs[kCacheUpdateParamsGpuInput]->id ==
                v_producer_inputs[kCacheUpdateParamsGpuInput]->id)) {
      graph->AddConsumer(node->id,
                         k_producer_inputs[kCacheUpdateParamsGpuInput]->id);
      attr.query_start_param_idx =
          k_cache_update_attr->token_index_offset_param_idx;
    }
  }
  reader->AddOutputs(node);
  node->operation.attributes = std::move(attr);
}

}  // namespace litert::ml_drift
