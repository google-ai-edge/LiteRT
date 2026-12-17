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

#include "ml_drift_delegate/delegate/composite/ir/sparse_sdpa_transposed_parser.h"

#include <any>
#include <utility>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/add_values_to_cache_parser.h"
#include "ml_drift_delegate/delegate/composite/sparse_sdpa_transposed_parser.h"
#include "ml_drift_delegate/tflite/convert/convert_aux.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "tflite/c/common.h"

namespace litert::ml_drift::ir {
namespace {

void RetagQuantizedCacheTensor(::ml_drift::ir::IrModel& ir_model,
                               ::ml_drift::ir::IrTensorId tensor_id) {
  ::ml_drift::ir::IrTensor* tensor = ir_model.GetMutableTensor(tensor_id);
  if (tensor->desc.GetDataType() == ::ml_drift::DataType::kUint8) {
    return;
  }
  ir_model.ResetQuantParams(tensor_id);
  tensor->desc.SetDataType(::ml_drift::DataType::kUint8);
}

absl::Status SparseSdpaTransposedIsSupported(
    const TfLiteContext* context, const TfLiteNode* tflite_node,
    const TfLiteRegistration* registration) {
  return ::litert::ml_drift::SparseSdpaTransposedOperationParser().IsSupported(
      context, tflite_node, registration);
}

void SparseSdpaTransposedConvert(
    const TfLiteContext& context, const TfLiteNode& tflite_node,
    const TfLiteRegistration& /*registration*/,
    absl::flat_hash_map<int, ::ml_drift::ir::IrTensorId>& tensor_map,
    const IrModelBuilderOptions& /*options*/,
    ::ml_drift::ir::IrModel& ir_model) {
  const TfLiteTensor& k_tensor = context.tensors[tflite_node.inputs->data[1]];
  const TfLiteTensor& v_tensor = context.tensors[tflite_node.inputs->data[2]];
  const ::ml_drift::ir::IrTensorId key_cache_id =
      tensor_map[tflite_node.inputs->data[1]];
  const ::ml_drift::ir::IrTensorId value_cache_id =
      tensor_map[tflite_node.inputs->data[2]];

  ::ml_drift::ir::IrOp* key_producer = ir_model.FindProducer(key_cache_id);
  const AddValuesToCacheAttributes* k_cache_update_attr = nullptr;
  if (key_producer != nullptr && key_producer->name == kAddValuesToCacheType) {
    k_cache_update_attr =
        &std::any_cast<const AddValuesToCacheAttributes&>(key_producer->attr);
  }
  ::ml_drift::ir::IrOp* value_producer = ir_model.FindProducer(value_cache_id);
  const AddValuesToCacheAttributes* v_cache_update_attr = nullptr;
  if (value_producer != nullptr &&
      value_producer->name == kAddValuesToCacheType) {
    v_cache_update_attr =
        &std::any_cast<const AddValuesToCacheAttributes&>(value_producer->attr);
  }

  const bool quant_kv = k_tensor.type == kTfLiteInt8;
  // Quantized caches entering the GPU partition directly (IsSupported() checked
  // that they are single-consumer graph inputs or GPU-supported
  // odml.cache_update outputs).
  if (quant_kv && key_producer == nullptr) {
    RetagQuantizedCacheTensor(ir_model, key_cache_id);
  }
  if (quant_kv && value_producer == nullptr) {
    RetagQuantizedCacheTensor(ir_model, value_cache_id);
  }

  ::ml_drift::ir::IrOp* op = ir_model.add_op();
  op->name = kSparseSdpaTransposedType;

  AddNodeInputs(context, tflite_node, tensor_map, /*layout=*/{}, ir_model, op);
  for (int i = 0; i < tflite_node.outputs->size; ++i) {
    ir_model.SetProducer(tensor_map[tflite_node.outputs->data[i]], op->id);
  }

  ::litert::ml_drift::SparseSdpaTransposedAttributes attr =
      ::litert::ml_drift::ParseSparseSdpaTransposedAttributes(tflite_node)
          .value_or(::litert::ml_drift::SparseSdpaTransposedAttributes{});
  if (k_cache_update_attr != nullptr && v_cache_update_attr != nullptr) {
    attr.from_cache_update = true;
  }
  if (quant_kv) {
    ::litert::ml_drift::PopulateSparseSdpaTransposedQuantAttributes(
        k_tensor, v_tensor, k_cache_update_attr, v_cache_update_attr, attr);
  }
  // Append the runtime params of the producing linear `odml.cache_update` so
  // the GPU kernel can bound its mask scan to the tokens written by this step.
  if (k_cache_update_attr != nullptr && v_cache_update_attr != nullptr &&
      op->inputs.size() == ::litert::ml_drift::kSparseSdpaParamsGpuInput &&
      key_producer->inputs.size() >
          ::litert::ml_drift::kCacheUpdateParamsGpuInput &&
      value_producer->inputs.size() >
          ::litert::ml_drift::kCacheUpdateParamsGpuInput) {
    const ::ml_drift::ir::IrTensor* query_tensor =
        ir_model.tensor(op->inputs[0]);
    const ::ml_drift::ir::IrTensor* k_update_tensor =
        ir_model.tensor(key_producer->inputs[0]);
    const ::ml_drift::ir::IrTensorId k_params_id =
        key_producer->inputs[::litert::ml_drift::kCacheUpdateParamsGpuInput];
    const ::ml_drift::ir::IrTensorId v_params_id =
        value_producer->inputs[::litert::ml_drift::kCacheUpdateParamsGpuInput];
    if (query_tensor != nullptr && k_update_tensor != nullptr &&
        ::litert::ml_drift::CanBindSparseSdpaCacheUpdateParams(
            attr, k_cache_update_attr, v_cache_update_attr,
            query_tensor->desc.GetBHWCShape(),
            k_update_tensor->desc.GetBHWCShape(), k_params_id == v_params_id)) {
      ir_model.AddConsumer(k_params_id, op->id);
      attr.query_start_param_idx =
          k_cache_update_attr->token_index_offset_param_idx;
    }
  }
  op->attr = std::move(attr);
}

}  // namespace

CustomIrOpParser GetSparseSdpaTransposedParser() {
  return {
      .is_supported = SparseSdpaTransposedIsSupported,
      .convert = SparseSdpaTransposedConvert,
  };
}

}  // namespace litert::ml_drift::ir
