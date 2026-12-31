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

#include "ml_drift_delegate/delegate/shared_memory_manager/gf32_graph_adapter.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "tflite/core/c/common.h"
#include "tflite/kernels/kernel_util.h"

namespace ml_drift {

BHWC GraphFloat32Adapter::GetValueShape(uint32_t value_id) const {
  return graph_.GetValue(value_id)->tensor.shape;
}

void GraphFloat32Adapter::SetValueType(uint32_t value_id, DataType type) {
  graph_.GetValue(value_id)->tensor.type = type;
}

void GraphFloat32Adapter::SetValueShapeAndType(uint32_t value_id,
                                               const BHWC& shape,
                                               DataType type) {
  Value* value = graph_.GetValue(value_id);
  value->tensor.shape = shape;
  value->tensor.type = type;
}

DataType GraphFloat32Adapter::ResolveSharedTensorType(
    uint32_t shared_tensor_id, DataType default_data_type) const {
  DataType data_type = default_data_type;
  if (default_data_type == DataType::kFloat32) {
    std::vector<uint32_t> consumers = FindConsumerOps(shared_tensor_id);
    if (!consumers.empty() && OpHasInputs(consumers[0])) {
      data_type = DataType::kFloat16;
      data_type = GetOpFirstInputType(consumers[0]);
    }
  }
  return data_type;
}

void GraphFloat32Adapter::UploadTensorData(
    const TfLiteTensor& tensor, const float* weights_data_ptr,
    TensorDescriptor& tensor_desc) const {
  // Support uploading float16 data for float16 tensors, otherwise upload float
  // data. This is used for the models with fp16 weights from MediaPipe. (e.g.
  // inpainting models)
  if (tensor_desc.GetDataType() == DataType::kFloat16) {
    if (tensor.type == TfLiteType::kTfLiteFloat16) {
      tensor_desc.UploadData<half>(reinterpret_cast<half*>(tensor.data.f16));
    } else {
      int num_elements = tflite::NumElements(&tensor);
      std::vector<half> half_data(num_elements);
      for (int i = 0; i < num_elements; ++i) {
        half_data[i] = half(weights_data_ptr[i]);
      }
      tensor_desc.UploadData<half>(half_data.data());
    }
  } else {  // FLOAT32
    if (tensor.type == TfLiteType::kTfLiteFloat16) {
      int num_elements = tflite::NumElements(&tensor);
      std::vector<float> float_data(num_elements);
      const half* f16_ptr = reinterpret_cast<const half*>(tensor.data.f16);
      for (int i = 0; i < num_elements; ++i) {
        float_data[i] = static_cast<float>(f16_ptr[i]);
      }
      tensor_desc.UploadData<float>(float_data.data());
    } else {
      tensor_desc.UploadData<float>(weights_data_ptr);
    }
  }
}

std::vector<uint32_t> GraphFloat32Adapter::FindConsumerOps(
    uint32_t value_id) const {
  std::vector<Node*> consumers = graph_.FindConsumers(value_id);
  std::vector<uint32_t> op_ids;
  op_ids.reserve(consumers.size());
  for (const Node* node : consumers) {
    op_ids.push_back(node->id);
  }
  return op_ids;
}

std::string GraphFloat32Adapter::GetOpTypeName(uint32_t op_id) const {
  return graph_.GetNode(op_id)->operation.type;
}

bool GraphFloat32Adapter::OpHasInputs(uint32_t op_id) const {
  return !graph_.FindInputs(op_id).empty();
}

BHWC GraphFloat32Adapter::GetOpFirstInputShape(uint32_t op_id) const {
  return graph_.FindInputs(op_id)[0]->tensor.shape;
}

DataType GraphFloat32Adapter::GetOpFirstInputType(uint32_t op_id) const {
  return graph_.FindInputs(op_id)[0]->tensor.type;
}

int GraphFloat32Adapter::GetOpInputCount(uint32_t op_id) const {
  return graph_.FindInputs(op_id).size();
}

const std::any& GraphFloat32Adapter::GetOpAttributes(uint32_t op_id) const {
  return graph_.GetNode(op_id)->operation.attributes;
}

uint32_t GraphFloat32Adapter::AddConstantInput(uint32_t global_tensor_id,
                                               const BHWC& shape, DataType type,
                                               uint32_t consumer_op_id) {
  Value* value = graph_.NewValue();
  value->tensor.ref = global_tensor_id;
  value->tensor.type = type;
  value->tensor.shape = shape;
  value->tensor.is_variable_input = false;
  graph_.AddConsumer(consumer_op_id, value->id);
  return value->id;
}

bool GraphFloat32Adapter::MultiplyOpOutputChannels(
    uint32_t op_id, const std::vector<float>& multipliers) {
  const std::vector<Value*> outputs = graph_.FindOutputs(op_id);
  if (outputs.size() != 1 ||
      static_cast<size_t>(outputs[0]->tensor.shape.c) != multipliers.size()) {
    return false;
  }
  Value* output = outputs[0];
  Node* mul_node = nullptr;
  if (!graph_.InsertNodeAfter(op_id, &mul_node).ok()) {
    return false;
  }
  Tensor<Linear, DataType::kFloat32> multipliers_tensor;
  multipliers_tensor.shape = Linear(multipliers.size());
  multipliers_tensor.data = multipliers;
  ElementwiseAttributes attributes;
  attributes.param = std::move(multipliers_tensor);
  mul_node->operation.type = ToString(OperationType::kMul);
  mul_node->operation.attributes = std::move(attributes);

  // `output` keeps its consumers and is produced by the MUL op from now on.
  Value* op_output = graph_.NewValue();
  op_output->tensor.type = output->tensor.type;
  op_output->tensor.shape = output->tensor.shape;
  graph_.SetProducer(mul_node->id, output->id);
  graph_.SetProducer(op_id, op_output->id);
  graph_.AddConsumer(mul_node->id, op_output->id);
  return true;
}

}  // namespace ml_drift
