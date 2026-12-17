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

#include "ml_drift_delegate/delegate/composite/fuse_generic_kronecker_rotations.h"

#include <any>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "fp16.h"  // from @FP16
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/graph_transform_utils.h"
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/common.h"
#include "tflite/kernels/kernel_util.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::Convolution2DAttributes;
using ::ml_drift::DataType;
using ::ml_drift::FullyConnectedAttributes;
using ::ml_drift::FullyConnectedInt8Attributes;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Node;
using ::ml_drift::NodeId;
using ::ml_drift::OHWI;
using ::ml_drift::OperationType;
using ::ml_drift::Value;
using ::ml_drift::ValueId;
using ::ml_drift::ir::IrModel;
using ::ml_drift::ir::IrOp;
using ::ml_drift::ir::IrOpId;
using ::ml_drift::ir::IrTensor;
using ::ml_drift::ir::IrTensorId;

template <typename TensorType>
absl::Span<const typename TensorType::TensorStorageType::value_type>
GetTensorSpan(const TensorType& t) {
  if (!t.spanned_data.empty()) {
    return absl::MakeConstSpan(t.spanned_data.data(), t.spanned_data.size());
  }
  return absl::MakeConstSpan(t.data.data(), t.data.size());
}

bool IsSupportedRotationDataType(DataType type) {
  return type == DataType::kFloat32 || type == DataType::kFloat16;
}

bool HasSquareMatrixDims(const TfLiteIntArray* dims, int dim) {
  if (dims == nullptr || dims->size < 2 || dims->data[0] != dim ||
      dims->data[dims->size - 1] != dim) {
    return false;
  }
  for (int i = 1; i + 1 < dims->size; ++i) {
    if (dims->data[i] != 1) return false;
  }
  return true;
}

// Extracts a square `[dim, dim]` row-major float weight matrix from a constant
// or externalized TFLite tensor (float32, float16, or per-tensor/per-channel
// affine int8 with `quantized_dimension == 0`), matching
// `ExtractRotatedLinearHostWeight` bit-for-bit so CSE can merge with sibling
// `odml.rotated_linear` ops.
std::optional<std::vector<float>> ExtractSquareMatrixFromTfLiteTensor(
    const TfLiteContext* context, int tflite_tensor_id, int dim,
    const ExternalWeightBytesReader& read_external_weight_bytes) {
  if (context == nullptr || context->tensors == nullptr ||
      tflite_tensor_id < 0 ||
      static_cast<size_t>(tflite_tensor_id) >= context->tensors_size) {
    return std::nullopt;
  }
  const TfLiteTensor& tensor = context->tensors[tflite_tensor_id];
  if (!HasSquareMatrixDims(tensor.dims, dim)) {
    return std::nullopt;
  }
  absl::Span<const uint8_t> raw_bytes;
  if (tflite::IsConstantTensor(&tensor) && tensor.data.raw_const != nullptr) {
    raw_bytes = absl::MakeConstSpan(
        reinterpret_cast<const uint8_t*>(tensor.data.raw_const), tensor.bytes);
  } else if (read_external_weight_bytes != nullptr) {
    raw_bytes = read_external_weight_bytes(tflite_tensor_id);
  }
  if (raw_bytes.empty()) {
    return std::nullopt;
  }
  if (dim <= 0 ||
      static_cast<size_t>(dim) >
          std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
    return std::nullopt;
  }
  const size_t total = static_cast<size_t>(dim) * static_cast<size_t>(dim);
  if (tensor.type == kTfLiteFloat32 &&
      tensor.quantization.type == kTfLiteNoQuantization) {
    if (raw_bytes.size() / sizeof(float) < total) return std::nullopt;
    const auto* src = reinterpret_cast<const float*>(raw_bytes.data());
    return std::vector<float>(src, src + total);
  }
  if (tensor.type == kTfLiteFloat16 &&
      tensor.quantization.type == kTfLiteNoQuantization) {
    if (raw_bytes.size() / sizeof(uint16_t) < total) return std::nullopt;
    const auto* src = reinterpret_cast<const uint16_t*>(raw_bytes.data());
    std::vector<float> out(total);
    for (size_t i = 0; i < total; ++i) {
      out[i] = fp16_ieee_to_fp32_value(src[i]);
    }
    return out;
  }
  if (tensor.type == kTfLiteInt8 &&
      tensor.quantization.type == kTfLiteAffineQuantization &&
      tensor.quantization.params != nullptr) {
    if (raw_bytes.size() < total) return std::nullopt;
    const auto* q = static_cast<const TfLiteAffineQuantization*>(
        tensor.quantization.params);
    if (q->quantized_dimension != 0 || q->scale == nullptr ||
        (q->scale->size != 1 && q->scale->size != dim)) {
      return std::nullopt;
    }
    if (q->zero_point != nullptr && q->zero_point->size != 0 &&
        q->zero_point->size != 1 && q->zero_point->size != q->scale->size) {
      return std::nullopt;
    }
    const auto* quantized = reinterpret_cast<const int8_t*>(raw_bytes.data());
    std::vector<float> out(total);
    for (int o = 0; o < dim; ++o) {
      const float sc =
          q->scale->size == 1 ? q->scale->data[0] : q->scale->data[o];
      const float zp = (q->zero_point != nullptr && q->zero_point->size > 0)
                           ? static_cast<float>(q->zero_point->size == 1
                                                    ? q->zero_point->data[0]
                                                    : q->zero_point->data[o])
                           : 0.0f;
      for (int i = 0; i < dim; ++i) {
        const size_t idx = static_cast<size_t>(o) * dim + i;
        out[idx] = sc * (static_cast<float>(quantized[idx]) - zp);
      }
    }
    return out;
  }
  return std::nullopt;
}

std::optional<std::vector<float>> ExtractInlineInt8SquareMatrix(
    const FullyConnectedInt8Attributes& attr, int dim) {
  if (!GetTensorSpan(attr.bias).empty() ||
      attr.weights.shape != OHWI(dim, 1, 1, dim)) {
    return std::nullopt;
  }
  const size_t total = static_cast<size_t>(dim) * dim;
  const absl::Span<const int8_t> weights_span = GetTensorSpan(attr.weights);
  if (weights_span.size() < total) {
    return std::nullopt;
  }
  const int scale_o = attr.scale.shape.o;
  const absl::Span<const float> scale_span = GetTensorSpan(attr.scale);
  if (attr.scale.shape.h != 1 || attr.scale.shape.w != 1 ||
      attr.scale.shape.i != 1 || (scale_o != 1 && scale_o != dim) ||
      scale_span.size() < static_cast<size_t>(scale_o)) {
    return std::nullopt;
  }
  const absl::Span<const int32_t> zp_span = GetTensorSpan(attr.zero_point);
  const bool has_zp = !zp_span.empty();
  int zp_o = 0;
  if (has_zp) {
    zp_o = attr.zero_point.shape.o;
    if (attr.zero_point.shape.h != 1 || attr.zero_point.shape.w != 1 ||
        attr.zero_point.shape.i != 1 || (zp_o != 1 && zp_o != dim) ||
        zp_span.size() < static_cast<size_t>(zp_o)) {
      return std::nullopt;
    }
  }
  std::vector<float> out(total);
  for (int o = 0; o < dim; ++o) {
    const float sc = scale_o == 1 ? scale_span[0] : scale_span[o];
    const float zp = has_zp ? (zp_o == 1 ? zp_span[0] : zp_span[o]) : 0.0f;
    for (int i = 0; i < dim; ++i) {
      const size_t idx = static_cast<size_t>(o) * dim + i;
      out[idx] = sc * (static_cast<float>(weights_span[idx]) - zp);
    }
  }
  return out;
}

std::optional<std::vector<float>> ExtractInlineFloatLinearSquareMatrix(
    const std::string& op_type, const std::any& attr_any, int dim) {
  const size_t total = static_cast<size_t>(dim) * dim;
  if (op_type == ToString(OperationType::kFullyConnected)) {
    if (attr_any.type() != typeid(FullyConnectedAttributes)) {
      return std::nullopt;
    }
    const auto& attr = std::any_cast<const FullyConnectedAttributes&>(attr_any);
    const absl::Span<const float> weights_span = GetTensorSpan(attr.weights);
    if (!GetTensorSpan(attr.bias).empty() ||
        attr.weights.shape != OHWI(dim, 1, 1, dim) ||
        weights_span.size() < total) {
      return std::nullopt;
    }
    return std::vector<float>(weights_span.begin(),
                              weights_span.begin() + total);
  }
  if (op_type == ToString(OperationType::kConvolution2D)) {
    if (attr_any.type() != typeid(Convolution2DAttributes)) {
      return std::nullopt;
    }
    const auto& attr = std::any_cast<const Convolution2DAttributes&>(attr_any);
    if (!GetTensorSpan(attr.bias).empty() || attr.groups != 1 ||
        attr.strides.h != 1 || attr.strides.w != 1 || attr.dilations.h != 1 ||
        attr.dilations.w != 1 || attr.padding.prepended.h != 0 ||
        attr.padding.prepended.w != 0 || attr.padding.appended.h != 0 ||
        attr.padding.appended.w != 0) {
      return std::nullopt;
    }
    const auto* w_f32 =
        std::get_if<::ml_drift::Tensor<OHWI, DataType::kFloat32>>(
            &attr.weights);
    if (w_f32 == nullptr || w_f32->shape != OHWI(dim, 1, 1, dim)) {
      return std::nullopt;
    }
    const absl::Span<const float> weights_span = GetTensorSpan(*w_f32);
    if (weights_span.size() < total) {
      return std::nullopt;
    }
    return std::vector<float>(weights_span.begin(),
                              weights_span.begin() + total);
  }
  return std::nullopt;
}

struct ExtractedLinearGraph {
  std::vector<float> weights;
  std::optional<ValueId> shared_weight_id;
};

std::optional<ExtractedLinearGraph> TryExtractSquareLinearGraph(
    const GraphFloat32* graph, const Node* node, int dim,
    const TfLiteContext* tflite_context,
    const SharedConstTensorsMap* shared_tensors,
    const ExternalWeightBytesReader& read_external_weight_bytes) {
  if (node == nullptr) return std::nullopt;
  const auto inputs = graph->FindInputs(node->id);
  const std::string fc_int8_name = ToString(OperationType::kFullyConnectedInt8);
  if (node->operation.type == fc_int8_name) {
    if (node->operation.attributes.type() !=
        typeid(FullyConnectedInt8Attributes)) {
      return std::nullopt;
    }
    const auto& attr = std::any_cast<const FullyConnectedInt8Attributes&>(
        node->operation.attributes);
    if (inputs.size() == 1) {
      auto w = ExtractInlineInt8SquareMatrix(attr, dim);
      if (!w.has_value()) return std::nullopt;
      return ExtractedLinearGraph{.weights = std::move(*w)};
    }
    if (inputs.size() == 2 && inputs[1] != nullptr &&
        GetTensorSpan(attr.bias).empty() &&
        attr.weights.shape == OHWI(dim, 1, 1, dim)) {
      if (auto w = ExtractInlineInt8SquareMatrix(attr, dim); w.has_value()) {
        return ExtractedLinearGraph{.weights = std::move(*w),
                                    .shared_weight_id = inputs[1]->id};
      }
      if (shared_tensors != nullptr) {
        auto it = shared_tensors->find(inputs[1]->id);
        if (it != shared_tensors->end()) {
          auto w = ExtractSquareMatrixFromTfLiteTensor(
              tflite_context, it->second.tflite_tensor_id, dim,
              read_external_weight_bytes);
          if (w.has_value()) {
            return ExtractedLinearGraph{.weights = std::move(*w),
                                        .shared_weight_id = inputs[1]->id};
          }
        }
      }
    }
    return std::nullopt;
  }

  if (inputs.size() == 1) {
    auto w = ExtractInlineFloatLinearSquareMatrix(
        node->operation.type, node->operation.attributes, dim);
    if (!w.has_value()) return std::nullopt;
    return ExtractedLinearGraph{.weights = std::move(*w)};
  }
  return std::nullopt;
}

struct ExtractedLinearIr {
  std::vector<float> weights;
  std::optional<IrTensorId> shared_weight_id;
};

std::optional<ExtractedLinearIr> TryExtractSquareLinearIr(
    const IrModel* model, const IrOp* op, int dim,
    const TfLiteContext* tflite_context,
    const SharedConstTensorsMap* shared_tensors,
    const ExternalWeightBytesReader& read_external_weight_bytes) {
  if (op == nullptr) return std::nullopt;
  const std::string fc_int8_name = ToString(OperationType::kFullyConnectedInt8);
  if (op->name == fc_int8_name) {
    if (op->attr.type() != typeid(FullyConnectedInt8Attributes)) {
      return std::nullopt;
    }
    const auto& attr =
        std::any_cast<const FullyConnectedInt8Attributes&>(op->attr);
    if (op->inputs.size() == 1) {
      auto w = ExtractInlineInt8SquareMatrix(attr, dim);
      if (!w.has_value()) return std::nullopt;
      return ExtractedLinearIr{.weights = std::move(*w)};
    }
    if (op->inputs.size() == 2 && GetTensorSpan(attr.bias).empty() &&
        attr.weights.shape == OHWI(dim, 1, 1, dim)) {
      const IrTensorId w_id = op->inputs[1];
      if (auto w = ExtractInlineInt8SquareMatrix(attr, dim); w.has_value()) {
        return ExtractedLinearIr{.weights = std::move(*w),
                                 .shared_weight_id = w_id};
      }
      const IrTensor* w_tensor = model->tensor(w_id);
      int tflite_tensor_id = -1;
      if (w_tensor != nullptr && w_tensor->buffer_source.is_shared &&
          w_tensor->buffer_source.tensor_id >= 0) {
        tflite_tensor_id = w_tensor->buffer_source.tensor_id;
      } else if (shared_tensors != nullptr) {
        if (auto it = shared_tensors->find(w_id); it != shared_tensors->end()) {
          tflite_tensor_id = it->second.tflite_tensor_id;
        }
      }
      if (tflite_tensor_id < 0) return std::nullopt;
      auto w = ExtractSquareMatrixFromTfLiteTensor(
          tflite_context, tflite_tensor_id, dim, read_external_weight_bytes);
      if (!w.has_value()) return std::nullopt;
      return ExtractedLinearIr{.weights = std::move(*w),
                               .shared_weight_id = w_id};
    }
    return std::nullopt;
  }

  if (op->inputs.size() == 1) {
    auto w = ExtractInlineFloatLinearSquareMatrix(op->name, op->attr, dim);
    if (!w.has_value()) return std::nullopt;
    return ExtractedLinearIr{.weights = std::move(*w)};
  }
  return std::nullopt;
}

// Validates that `reshaped` splits `src_shape`'s channels `C = m * d` into
// inner dimension `d` and outer dimension `m`, either in 4D (`[b, h, m, d]`
// with `b * h == tokens`) or 2D-flattened (`[tokens * m, 1, 1, d]` or any
// spatial layout with `b * h * w == tokens * m`).
bool IsValidSplitReshape(const BHWC& src_shape, const BHWC& reshaped,
                         int64_t& tokens, int& d, int& m) {
  tokens = static_cast<int64_t>(src_shape.b) * src_shape.h * src_shape.w;
  if (tokens <= 0 || reshaped.c < 4 || src_shape.c % reshaped.c != 0) {
    return false;
  }
  d = reshaped.c;
  m = src_shape.c / d;
  if (m < 4) return false;
  const int64_t reshaped_rows =
      static_cast<int64_t>(reshaped.b) * reshaped.h * reshaped.w;
  return reshaped_rows == tokens * m;
}

bool Is4DSplitShape(const BHWC& shape, int64_t tokens, int m, int d) {
  return static_cast<int64_t>(shape.b) * shape.h == tokens && shape.w == m &&
         shape.c == d;
}

bool IsOuterLinearInputShape(const BHWC& shape, int64_t tokens, int d, int m) {
  return shape.c == m &&
         static_cast<int64_t>(shape.b) * shape.h * shape.w == tokens * d;
}

// Marks an externalized weight tensor (`data.raw == nullptr && bytes > 0`) as
// `kTfLiteNonCpu` once all GPU consumers have been fused and its shared-tensor
// entry removed, so TFLite's `Subgraph::Invoke()` does not reject it as an
// unpopulated delegate input when `SharedMemoryManager` no longer binds it.
void MarkConsumedExternalWeightNonCpu(TfLiteContext* tflite_context,
                                      int tflite_tensor_id) {
  if (tflite_context == nullptr || tflite_context->tensors == nullptr ||
      tflite_tensor_id < 0 ||
      static_cast<size_t>(tflite_tensor_id) >= tflite_context->tensors_size) {
    return;
  }
  TfLiteTensor& tensor = tflite_context->tensors[tflite_tensor_id];
  if (tensor.data.raw == nullptr && tensor.bytes > 0) {
    tensor.allocation_type = kTfLiteNonCpu;
  }
}

}  // namespace

absl::Status FuseGenericKroneckerRotations(
    GraphFloat32* graph, TfLiteContext* tflite_context,
    SharedConstTensorsMap* shared_tensors,
    const ExternalWeightBytesReader& read_external_weight_bytes) {
  if (graph == nullptr) {
    return absl::OkStatus();
  }

  const std::string reshape_name = ToString(OperationType::kReshape);
  const std::string transpose_name = ToString(OperationType::kTranspose);

  absl::flat_hash_set<ValueId> orig_graph_outputs;
  for (const Value* out : graph->outputs()) {
    if (out != nullptr) {
      orig_graph_outputs.insert(out->id);
    }
  }

  std::vector<NodeId> candidate_r0_ids;
  for (const Node* node : graph->nodes()) {
    if (node != nullptr && node->operation.type == reshape_name) {
      candidate_r0_ids.push_back(node->id);
    }
  }

  for (NodeId r0_id : candidate_r0_ids) {
    Node* r0 = graph->GetNode(r0_id);
    if (r0 == nullptr || r0->operation.type != reshape_name) continue;
    const auto r0_in = graph->FindInputs(r0->id);
    const auto r0_out = graph->FindOutputs(r0->id);
    if (r0_in.size() != 1 || r0_out.size() != 1 || r0_in[0] == nullptr ||
        r0_out[0] == nullptr) {
      continue;
    }
    Value* src = r0_in[0];
    Value* x0 = r0_out[0];
    if (!IsSupportedRotationDataType(src->tensor.type) ||
        x0->tensor.type != src->tensor.type ||
        !IsSingleUseInternal(graph, x0, orig_graph_outputs)) {
      continue;
    }

    std::vector<NodeId> dead_nodes = {r0->id};
    std::vector<ValueId> dead_vals = {x0->id};

    // Allow an optional second consecutive Reshape (e.g., `(*lead, m, d)` ->
    // `(-1, d)` when not folded by MLIR).
    Node* cur_after_r0 = graph->FindConsumers(x0->id)[0];
    if (cur_after_r0 != nullptr &&
        cur_after_r0->operation.type == reshape_name) {
      const auto r0b_out = graph->FindOutputs(cur_after_r0->id);
      if (r0b_out.size() != 1 || r0b_out[0] == nullptr ||
          r0b_out[0]->tensor.type != src->tensor.type ||
          !IsSingleUseInternal(graph, r0b_out[0], orig_graph_outputs)) {
        continue;
      }
      dead_nodes.push_back(cur_after_r0->id);
      x0 = r0b_out[0];
      dead_vals.push_back(x0->id);
    }

    int64_t tokens = 0;
    int d = 0;
    int m = 0;
    if (!IsValidSplitReshape(src->tensor.shape, x0->tensor.shape, tokens, d,
                             m)) {
      continue;
    }
    if (!ShouldUseKroneckerRotationKernels(src->tensor.shape, d, m,
                                           /*has_outer_stage=*/true)) {
      continue;
    }

    Node* fc_d = graph->FindConsumers(x0->id)[0];
    if (fc_d == nullptr) continue;
    const auto fc_d_out = graph->FindOutputs(fc_d->id);
    if (fc_d_out.size() != 1 || fc_d_out[0] == nullptr) continue;
    Value* x1 = fc_d_out[0];
    if (x1->tensor.shape != x0->tensor.shape ||
        x1->tensor.type != src->tensor.type ||
        !IsSingleUseInternal(graph, x1, orig_graph_outputs)) {
      continue;
    }
    auto lin_d =
        TryExtractSquareLinearGraph(graph, fc_d, d, tflite_context,
                                    shared_tensors, read_external_weight_bytes);
    if (!lin_d.has_value()) continue;
    dead_nodes.push_back(fc_d->id);
    dead_vals.push_back(x1->id);

    // Optional Reshape from 2D-flattened `[tokens * m, d]` back to 4D
    // `[b, h, m, d]` before the first transpose.
    Value* x1_4d = x1;
    Node* next_after_fc_d = graph->FindConsumers(x1->id)[0];
    if (next_after_fc_d != nullptr &&
        next_after_fc_d->operation.type == reshape_name) {
      const auto r_mid0_out = graph->FindOutputs(next_after_fc_d->id);
      if (r_mid0_out.size() != 1 || r_mid0_out[0] == nullptr ||
          r_mid0_out[0]->tensor.type != src->tensor.type ||
          !IsSingleUseInternal(graph, r_mid0_out[0], orig_graph_outputs)) {
        continue;
      }
      dead_nodes.push_back(next_after_fc_d->id);
      x1_4d = r_mid0_out[0];
      dead_vals.push_back(x1_4d->id);
    }
    const BHWC x1_4d_shape = x1_4d->tensor.shape;
    if (!Is4DSplitShape(x1_4d_shape, tokens, m, d)) continue;

    Node* t0 = graph->FindConsumers(x1_4d->id)[0];
    if (t0 == nullptr || t0->operation.type != transpose_name ||
        !IsSwapLastTwoDimsTranspose(t0->operation.attributes)) {
      continue;
    }
    const auto t0_out = graph->FindOutputs(t0->id);
    if (t0_out.size() != 1 || t0_out[0] == nullptr) continue;
    Value* x2 = t0_out[0];
    const BHWC transposed_shape(x1_4d_shape.b, x1_4d_shape.h, d, m);
    if (x2->tensor.shape != transposed_shape ||
        x2->tensor.type != src->tensor.type ||
        !IsSingleUseInternal(graph, x2, orig_graph_outputs)) {
      continue;
    }
    dead_nodes.push_back(t0->id);
    dead_vals.push_back(x2->id);

    // Optional Reshape from 4D `[b, h, d, m]` to 2D-flattened `[tokens * d, m]`
    // before the outer linear stage.
    Value* x2_fc = x2;
    Node* next_after_t0 = graph->FindConsumers(x2->id)[0];
    if (next_after_t0 != nullptr &&
        next_after_t0->operation.type == reshape_name) {
      const auto r_mid1_out = graph->FindOutputs(next_after_t0->id);
      if (r_mid1_out.size() != 1 || r_mid1_out[0] == nullptr ||
          r_mid1_out[0]->tensor.type != src->tensor.type ||
          !IsOuterLinearInputShape(r_mid1_out[0]->tensor.shape, tokens, d, m) ||
          !IsSingleUseInternal(graph, r_mid1_out[0], orig_graph_outputs)) {
        continue;
      }
      dead_nodes.push_back(next_after_t0->id);
      x2_fc = r_mid1_out[0];
      dead_vals.push_back(x2_fc->id);
    }

    Node* fc_m = graph->FindConsumers(x2_fc->id)[0];
    if (fc_m == nullptr) continue;
    const auto fc_m_out = graph->FindOutputs(fc_m->id);
    if (fc_m_out.size() != 1 || fc_m_out[0] == nullptr) continue;
    Value* x3 = fc_m_out[0];
    if (x3->tensor.shape != x2_fc->tensor.shape ||
        x3->tensor.type != src->tensor.type ||
        !IsSingleUseInternal(graph, x3, orig_graph_outputs)) {
      continue;
    }
    auto lin_m =
        TryExtractSquareLinearGraph(graph, fc_m, m, tflite_context,
                                    shared_tensors, read_external_weight_bytes);
    if (!lin_m.has_value()) continue;
    dead_nodes.push_back(fc_m->id);
    dead_vals.push_back(x3->id);

    // Optional Reshape from 2D-flattened `[tokens * d, m]` back to 4D
    // `[b, h, d, m]` before the second transpose.
    Value* x3_4d = x3;
    Node* next_after_fc_m = graph->FindConsumers(x3->id)[0];
    if (next_after_fc_m != nullptr &&
        next_after_fc_m->operation.type == reshape_name) {
      const auto r_mid2_out = graph->FindOutputs(next_after_fc_m->id);
      if (r_mid2_out.size() != 1 || r_mid2_out[0] == nullptr ||
          r_mid2_out[0]->tensor.type != src->tensor.type ||
          !IsSingleUseInternal(graph, r_mid2_out[0], orig_graph_outputs)) {
        continue;
      }
      dead_nodes.push_back(next_after_fc_m->id);
      x3_4d = r_mid2_out[0];
      dead_vals.push_back(x3_4d->id);
    }
    if (x3_4d->tensor.shape != transposed_shape) continue;

    Node* t1 = graph->FindConsumers(x3_4d->id)[0];
    if (t1 == nullptr || t1->operation.type != transpose_name ||
        !IsSwapLastTwoDimsTranspose(t1->operation.attributes)) {
      continue;
    }
    const auto t1_out = graph->FindOutputs(t1->id);
    if (t1_out.size() != 1 || t1_out[0] == nullptr) continue;
    Value* x4 = t1_out[0];
    if (x4->tensor.shape != x1_4d_shape ||
        x4->tensor.type != src->tensor.type ||
        !IsSingleUseInternal(graph, x4, orig_graph_outputs)) {
      continue;
    }
    dead_nodes.push_back(t1->id);
    dead_vals.push_back(x4->id);

    Node* r1 = graph->FindConsumers(x4->id)[0];
    if (r1 == nullptr || r1->operation.type != reshape_name) continue;
    const auto r1_out = graph->FindOutputs(r1->id);
    if (r1_out.size() != 1 || r1_out[0] == nullptr) continue;
    Value* dst = r1_out[0];
    if (dst->tensor.shape != src->tensor.shape ||
        dst->tensor.type != src->tensor.type) {
      continue;
    }
    dead_nodes.push_back(r1->id);

    // Rewrite the matched Kronecker chain into one fused
    // `odml.kronecker_rotation` node placed at `r1`'s topological position.
    Node* rot_node = nullptr;
    ABSL_RETURN_IF_ERROR(graph->InsertNodeAfter(r1->id, &rot_node));
    rot_node->operation.type = std::string(kKroneckerRotationType);
    KroneckerRotationAttributes attr;
    attr.inner_size = d;
    attr.outer_size = m;
    attr.inner_weights = std::move(lin_d->weights);
    attr.outer_weights = std::move(lin_m->weights);
    rot_node->operation.attributes = std::move(attr);

    const ValueId src_id = src->id;
    const ValueId dst_id = dst->id;

    for (auto it = dead_nodes.rbegin(); it != dead_nodes.rend(); ++it) {
      ABSL_RETURN_IF_ERROR(graph->DeleteNode(*it));
    }

    graph->AddConsumer(rot_node->id, src_id);
    graph->SetProducer(rot_node->id, dst_id);

    for (auto it = dead_vals.rbegin(); it != dead_vals.rend(); ++it) {
      ABSL_RETURN_IF_ERROR(graph->DeleteValue(*it));
    }
    for (const std::optional<ValueId>& w_id :
         {lin_d->shared_weight_id, lin_m->shared_weight_id}) {
      if (!w_id.has_value() || orig_graph_outputs.contains(*w_id)) continue;
      Value* w_val = graph->GetValue(*w_id);
      if (w_val != nullptr && graph->FindConsumers(*w_id).empty()) {
        int tflite_tensor_id = static_cast<int>(w_val->tensor.ref);
        ABSL_RETURN_IF_ERROR(graph->DeleteValue(*w_id));
        if (shared_tensors != nullptr) {
          if (auto it = shared_tensors->find(*w_id);
              it != shared_tensors->end()) {
            tflite_tensor_id = it->second.tflite_tensor_id;
            shared_tensors->erase(it);
          }
        }
        MarkConsumedExternalWeightNonCpu(tflite_context, tflite_tensor_id);
      }
    }
  }
  return absl::OkStatus();
}

namespace ir {

absl::Status FuseGenericKroneckerRotations(
    IrModel* model, TfLiteContext* tflite_context,
    SharedConstTensorsMap* shared_tensors,
    const ExternalWeightBytesReader& read_external_weight_bytes) {
  if (model == nullptr) {
    return absl::OkStatus();
  }

  const std::string reshape_name = ToString(OperationType::kReshape);
  const std::string transpose_name = ToString(OperationType::kTranspose);

  absl::flat_hash_set<IrTensorId> orig_graph_outputs(model->outputs().begin(),
                                                     model->outputs().end());

  std::vector<IrOpId> candidate_r0_ids;
  for (const auto& op_ptr : model->ops()) {
    if (op_ptr != nullptr && op_ptr->name == reshape_name) {
      candidate_r0_ids.push_back(op_ptr->id);
    }
  }

  auto get_op = [&](IrOpId id) -> IrOp* {
    return id < model->ops().size() ? model->ops()[id].get() : nullptr;
  };

  for (IrOpId r0_id : candidate_r0_ids) {
    IrOp* r0 = get_op(r0_id);
    if (r0 == nullptr || r0->name != reshape_name || r0->inputs.size() != 1 ||
        r0->outputs.size() != 1) {
      continue;
    }
    const IrTensorId src_id = r0->inputs[0];
    IrTensorId x0_id = r0->outputs[0];
    const IrTensor* src = model->tensor(src_id);
    const IrTensor* x0 = model->tensor(x0_id);
    if (src == nullptr || x0 == nullptr ||
        !IsSupportedRotationDataType(src->desc.GetDataType()) ||
        x0->desc.GetDataType() != src->desc.GetDataType() ||
        !IsSingleUseInternal(model, x0_id, orig_graph_outputs)) {
      continue;
    }

    const DataType src_dtype = src->desc.GetDataType();
    std::vector<IrOpId> dead_ops = {r0_id};
    std::vector<IrTensorId> dead_tensors = {x0_id};

    // Allow an optional second consecutive Reshape before `fc_d`.
    IrOp* cur_after_r0 = get_op(*x0->consumers.begin());
    if (cur_after_r0 != nullptr && cur_after_r0->name == reshape_name) {
      if (cur_after_r0->outputs.size() != 1) continue;
      const IrTensorId r0b_out_id = cur_after_r0->outputs[0];
      const IrTensor* r0b_out = model->tensor(r0b_out_id);
      if (r0b_out == nullptr ||
          r0b_out->desc.GetDataType() != src_dtype ||
          !IsSingleUseInternal(model, r0b_out_id, orig_graph_outputs)) {
        continue;
      }
      dead_ops.push_back(cur_after_r0->id);
      x0_id = r0b_out_id;
      x0 = r0b_out;
      dead_tensors.push_back(x0_id);
    }

    const BHWC src_shape = src->desc.GetBHWCShape();
    const BHWC x0_shape = x0->desc.GetBHWCShape();
    int64_t tokens = 0;
    int d = 0;
    int m = 0;
    if (!IsValidSplitReshape(src_shape, x0_shape, tokens, d, m)) continue;
    if (!ShouldUseKroneckerRotationKernels(src_shape, d, m,
                                           /*has_outer_stage=*/true)) {
      continue;
    }

    const IrOpId fc_d_id = *x0->consumers.begin();
    IrOp* fc_d = get_op(fc_d_id);
    if (fc_d == nullptr || fc_d->outputs.size() != 1) continue;
    const IrTensorId x1_id = fc_d->outputs[0];
    const IrTensor* x1 = model->tensor(x1_id);
    if (x1 == nullptr || x1->desc.GetBHWCShape() != x0_shape ||
        x1->desc.GetDataType() != src_dtype ||
        !IsSingleUseInternal(model, x1_id, orig_graph_outputs)) {
      continue;
    }
    auto lin_d =
        TryExtractSquareLinearIr(model, fc_d, d, tflite_context, shared_tensors,
                                 read_external_weight_bytes);
    if (!lin_d.has_value()) continue;
    dead_ops.push_back(fc_d_id);
    dead_tensors.push_back(x1_id);

    IrTensorId x1_4d_id = x1_id;
    const IrTensor* x1_4d = x1;
    IrOp* next_after_fc_d = get_op(*x1->consumers.begin());
    if (next_after_fc_d != nullptr && next_after_fc_d->name == reshape_name) {
      if (next_after_fc_d->outputs.size() != 1) continue;
      const IrTensorId r_mid0_out_id = next_after_fc_d->outputs[0];
      const IrTensor* r_mid0_out = model->tensor(r_mid0_out_id);
      if (r_mid0_out == nullptr ||
          r_mid0_out->desc.GetDataType() != src_dtype ||
          !IsSingleUseInternal(model, r_mid0_out_id, orig_graph_outputs)) {
        continue;
      }
      dead_ops.push_back(next_after_fc_d->id);
      x1_4d_id = r_mid0_out_id;
      x1_4d = r_mid0_out;
      dead_tensors.push_back(x1_4d_id);
    }
    const BHWC x1_4d_shape = x1_4d->desc.GetBHWCShape();
    if (!Is4DSplitShape(x1_4d_shape, tokens, m, d)) continue;

    const IrOpId t0_id = *x1_4d->consumers.begin();
    IrOp* t0 = get_op(t0_id);
    if (t0 == nullptr || t0->name != transpose_name ||
        !IsSwapLastTwoDimsTranspose(t0->attr) || t0->outputs.size() != 1) {
      continue;
    }
    const IrTensorId x2_id = t0->outputs[0];
    const IrTensor* x2 = model->tensor(x2_id);
    const BHWC transposed_shape(x1_4d_shape.b, x1_4d_shape.h, d, m);
    if (x2 == nullptr || x2->desc.GetBHWCShape() != transposed_shape ||
        x2->desc.GetDataType() != src_dtype ||
        !IsSingleUseInternal(model, x2_id, orig_graph_outputs)) {
      continue;
    }
    dead_ops.push_back(t0_id);
    dead_tensors.push_back(x2_id);

    IrTensorId x2_fc_id = x2_id;
    const IrTensor* x2_fc = x2;
    IrOp* next_after_t0 = get_op(*x2->consumers.begin());
    if (next_after_t0 != nullptr && next_after_t0->name == reshape_name) {
      if (next_after_t0->outputs.size() != 1) continue;
      const IrTensorId r_mid1_out_id = next_after_t0->outputs[0];
      const IrTensor* r_mid1_out = model->tensor(r_mid1_out_id);
      if (r_mid1_out == nullptr ||
          r_mid1_out->desc.GetDataType() != src_dtype ||
          !IsOuterLinearInputShape(r_mid1_out->desc.GetBHWCShape(), tokens, d,
                                   m) ||
          !IsSingleUseInternal(model, r_mid1_out_id, orig_graph_outputs)) {
        continue;
      }
      dead_ops.push_back(next_after_t0->id);
      x2_fc_id = r_mid1_out_id;
      x2_fc = r_mid1_out;
      dead_tensors.push_back(x2_fc_id);
    }

    const IrOpId fc_m_id = *x2_fc->consumers.begin();
    IrOp* fc_m = get_op(fc_m_id);
    if (fc_m == nullptr || fc_m->outputs.size() != 1) continue;
    const IrTensorId x3_id = fc_m->outputs[0];
    const IrTensor* x3 = model->tensor(x3_id);
    if (x3 == nullptr ||
        x3->desc.GetBHWCShape() != x2_fc->desc.GetBHWCShape() ||
        x3->desc.GetDataType() != src_dtype ||
        !IsSingleUseInternal(model, x3_id, orig_graph_outputs)) {
      continue;
    }
    auto lin_m =
        TryExtractSquareLinearIr(model, fc_m, m, tflite_context, shared_tensors,
                                 read_external_weight_bytes);
    if (!lin_m.has_value()) continue;
    dead_ops.push_back(fc_m_id);
    dead_tensors.push_back(x3_id);

    IrTensorId x3_4d_id = x3_id;
    const IrTensor* x3_4d = x3;
    IrOp* next_after_fc_m = get_op(*x3->consumers.begin());
    if (next_after_fc_m != nullptr && next_after_fc_m->name == reshape_name) {
      if (next_after_fc_m->outputs.size() != 1) continue;
      const IrTensorId r_mid2_out_id = next_after_fc_m->outputs[0];
      const IrTensor* r_mid2_out = model->tensor(r_mid2_out_id);
      if (r_mid2_out == nullptr ||
          r_mid2_out->desc.GetDataType() != src_dtype ||
          !IsSingleUseInternal(model, r_mid2_out_id, orig_graph_outputs)) {
        continue;
      }
      dead_ops.push_back(next_after_fc_m->id);
      x3_4d_id = r_mid2_out_id;
      x3_4d = r_mid2_out;
      dead_tensors.push_back(x3_4d_id);
    }
    if (x3_4d->desc.GetBHWCShape() != transposed_shape) continue;

    const IrOpId t1_id = *x3_4d->consumers.begin();
    IrOp* t1 = get_op(t1_id);
    if (t1 == nullptr || t1->name != transpose_name ||
        !IsSwapLastTwoDimsTranspose(t1->attr) || t1->outputs.size() != 1) {
      continue;
    }
    const IrTensorId x4_id = t1->outputs[0];
    const IrTensor* x4 = model->tensor(x4_id);
    if (x4 == nullptr || x4->desc.GetBHWCShape() != x1_4d_shape ||
        x4->desc.GetDataType() != src_dtype ||
        !IsSingleUseInternal(model, x4_id, orig_graph_outputs)) {
      continue;
    }
    dead_ops.push_back(t1_id);
    dead_tensors.push_back(x4_id);

    const IrOpId r1_id = *x4->consumers.begin();
    IrOp* r1 = get_op(r1_id);
    if (r1 == nullptr || r1->name != reshape_name || r1->outputs.size() != 1) {
      continue;
    }
    const IrTensorId dst_id = r1->outputs[0];
    const IrTensor* dst = model->tensor(dst_id);
    if (dst == nullptr || dst->desc.GetBHWCShape() != src_shape ||
        dst->desc.GetDataType() != src_dtype) {
      continue;
    }

    // Reuse `r1` in-place to preserve topological order cleanly.
    ClearOpInPlace(model, r1);
    r1->name = std::string(kKroneckerRotationType);
    KroneckerRotationAttributes attr;
    attr.inner_size = d;
    attr.outer_size = m;
    attr.inner_weights = std::move(lin_d->weights);
    attr.outer_weights = std::move(lin_m->weights);
    r1->attr = std::move(attr);
    model->AddConsumer(src_id, r1->id);
    model->SetProducer(dst_id, r1->id);

    for (auto it = dead_ops.rbegin(); it != dead_ops.rend(); ++it) {
      ClearOpInPlace(model, get_op(*it));
      ABSL_RETURN_IF_ERROR(model->RemoveOp(*it));
    }
    for (auto it = dead_tensors.rbegin(); it != dead_tensors.rend(); ++it) {
      ABSL_RETURN_IF_ERROR(
          DeleteOrphanedTensor(model, *it, orig_graph_outputs));
    }
    for (const std::optional<IrTensorId>& w_id :
         {lin_d->shared_weight_id, lin_m->shared_weight_id}) {
      if (!w_id.has_value()) continue;
      const IrTensor* wt = model->tensor(*w_id);
      if (wt != nullptr && wt->consumers.empty()) {
        int tflite_tensor_id = wt->buffer_source.tensor_id;
        if (shared_tensors != nullptr) {
          if (auto it = shared_tensors->find(*w_id);
              it != shared_tensors->end()) {
            if (tflite_tensor_id < 0) {
              tflite_tensor_id = it->second.tflite_tensor_id;
            }
            shared_tensors->erase(it);
          }
        }
        MarkConsumedExternalWeightNonCpu(tflite_context, tflite_tensor_id);
      }
    }
  }
  return absl::OkStatus();
}

}  // namespace ir
}  // namespace litert::ml_drift
