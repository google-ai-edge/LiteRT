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

#include "ml_drift_delegate/delegate/composite/rotated_linear_parser.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "fp16.h"  // from @FP16
#include "xnnpack.h"  // from @XNNPACK
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"
#include "ml_drift_delegate/tflite/model_builder_helper.h"
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"
#include "tflite/core/subgraph.h"
#include "tflite/kernels/internal/portable_tensor_utils.h"
#include "tflite/kernels/kernel_util.h"
#include "tflite/util.h"

namespace litert::ml_drift {
namespace {

using ::ml_drift::Axis;
using ::ml_drift::BHWC;
using ::ml_drift::DataType;
using ::ml_drift::GraphFloat32;
using ::ml_drift::Linear;
using ::ml_drift::Node;
using ::ml_drift::OHWI;
using ::ml_drift::OperationType;
using ::ml_drift::QuantizeAndDequantizeAttributes;
using ::ml_drift::ReduceAttributes;
using ::ml_drift::ReshapeAttributes;
using ::ml_drift::TransposeAttributes;
using ::ml_drift::Value;

bool IsFloatTensorType(TfLiteType type) {
  return type == kTfLiteFloat16 || type == kTfLiteFloat32;
}

bool IsValidTensorId(int tensor_id, size_t tensors_size) {
  return tensor_id >= 0 && static_cast<size_t>(tensor_id) < tensors_size;
}

void IgnoreTfLiteError(TfLiteContext*, const char*, ...) {}

absl::StatusOr<std::optional<float>> ParseOptionalPositiveFloat(
    const flexbuffers::Map& map, const char* key) {
  const flexbuffers::Reference ref = map[key];
  if (ref.IsNull()) return std::nullopt;
  if (!ref.IsNumeric()) {
    return absl::InvalidArgumentError(
        absl::StrCat("odml.rotated_linear ", key, " must be numeric."));
  }
  const float val = ref.AsFloat();
  if (!std::isfinite(val) || val <= 0.0f) {
    return absl::InvalidArgumentError(
        absl::StrCat("odml.rotated_linear ", key, " must be finite and > 0."));
  }
  return val;
}

absl::StatusOr<std::optional<int>> ParseOptionalSlotIdx(
    const flexbuffers::Map& map, const char* key, int num_inputs) {
  const flexbuffers::Reference ref = map[key];
  if (ref.IsNull()) return std::nullopt;
  if (!ref.IsInt()) {
    return absl::InvalidArgumentError(
        absl::StrCat("odml.rotated_linear ", key, " must be an integer."));
  }
  const int64_t idx = ref.AsInt64();
  if (idx < 2 || idx >= num_inputs) {
    return absl::InvalidArgumentError(
        absl::StrCat("odml.rotated_linear ", key, "=", idx,
                     " is out of range [2, ", num_inputs, ")."));
  }
  return static_cast<int>(idx);
}

absl::StatusOr<RotatedLinearAttributes> ParseFlexBufferAttributes(
    const TfLiteNode& tflite_node, int num_inputs) {
  RotatedLinearAttributes attrs;
  const uint8_t* buffer = nullptr;
  size_t length = 0;
  if (tflite_node.custom_initial_data != nullptr &&
      tflite_node.custom_initial_data_size != 0) {
    if (tflite_node.custom_initial_data_size < 0) {
      return absl::InvalidArgumentError(
          "Negative custom_initial_data_size in odml.rotated_linear.");
    }
    buffer = static_cast<const uint8_t*>(tflite_node.custom_initial_data);
    length = static_cast<size_t>(tflite_node.custom_initial_data_size);
  } else if (tflite_node.builtin_data != nullptr) {
    const auto* params = static_cast<const TfLiteStablehloCompositeParams*>(
        tflite_node.builtin_data);
    if (params->attributes != nullptr && params->attributes_size > 0) {
      buffer = static_cast<const uint8_t*>(params->attributes);
      length = params->attributes_size;
    }
  }
  if (buffer == nullptr || length == 0) {
    if (num_inputs != 2) {
      return absl::UnimplementedError(
          "odml.rotated_linear has input operands that no index attribute "
          "names.");
    }
    return attrs;
  }

  constexpr size_t kMaxAttrBufferBytes = 1 << 20;
  if (length > kMaxAttrBufferBytes ||
      !flexbuffers::VerifyBuffer(buffer, length)) {
    return absl::InvalidArgumentError(
        "Malformed FlexBuffers attribute buffer in odml.rotated_linear.");
  }
  const flexbuffers::Reference root = flexbuffers::GetRoot(buffer, length);
  if (!root.IsMap()) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear attributes must be a FlexBuffers map.");
  }
  const flexbuffers::Map map = root.AsMap();

  // The composite is lowered from its attributes and operands alone, so an
  // attribute that this parser does not know declines it.
  const flexbuffers::TypedVector keys = map.Keys();
  for (size_t i = 0; i < keys.size(); ++i) {
    const absl::string_view key = keys[i].AsKey();
    if (key != "act_quant" && key != "in_scale" && key != "out_scale" &&
        key != "bias_idx" && key != "rot_d_idx" && key != "rot_m_idx") {
      return absl::UnimplementedError(
          absl::StrCat("Unsupported odml.rotated_linear attribute: ", key));
    }
  }

  const flexbuffers::Reference act_quant_ref = map["act_quant"];
  if (!act_quant_ref.IsNull()) {
    if (!act_quant_ref.IsString()) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear act_quant must be a string.");
    }
    const absl::string_view mode = act_quant_ref.AsString().c_str();
    if (mode == "none") {
      attrs.act_quant = RotatedLinearActQuant::kNone;
    } else if (mode == "dynamic_int8") {
      attrs.act_quant = RotatedLinearActQuant::kDynamicInt8;
    } else if (mode == "static_int8") {
      attrs.act_quant = RotatedLinearActQuant::kStaticInt8;
    } else {
      return absl::UnimplementedError(
          absl::StrCat("Unsupported odml.rotated_linear act_quant: ", mode));
    }
  }

  ABSL_ASSIGN_OR_RETURN(attrs.in_scale,
                        ParseOptionalPositiveFloat(map, "in_scale"));
  ABSL_ASSIGN_OR_RETURN(attrs.out_scale,
                        ParseOptionalPositiveFloat(map, "out_scale"));
  ABSL_ASSIGN_OR_RETURN(attrs.bias_idx,
                        ParseOptionalSlotIdx(map, "bias_idx", num_inputs));
  ABSL_ASSIGN_OR_RETURN(attrs.rot_d_idx,
                        ParseOptionalSlotIdx(map, "rot_d_idx", num_inputs));
  ABSL_ASSIGN_OR_RETURN(attrs.rot_m_idx,
                        ParseOptionalSlotIdx(map, "rot_m_idx", num_inputs));

  if (attrs.act_quant == RotatedLinearActQuant::kStaticInt8 &&
      !attrs.in_scale.has_value()) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear static_int8 requires positive in_scale.");
  }
  if (attrs.rot_m_idx.has_value() && !attrs.rot_d_idx.has_value()) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear rot_m_idx requires rot_d_idx.");
  }
  absl::flat_hash_set<int> used_slots;
  for (const std::optional<int> slot :
       {attrs.bias_idx, attrs.rot_d_idx, attrs.rot_m_idx}) {
    if (slot.has_value() && !used_slots.insert(*slot).second) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear optional operand indices must be distinct.");
    }
  }
  // Likewise, an operand past the weight that no index attribute names
  // declines the composite.
  if (num_inputs != 2 + static_cast<int>(used_slots.size())) {
    return absl::UnimplementedError(
        "odml.rotated_linear has input operands that no index attribute "
        "names.");
  }
  return attrs;
}

absl::StatusOr<size_t> ComputeRequiredWeightBytes(TfLiteType type,
                                                  const OHWI& shape) {
  if (!IsFloatTensorType(type) && !IsRotatedLinearQuantizedWeightType(type)) {
    return absl::UnimplementedError(
        absl::StrCat("Unsupported odml.rotated_linear weight type: ",
                     TfLiteTypeGetName(type)));
  }
  const int dims[4] = {shape.o, shape.h, shape.w, shape.i};
  int num_elements = 0;
  if (tflite::CheckedNumElements(dims, num_elements) != kTfLiteOk) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear weight element count overflows int32.");
  }
  TfLiteContext stub_context{};
  stub_context.ReportError = IgnoreTfLiteError;
  size_t required_bytes = 0;
  if (tflite::BytesRequired(type, dims, /*dims_size=*/4, &required_bytes,
                            &stub_context) != kTfLiteOk) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear weight byte size overflows.");
  }
  return required_bytes;
}

absl::Status ValidateWeightBuffer(const TfLiteTensor& tensor,
                                  const OHWI& expected_ohwi,
                                  bool allow_null_host_data) {
  ABSL_ASSIGN_OR_RETURN(const size_t required_bytes,
                        ComputeRequiredWeightBytes(tensor.type, expected_ohwi));
  if (tensor.data.raw_const == nullptr) {
    if (!allow_null_host_data) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear weight tensor has null host data.");
    }
    if (tensor.bytes != 0 && tensor.bytes < required_bytes) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear weight tensor buffer is too small.");
    }
    return absl::OkStatus();
  }
  if (tensor.bytes < required_bytes) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear weight tensor buffer is too small.");
  }
  return absl::OkStatus();
}

// Checks whether `constant` holds `0.5 * scale[o]` for each output row of
// affine-quantized INT2 `weight` (FLOAT32 exact, or FLOAT16 exact after fp16
// round-trip).
bool IsHalfScalesConstant(const TfLiteTensor& constant,
                          const TfLiteAffineQuantization& weight_quant,
                          int out_features) {
  if (!tflite::IsConstantTensor(&constant) ||
      !IsFloatTensorType(constant.type) ||
      constant.quantization.type != kTfLiteNoQuantization ||
      constant.data.raw_const == nullptr || constant.dims == nullptr ||
      constant.dims->size < 1) {
    return false;
  }
  const int last_dim = constant.dims->data[constant.dims->size - 1];
  if (last_dim != out_features &&
      !(weight_quant.scale->size == 1 && last_dim == 1)) {
    return false;
  }
  for (int i = 0; i + 1 < constant.dims->size; ++i) {
    if (constant.dims->data[i] != 1) {
      return false;
    }
  }
  const size_t elem_size = constant.type == kTfLiteFloat16 ? 2 : 4;
  if (constant.bytes != static_cast<size_t>(last_dim) * elem_size) {
    return false;
  }
  for (int o = 0; o < last_dim; ++o) {
    const float expected =
        0.5f * (weight_quant.scale->size == 1 ? weight_quant.scale->data[0]
                                              : weight_quant.scale->data[o]);
    if (constant.type == kTfLiteFloat32) {
      if (constant.data.f[o] != expected) {
        return false;
      }
    } else {
      const uint16_t raw_val =
          reinterpret_cast<const uint16_t*>(constant.data.raw_const)[o];
      if (raw_val != fp16_ieee_from_fp32_value(expected)) {
        return false;
      }
    }
  }
  return true;
}

// Inspects the composite's decomposition subgraph for an affine-quantized INT2
// weight to distinguish centered INT2 (`(q + 0.5) * scale`, encoded as a
// trailing `ADD(FC(x_rot, W), MUL(SUM(x_rot, -1, keep_dims=true), 0.5 * s))`)
// from plain uncentered affine INT2 (`FC(x_rot, W)`). Returns `true` when the
// centered tail is present, `false` when the decomposition ends directly in the
// product `FC`, and `UnimplementedError` if the decomposition subgraph is
// unavailable or ends in an unrecognized pattern.
absl::StatusOr<bool> InspectAffineInt2Decomposition(
    const TfLiteContext* context, const TfLiteNode& tflite_node,
    const TfLiteAffineQuantization& weight_quant, int out_features,
    bool has_out_scale) {
  if (context == nullptr || context->impl_ == nullptr ||
      tflite_node.builtin_data == nullptr) {
    return absl::UnimplementedError(
        "Affine quantized INT2 weights require an inspectable decomposition "
        "subgraph in odml.rotated_linear.");
  }
  const auto* params = static_cast<const TfLiteStablehloCompositeParams*>(
      tflite_node.builtin_data);
  const auto* subgraph = static_cast<const ::tflite::Subgraph*>(context->impl_);
  const auto* subgraphs = subgraph->GetSubgraphs();
  if (subgraphs == nullptr || params->subgraph_index <= 0 ||
      static_cast<size_t>(params->subgraph_index) >= subgraphs->size()) {
    return absl::UnimplementedError(
        "Affine quantized INT2 weights require an inspectable decomposition "
        "subgraph in odml.rotated_linear.");
  }
  const ::tflite::Subgraph* decomp = (*subgraphs)[params->subgraph_index].get();
  if (decomp == nullptr || decomp->inputs().size() < 2 ||
      decomp->outputs().size() != 1) {
    return absl::UnimplementedError(
        "Unsupported decomposition subgraph for affine INT2 "
        "odml.rotated_linear.");
  }

  auto find_producer =
      [decomp](
          int tensor_idx) -> const std::pair<TfLiteNode, TfLiteRegistration>* {
    for (size_t i = 0; i < decomp->nodes_size(); ++i) {
      const auto* nr = decomp->node_and_registration(static_cast<int>(i));
      if (nr == nullptr || nr->first.outputs == nullptr) continue;
      for (int o = 0; o < nr->first.outputs->size; ++o) {
        if (nr->first.outputs->data[o] == tensor_idx) {
          return nr;
        }
      }
    }
    return nullptr;
  };

  auto fc_is_plain_with_decomp_weight = [&](const TfLiteNode& fc_node) -> bool {
    if (fc_node.inputs == nullptr || fc_node.inputs->size < 2) return false;
    if (fc_node.builtin_data != nullptr &&
        static_cast<const TfLiteFullyConnectedParams*>(fc_node.builtin_data)
                ->activation != kTfLiteActNone) {
      return false;
    }
    const int decomp_w_id = decomp->inputs()[1];
    const int fc_w_id = fc_node.inputs->data[1];
    if (fc_w_id == decomp_w_id) return true;
    const auto* dq = find_producer(fc_w_id);
    return dq != nullptr &&
           dq->second.builtin_code == kTfLiteBuiltinDequantize &&
           dq->first.inputs != nullptr && dq->first.inputs->size == 1 &&
           dq->first.inputs->data[0] == decomp_w_id;
  };

  int cur_id = decomp->outputs()[0];
  if (has_out_scale) {
    const auto* dq = find_producer(cur_id);
    if (dq == nullptr ||
        dq->second.builtin_code != kTfLiteBuiltinDequantize ||
        dq->first.inputs == nullptr || dq->first.inputs->size != 1) {
      return absl::UnimplementedError(
          "Expected trailing QUANTIZE/DEQUANTIZE in out_scale affine INT2 "
          "odml.rotated_linear decomposition.");
    }
    const auto* q = find_producer(dq->first.inputs->data[0]);
    if (q == nullptr || q->second.builtin_code != kTfLiteBuiltinQuantize ||
        q->first.inputs == nullptr || q->first.inputs->size != 1) {
      return absl::UnimplementedError(
          "Expected trailing QUANTIZE/DEQUANTIZE in out_scale affine INT2 "
          "odml.rotated_linear decomposition.");
    }
    cur_id = q->first.inputs->data[0];
  }

  const auto* tail = find_producer(cur_id);
  if (tail == nullptr) {
    return absl::UnimplementedError(
        "Unrecognized decomposition tail for affine INT2 odml.rotated_linear.");
  }

  // Plain uncentered affine INT2: decomposition ends directly in the FC op.
  if (tail->second.builtin_code == kTfLiteBuiltinFullyConnected) {
    if (!fc_is_plain_with_decomp_weight(tail->first)) {
      return absl::UnimplementedError(
          "Affine INT2 odml.rotated_linear decomposition FC does not consume "
          "the composite weight operand.");
    }
    return false;
  }

  // Centered affine INT2: ADD(FC(x_rot, W), MUL(SUM(x_rot, -1), 0.5 * scale)).
  if (tail->second.builtin_code != kTfLiteBuiltinAdd ||
      tail->first.inputs == nullptr || tail->first.inputs->size != 2 ||
      tail->first.builtin_data == nullptr ||
      static_cast<const TfLiteAddParams*>(tail->first.builtin_data)
              ->activation != kTfLiteActNone) {
    return absl::UnimplementedError(
        "Unrecognized decomposition tail for affine INT2 odml.rotated_linear.");
  }
  for (int i = 0; i < weight_quant.zero_point->size; ++i) {
    if (weight_quant.zero_point->data[i] != 0) {
      return absl::UnimplementedError(
          "Centered affine INT2 odml.rotated_linear requires zero_point == 0.");
    }
  }

  for (int i = 0; i < 2; ++i) {
    const int fc_out_id = tail->first.inputs->data[i];
    const int mul_out_id = tail->first.inputs->data[1 - i];
    const auto* fc = find_producer(fc_out_id);
    const auto* mul = find_producer(mul_out_id);
    if (fc == nullptr ||
        fc->second.builtin_code != kTfLiteBuiltinFullyConnected ||
        !fc_is_plain_with_decomp_weight(fc->first) || mul == nullptr ||
        mul->second.builtin_code != kTfLiteBuiltinMul ||
        mul->first.inputs == nullptr || mul->first.inputs->size != 2 ||
        mul->first.builtin_data == nullptr ||
        static_cast<const TfLiteMulParams*>(mul->first.builtin_data)
                ->activation != kTfLiteActNone) {
      continue;
    }
    const int fc_in_id = fc->first.inputs->data[0];
    const TfLiteTensor* fc_in_tensor = decomp->tensor(fc_in_id);
    if (fc_in_tensor == nullptr || fc_in_tensor->dims == nullptr ||
        fc_in_tensor->dims->size < 1) {
      continue;
    }
    const int last_axis = fc_in_tensor->dims->size - 1;
    for (int j = 0; j < 2; ++j) {
      const int sum_out_id = mul->first.inputs->data[j];
      const int const_id = mul->first.inputs->data[1 - j];
      const auto* sum = find_producer(sum_out_id);
      const TfLiteTensor* half_scales_tensor = decomp->tensor(const_id);
      if (sum == nullptr || sum->second.builtin_code != kTfLiteBuiltinSum ||
          sum->first.inputs == nullptr || sum->first.inputs->size != 2 ||
          sum->first.inputs->data[0] != fc_in_id ||
          sum->first.builtin_data == nullptr ||
          !static_cast<const TfLiteReducerParams*>(sum->first.builtin_data)
               ->keep_dims ||
          half_scales_tensor == nullptr) {
        continue;
      }
      const TfLiteTensor* axes_tensor =
          decomp->tensor(sum->first.inputs->data[1]);
      if (axes_tensor == nullptr || !tflite::IsConstantTensor(axes_tensor) ||
          axes_tensor->type != kTfLiteInt32 ||
          axes_tensor->data.i32 == nullptr ||
          axes_tensor->bytes != sizeof(int32_t)) {
        continue;
      }
      const int axis = axes_tensor->data.i32[0];
      if (axis != -1 && axis != last_axis) {
        continue;
      }
      if (!IsHalfScalesConstant(*half_scales_tensor, weight_quant,
                                out_features)) {
        continue;
      }
      return true;
    }
  }

  return absl::UnimplementedError(
      "Unrecognized decomposition tail for affine INT2 odml.rotated_linear.");
}

absl::StatusOr<RotatedLinearWeightSpec> ValidateAndBuildWeightSpec(
    const TfLiteTensor* tensors, size_t tensors_size,
    const TfLiteNode& tflite_node, int node_input_index,
    bool allow_null_host_data, bool is_external_weight = false,
    const TfLiteContext* context = nullptr, bool has_out_scale = false) {
  const int tensor_id = tflite_node.inputs->data[node_input_index];
  if (!IsValidTensorId(tensor_id, tensors_size)) {
    return absl::InvalidArgumentError("Invalid weight tensor index.");
  }
  const TfLiteTensor& tensor = tensors[tensor_id];
  const bool allow_external_quantized =
      allow_null_host_data && is_external_weight &&
      IsRotatedLinearQuantizedWeightType(tensor.type);
  if (!tflite::IsConstantTensor(&tensor) && !allow_external_quantized) {
    return absl::UnimplementedError(
        "odml.rotated_linear requires constant weight tensors.");
  }
  if (tensor.dims == nullptr || tensor.dims->size != 2 ||
      tensor.dims->data[0] <= 0 || tensor.dims->data[1] <= 0) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear weight tensors must be 2-D with positive dims.");
  }
  const OHWI expected_ohwi(tensor.dims->data[0], 1, 1, tensor.dims->data[1]);

  RotatedLinearWeightSpec spec;
  spec.node_input_index = node_input_index;
  spec.tensor_id = tensor_id;
  spec.type = tensor.type;
  spec.quant_type = tensor.quantization.type;
  spec.shape = expected_ohwi;

  if (IsFloatTensorType(tensor.type)) {
    if (tensor.quantization.type != kTfLiteNoQuantization) {
      return absl::UnimplementedError(
          "Unexpected quantization parameters on float weight tensor.");
    }
    ABSL_RETURN_IF_ERROR(ValidateWeightBuffer(tensor, expected_ohwi,
                                              /*allow_null_host_data=*/false));
    return spec;
  }

  if (!IsRotatedLinearQuantizedWeightType(tensor.type)) {
    return absl::UnimplementedError(
        absl::StrCat("Unsupported odml.rotated_linear weight type: ",
                     TfLiteTypeGetName(tensor.type)));
  }

  // Only the weight (input 1) can be consumed in its quantized form; the
  // rotation factors are always dequantized on the host. The quantized
  // FullyConnected kernels read the scale and zero point of a weight with a
  // single output channel as scalar arguments, which shared weights don't bind.
  if (node_input_index == 1 && expected_ohwi.o == 1) {
    return absl::UnimplementedError(
        "Quantized odml.rotated_linear weights require more than one output "
        "channel.");
  }

  if (tensor.quantization.type == kTfLiteBlockwiseQuantizationV2) {
    ABSL_ASSIGN_OR_RETURN(const BlockwiseV2Params params,
                          GetBlockwiseV2Params(tensors, tensors_size, tensor));
    BlockwiseV2WeightsInfo info;
    ABSL_RETURN_IF_ERROR(GetBlockwiseV2WeightsInfo(tensor, params, &info));
    if (info.weights_shape != expected_ohwi) {
      return absl::InvalidArgumentError(
          "BlockwiseV2 weight shape does not match resolved OHWI shape.");
    }
    // The quantized FullyConnected kernels read blockwise scales per group of
    // 4-channel input slices.
    if (node_input_index == 1 && info.scale_shape.i > 1 &&
        (info.weights_shape.i / info.scale_shape.i) % 4 != 0) {
      return absl::UnimplementedError(
          "BlockwiseV2 weights with several blocks along the input channels "
          "require a block size divisible by 4.");
    }
    // An INT2 weight of this composite is centered, (q + 0.5) * scale. Only a
    // zero-point tensor says so on the weight itself; without one the
    // centering may live in the composite's decomposition alone.
    if (tensor.type == kTfLiteInt2 && !info.has_zero_point) {
      return absl::UnimplementedError(
          "INT2 odml.rotated_linear weights require BlockwiseV2 zero points.");
    }
    ABSL_RETURN_IF_ERROR(
        ValidateWeightBuffer(tensor, expected_ohwi, allow_external_quantized));
    spec.scale_shape = info.scale_shape;
    spec.has_zero_point = info.has_zero_point;
    return spec;
  }

  if (tensor.quantization.type == kTfLiteAffineQuantization &&
      tensor.quantization.params != nullptr) {
    const auto* q = static_cast<const TfLiteAffineQuantization*>(
        tensor.quantization.params);
    if (q->quantized_dimension != 0) {
      return absl::InvalidArgumentError(
          "Affine quantized weights require quantized_dimension == 0.");
    }
    if (q->scale == nullptr ||
        (q->scale->size != 1 && q->scale->size != expected_ohwi.o)) {
      return absl::InvalidArgumentError(
          "Affine quantized weights require scalar or per-channel scales.");
    }
    if (q->zero_point == nullptr ||
        (q->zero_point->size != 1 && q->zero_point->size != q->scale->size)) {
      return absl::InvalidArgumentError(
          "Affine quantized weights require scalar or per-channel zero "
          "points.");
    }
    // The quantized FullyConnected kernels read one scale per output channel
    // of the weight and don't broadcast a scalar scale. The rotation factors
    // are dequantized on the host, which does.
    if (node_input_index == 1 && q->scale->size != expected_ohwi.o) {
      return absl::UnimplementedError(
          "Affine quantized odml.rotated_linear weights with several output "
          "channels require per-channel scales.");
    }
    if (tensor.type == kTfLiteInt2) {
      if (node_input_index != 1) {
        return absl::UnimplementedError(
            "Affine quantized INT2 rotation factors are not supported in "
            "odml.rotated_linear.");
      }
      ABSL_ASSIGN_OR_RETURN(
          spec.is_centered_affine_int2,
          InspectAffineInt2Decomposition(context, tflite_node, *q,
                                         expected_ohwi.o, has_out_scale));
    }
    ABSL_RETURN_IF_ERROR(
        ValidateWeightBuffer(tensor, expected_ohwi, allow_external_quantized));
    spec.scale_shape = OHWI(q->scale->size, 1, 1, 1);
    spec.has_zero_point = true;
    return spec;
  }

  return absl::UnimplementedError(
      "Unsupported quantization type on odml.rotated_linear weight tensor.");
}

absl::Status ValidateBiasTensor(const TfLiteTensor& tensor, int out_features) {
  if (!tflite::IsConstantTensor(&tensor)) {
    return absl::UnimplementedError(
        "odml.rotated_linear requires constant bias tensor.");
  }
  if (!IsFloatTensorType(tensor.type)) {
    return absl::UnimplementedError(
        "odml.rotated_linear bias tensor must be float32 or float16.");
  }
  if (tensor.dims == nullptr || tensor.dims->size != 1 ||
      tensor.dims->data[0] != out_features) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear bias tensor must have shape [O].");
  }
  if (tensor.data.raw_const == nullptr) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear bias tensor has null host data.");
  }
  const size_t elem_size = tensor.type == kTfLiteFloat16 ? 2 : 4;
  if (tensor.bytes < static_cast<size_t>(out_features) * elem_size) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear bias tensor buffer is too small.");
  }
  return absl::OkStatus();
}

template <typename FcAttrT, DataType kWeightType>
RotatedLinearQuantizedFcOpSpec MakeQuantizedFcOpSpec(
    OperationType op_type, const RotatedLinearWeightSpec& spec,
    std::vector<float> bias) {
  FcAttrT attr;
  ::ml_drift::Tensor<OHWI, kWeightType> weights;
  weights.shape = spec.shape;
  attr.weights = std::move(weights);
  attr.scale.shape = spec.scale_shape;
  if (spec.has_zero_point) {
    attr.zero_point.shape = spec.scale_shape;
  }
  if (!bias.empty()) {
    attr.bias.shape = Linear(static_cast<int>(bias.size()));
    attr.bias.data = std::move(bias);
  }
  return RotatedLinearQuantizedFcOpSpec{
      .op_type = ToString(op_type),
      .attributes = std::move(attr),
  };
}

struct PreparedWeight {
  RotatedLinearWeightSpec spec;
  bool is_shared = false;
  int preferred_global_id = -1;
  std::vector<float> host_fallback;
};

PreparedWeight PrepareWeight(absl::Span<const TfLiteTensor> tensors,
                             ObjectReader* reader,
                             const RotatedLinearWeightSpec& spec,
                             bool allow_sharing) {
  PreparedWeight prepared;
  prepared.spec = spec;
  if (allow_sharing && IsRotatedLinearQuantizedWeightType(spec.type)) {
    reader->AllowSharingInput(spec.node_input_index);
    const ObjectReader::ConstantInputSharingInfo share =
        reader->GetSharingInfoByNodeInputIndex(spec.node_input_index);
    if (share.IsShared()) {
      prepared.is_shared = true;
      prepared.preferred_global_id = share.PreferredId();
    }
  }
  if (!prepared.is_shared) {
    prepared.host_fallback =
        ExtractRotatedLinearHostWeight(tensors.data(), tensors.size(), spec);
  }
  return prepared;
}

Value* BuildIntermediateValue(GraphFloat32* graph, DataType type,
                              const BHWC& shape) {
  Value* v = graph->NewValue();
  v->tensor.type = type;
  v->tensor.shape = shape;
  return v;
}

Value* MaybeAddInt8QuantizeAndDequantize(GraphFloat32* graph, Value* src,
                                         std::optional<float> scale) {
  if (!scale.has_value()) {
    return src;
  }
  Value* dst =
      BuildIntermediateValue(graph, src->tensor.type, src->tensor.shape);
  Node* qdq = graph->NewNode();
  qdq->operation.type = ToString(OperationType::kQuantizeAndDequantize);
  QuantizeAndDequantizeAttributes attr;
  attr.min = -128.0f * (*scale);
  attr.max = 127.0f * (*scale);
  attr.scale = *scale;
  qdq->operation.attributes = attr;
  graph->AddConsumer(qdq->id, src->id);
  graph->SetProducer(qdq->id, dst->id);
  return dst;
}

Value* AddReshape(GraphFloat32* graph, Value* src, const BHWC& new_shape) {
  if (src->tensor.shape == new_shape) {
    return src;
  }
  Value* dst = BuildIntermediateValue(graph, src->tensor.type, new_shape);
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::kReshape);
  node->operation.attributes = ReshapeAttributes{.new_shape = new_shape};
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
  return dst;
}

Value* AddSwapWCTranspose(GraphFloat32* graph, Value* src) {
  const BHWC& s = src->tensor.shape;
  const BHWC dst_shape(s.b, s.h, s.c, s.w);
  Value* dst = BuildIntermediateValue(graph, src->tensor.type, dst_shape);
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::kTranspose);
  node->operation.attributes = TransposeAttributes{.perm = BHWC(0, 1, 3, 2)};
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
  return dst;
}

// Adds a Kronecker input rotation (`Y = rot_outer @ (X @ rot_inner^T)`, or
// 1-stage `Y = X @ rot_inner^T` when `outer_weights` is empty) as a single node
// that preserves the shape of `src`.
Value* AddKroneckerRotationNode(GraphFloat32* graph, Value* src, int inner_size,
                                int outer_size,
                                std::vector<float> inner_weights,
                                std::vector<float> outer_weights) {
  Value* dst =
      BuildIntermediateValue(graph, src->tensor.type, src->tensor.shape);
  Node* node = graph->NewNode();
  node->operation.type = std::string(kKroneckerRotationType);
  KroneckerRotationAttributes attr;
  attr.inner_size = inner_size;
  attr.outer_size = outer_size;
  attr.inner_weights = std::move(inner_weights);
  attr.outer_weights = std::move(outer_weights);
  node->operation.attributes = std::move(attr);
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
  return dst;
}

void AddHostFloatFcOp(GraphFloat32* graph, Value* src, Value* dst,
                      const RotatedLinearWeightSpec& spec,
                      std::vector<float> host_fallback,
                      std::vector<float> bias = {}) {
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::kFullyConnected);
  ::ml_drift::FullyConnectedAttributes attr;
  attr.weights.shape = spec.shape;
  attr.weights.data = std::move(host_fallback);
  attr.weights.data.resize(
      attr.weights.shape.DimensionsProduct() + XNN_EXTRA_BYTES / sizeof(float),
      0.0f);
  if (!bias.empty()) {
    attr.bias.shape = Linear(static_cast<int>(bias.size()));
    attr.bias.data = std::move(bias);
  }
  node->operation.attributes = std::move(attr);
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
}

void AddSharedQuantizedFcOp(GraphFloat32* graph, ObjectReader* reader,
                            Value* src, Value* dst,
                            const RotatedLinearWeightSpec& spec,
                            int preferred_global_id,
                            std::vector<float> bias = {}) {
  Node* node = graph->NewNode();
  graph->AddConsumer(node->id, src->id);
  Value* weights = nullptr;
  reader->ReadQuantizedValueByTensorIdx(
      spec.tensor_id,
      BHWC(spec.shape.o, spec.shape.h, spec.shape.w, spec.shape.i), &weights);
  graph->AddConsumer(node->id, weights->id);
  reader->SetSharedTensor(weights->id, preferred_global_id, spec.tensor_id,
                          /*dequant_forced=*/false, /*layout=*/std::nullopt,
                          /*oi_transposed=*/false);
  RotatedLinearQuantizedFcOpSpec fc_spec =
      BuildRotatedLinearQuantizedFcOpSpec(spec, std::move(bias));
  node->operation.type = std::move(fc_spec.op_type);
  node->operation.attributes = std::move(fc_spec.attributes);
  graph->SetProducer(node->id, dst->id);
}

// Adds the per-channel constant `bias` to `src`, the way an ADD with a constant
// 1-D operand is lowered: one runtime input and a `Linear` tensor over the
// channels in `ElementwiseAttributes::param`.
void AddBiasAddOp(GraphFloat32* graph, Value* src, Value* dst,
                  std::vector<float> bias) {
  Node* node = graph->NewNode();
  node->operation.type = ToString(OperationType::kAdd);
  ::ml_drift::Tensor<Linear, DataType::kFloat32> param;
  param.shape = Linear(static_cast<int>(bias.size()));
  param.data = std::move(bias);
  ::ml_drift::ElementwiseAttributes attr;
  attr.param = std::move(param);
  node->operation.attributes = std::move(attr);
  graph->AddConsumer(node->id, src->id);
  graph->SetProducer(node->id, dst->id);
}

// Emits `dst = fc_out + (SUM(fc_in, axis=C) * half_scales)` for centered affine
// INT2 weights `(q + 0.5) * scale`.
void AddCenteredInt2Correction(GraphFloat32* graph, Value* fc_in, Value* fc_out,
                               Value* dst, std::vector<float> half_scales) {
  const DataType dtype = fc_out->tensor.type;
  const BHWC& in_shape = fc_in->tensor.shape;
  Value* sum_x = BuildIntermediateValue(
      graph, dtype, BHWC(in_shape.b, in_shape.h, in_shape.w, 1));
  Node* sum_node = graph->NewNode();
  sum_node->operation.type = ToString(OperationType::kReduceSum);
  ReduceAttributes reduce_attr;
  reduce_attr.dims.insert(Axis::kChannels);
  sum_node->operation.attributes = std::move(reduce_attr);
  graph->AddConsumer(sum_node->id, fc_in->id);
  graph->SetProducer(sum_node->id, sum_x->id);

  Value* centered_term =
      BuildIntermediateValue(graph, dtype, dst->tensor.shape);
  Node* mul_node = graph->NewNode();
  mul_node->operation.type = ToString(OperationType::kMul);
  ::ml_drift::Tensor<Linear, DataType::kFloat32> half_scales_param;
  half_scales_param.shape = Linear(static_cast<int>(half_scales.size()));
  half_scales_param.data = std::move(half_scales);
  ::ml_drift::ElementwiseAttributes mul_attr;
  mul_attr.param = std::move(half_scales_param);
  mul_node->operation.attributes = std::move(mul_attr);
  graph->AddConsumer(mul_node->id, sum_x->id);
  graph->SetProducer(mul_node->id, centered_term->id);

  Node* add_node = graph->NewNode();
  add_node->operation.type = ToString(OperationType::kAdd);
  add_node->operation.attributes = ::ml_drift::ElementwiseAttributes{};
  graph->AddConsumer(add_node->id, fc_out->id);
  graph->AddConsumer(add_node->id, centered_term->id);
  graph->SetProducer(add_node->id, dst->id);
}

}  // namespace

bool IsRotatedLinearQuantizedWeightType(TfLiteType type) {
  return type == kTfLiteInt2 || type == kTfLiteInt4 || type == kTfLiteInt8;
}

bool IsRotatedLinearMainWeightExternal(const TfLiteContext* context,
                                       const TfLiteNode* tflite_node) {
  if (context == nullptr || context->impl_ == nullptr ||
      tflite_node == nullptr || tflite_node->inputs == nullptr ||
      tflite_node->inputs->size < 2) {
    return false;
  }
  const int weight_id = tflite_node->inputs->data[1];
  if (!IsValidTensorId(weight_id, context->tensors_size)) {
    return false;
  }
  const auto* subgraph =
      static_cast<const ::tflite::Subgraph*>(context->impl_);
  const auto& external_buffer_ids =
      subgraph->GetExternalTensorBufferIdentifiers();
  const auto it = external_buffer_ids.find(static_cast<size_t>(weight_id));
  return it != external_buffer_ids.end() && it->second != 0 &&
         it->second != kTfLiteNoBufferIdentifier;
}

absl::StatusOr<ResolvedRotatedLinearPlan> ResolveRotatedLinearPlan(
    const TfLiteTensor* tensors, size_t tensors_size,
    const TfLiteNode& tflite_node, bool main_weight_is_external,
    const TfLiteContext* context) {
  if (tensors == nullptr || tflite_node.inputs == nullptr ||
      tflite_node.outputs == nullptr) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear has null tensors, inputs, or outputs.");
  }
  if (tflite_node.inputs->size < 2 || tflite_node.outputs->size != 1) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear expects >= 2 inputs and 1 output.");
  }
  const int x_id = tflite_node.inputs->data[0];
  const int out_id = tflite_node.outputs->data[0];
  if (!IsValidTensorId(x_id, tensors_size) ||
      !IsValidTensorId(out_id, tensors_size)) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear input or output tensor index out of range.");
  }
  const TfLiteTensor& x_tensor = tensors[x_id];
  const TfLiteTensor& out_tensor = tensors[out_id];
  if (tflite::IsConstantTensor(&x_tensor) ||
      tflite::IsConstantTensor(&out_tensor)) {
    return absl::UnimplementedError(
        "odml.rotated_linear requires non-constant activations.");
  }
  if (!IsFloatTensorType(x_tensor.type) || out_tensor.type != x_tensor.type) {
    return absl::UnimplementedError(
        "odml.rotated_linear requires float32 or float16 activations of the "
        "same type.");
  }

  if (x_tensor.dims == nullptr || x_tensor.dims->size < 2 ||
      x_tensor.dims->size > 4 || out_tensor.dims == nullptr ||
      out_tensor.dims->size < 2 || out_tensor.dims->size > 4) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear activations must have rank 2..4.");
  }
  // The rotation flattens the leading dimensions of x into `int` tokens.
  int64_t num_tokens = 1;
  for (int i = 0; i < x_tensor.dims->size; ++i) {
    const int dim = x_tensor.dims->data[i];
    if (dim <= 0) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear activations must have positive dimensions.");
    }
    if (i + 1 < x_tensor.dims->size) {
      num_tokens *= dim;
      if (num_tokens > std::numeric_limits<int>::max()) {
        return absl::InvalidArgumentError(
            "odml.rotated_linear leading input dimensions overflow int32.");
      }
    }
  }
  for (int i = 0; i < out_tensor.dims->size; ++i) {
    if (out_tensor.dims->data[i] <= 0) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear activations must have positive dimensions.");
    }
  }

  ResolvedRotatedLinearPlan plan;
  plan.input_shape = ExtractTensorShape(&x_tensor);
  plan.output_shape = ExtractTensorShape(&out_tensor);
  ABSL_ASSIGN_OR_RETURN(plan.attrs, ParseFlexBufferAttributes(
                                        tflite_node, tflite_node.inputs->size));

  ABSL_ASSIGN_OR_RETURN(
      plan.weight,
      ValidateAndBuildWeightSpec(
          tensors, tensors_size, tflite_node,
          /*node_input_index=*/1,
          /*allow_null_host_data=*/main_weight_is_external,
          /*is_external_weight=*/main_weight_is_external, context,
          /*has_out_scale=*/plan.attrs.out_scale.has_value()));
  plan.out_features = plan.weight.shape.o;
  plan.in_features = plan.weight.shape.i;

  if (plan.input_shape.c != plan.in_features) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear input channels do not match weight input dim.");
  }
  if (plan.output_shape.b != plan.input_shape.b ||
      plan.output_shape.h != plan.input_shape.h ||
      plan.output_shape.w != plan.input_shape.w ||
      plan.output_shape.c != plan.out_features) {
    return absl::InvalidArgumentError(
        "odml.rotated_linear output shape does not match input/weight dims.");
  }

  if (plan.attrs.bias_idx.has_value()) {
    const int bias_id = tflite_node.inputs->data[*plan.attrs.bias_idx];
    if (!IsValidTensorId(bias_id, tensors_size)) {
      return absl::InvalidArgumentError("Invalid bias tensor index.");
    }
    ABSL_RETURN_IF_ERROR(
        ValidateBiasTensor(tensors[bias_id], plan.out_features));
    plan.bias_tensor_id = bias_id;
  }

  if (plan.attrs.rot_d_idx.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        RotatedLinearWeightSpec rot_d_spec,
        ValidateAndBuildWeightSpec(tensors, tensors_size, tflite_node,
                                   *plan.attrs.rot_d_idx,
                                   /*allow_null_host_data=*/false));
    if (rot_d_spec.shape.o != rot_d_spec.shape.i) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear rot_d must be square [d, d].");
    }
    const int d = rot_d_spec.shape.i;
    if (plan.in_features % d != 0) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear input features must be divisible by d.");
    }
    plan.rot_d = d;
    plan.rot_m = plan.in_features / d;
    plan.rot_d_weight = std::move(rot_d_spec);
  }

  if (plan.attrs.rot_m_idx.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        RotatedLinearWeightSpec rot_m_spec,
        ValidateAndBuildWeightSpec(tensors, tensors_size, tflite_node,
                                   *plan.attrs.rot_m_idx,
                                   /*allow_null_host_data=*/false));
    if (rot_m_spec.shape.o != plan.rot_m || rot_m_spec.shape.i != plan.rot_m) {
      return absl::InvalidArgumentError(
          "odml.rotated_linear rot_m must have shape [m, m] where m = I / d.");
    }
    // A [1, 1] outer factor is degenerate, and the lowering only reshapes the
    // input into [tokens, m, d] when m > 1.
    if (plan.rot_m == 1) {
      return absl::UnimplementedError(
          "odml.rotated_linear rot_m is not supported when m = I / d is 1.");
    }
    plan.rot_m_weight = std::move(rot_m_spec);
  }

  return plan;
}

std::vector<float> ExtractRotatedLinearHostWeight(
    const TfLiteTensor* tensors, size_t tensors_size,
    const RotatedLinearWeightSpec& spec) {
  ABSL_CHECK(tensors != nullptr);
  ABSL_CHECK_GE(spec.tensor_id, 0);
  ABSL_CHECK_LT(static_cast<size_t>(spec.tensor_id), tensors_size);
  const TfLiteTensor& tensor = tensors[spec.tensor_id];
  ABSL_CHECK(tensor.data.raw_const != nullptr)
      << "odml.rotated_linear host weight requires non-null host data.";
  const size_t total = spec.shape.DimensionsProduct();
  if (tensor.quantization.type == kTfLiteBlockwiseQuantizationV2) {
    const absl::StatusOr<BlockwiseV2Params> params =
        GetBlockwiseV2Params(tensors, tensors_size, tensor);
    ABSL_CHECK_OK(params.status());
    std::vector<float> raw(total);
    DequantizeBlockwiseV2(tensor, *params, raw.data());
    return raw;
  }

  const absl::StatusOr<size_t> required_bytes =
      ComputeRequiredWeightBytes(tensor.type, spec.shape);
  ABSL_CHECK_OK(required_bytes.status());
  ABSL_CHECK_GE(tensor.bytes, *required_bytes);
  if (tensor.type == kTfLiteFloat32) {
    const float* src = tensor.data.f;
    return std::vector<float>(src, src + total);
  }
  std::vector<float> raw(total);
  if (tensor.type == kTfLiteFloat16) {
    const uint16_t* src =
        reinterpret_cast<const uint16_t*>(tensor.data.raw_const);
    for (size_t i = 0; i < total; ++i) {
      raw[i] = fp16_ieee_to_fp32_value(src[i]);
    }
    return raw;
  }
  if (tensor.quantization.type == kTfLiteAffineQuantization) {
    const auto* q = static_cast<const TfLiteAffineQuantization*>(
        tensor.quantization.params);
    ABSL_CHECK(q != nullptr && q->scale != nullptr);
    const int8_t* quantized = tensor.data.int8;
    std::vector<int8_t> unpacked;
    if (tensor.type != kTfLiteInt8) {
      ABSL_CHECK(tensor.type == kTfLiteInt4 || tensor.type == kTfLiteInt2);
      ABSL_CHECK_LE(total,
                    static_cast<size_t>(std::numeric_limits<int>::max()));
      unpacked.resize(total);
      tflite::tensor_utils::UnpackPackedIntToInt8(
          tensor.data.int8, static_cast<int>(total),
          /*bit_width=*/tensor.type == kTfLiteInt2 ? 2 : 4, unpacked.data());
      quantized = unpacked.data();
    }
    const int O = spec.shape.o;
    const int I = spec.shape.i;
    for (int o = 0; o < O; ++o) {
      const float sc =
          q->scale->size == 1 ? q->scale->data[0] : q->scale->data[o];
      float zp = 0.0f;
      if (spec.is_centered_affine_int2) {
        zp = -0.5f;
      } else if (q->zero_point != nullptr && q->zero_point->size > 0) {
        zp = static_cast<float>(q->zero_point->size == 1
                                    ? q->zero_point->data[0]
                                    : q->zero_point->data[o]);
      }
      for (int i = 0; i < I; ++i) {
        const size_t idx = static_cast<size_t>(o) * I + i;
        raw[idx] = sc * (static_cast<float>(quantized[idx]) - zp);
      }
    }
    return raw;
  }
  ABSL_LOG(FATAL) << "Unsupported host quantization type "
                  << tensor.quantization.type << " for weight type "
                  << TfLiteTypeGetName(tensor.type);
}

std::vector<float> ExtractRotatedLinearHalfScales(
    const TfLiteTensor* tensors, size_t tensors_size,
    const RotatedLinearWeightSpec& spec) {
  ABSL_CHECK(tensors != nullptr);
  ABSL_CHECK_GE(spec.tensor_id, 0);
  ABSL_CHECK_LT(static_cast<size_t>(spec.tensor_id), tensors_size);
  const TfLiteTensor& tensor = tensors[spec.tensor_id];
  ABSL_CHECK_EQ(tensor.quantization.type, kTfLiteAffineQuantization);
  const auto* q =
      static_cast<const TfLiteAffineQuantization*>(tensor.quantization.params);
  ABSL_CHECK(q != nullptr && q->scale != nullptr);
  const int out_features = spec.shape.o;
  std::vector<float> half_scales(out_features);
  for (int o = 0; o < out_features; ++o) {
    const float sc =
        q->scale->size == 1 ? q->scale->data[0] : q->scale->data[o];
    half_scales[o] = 0.5f * sc;
  }
  return half_scales;
}

std::vector<float> ExtractRotatedLinearHostBias(const TfLiteTensor* tensors,
                                                size_t tensors_size,
                                                int bias_tensor_id,
                                                int out_features) {
  ABSL_CHECK(tensors != nullptr);
  ABSL_CHECK_GE(bias_tensor_id, 0);
  ABSL_CHECK_LT(static_cast<size_t>(bias_tensor_id), tensors_size);
  const TfLiteTensor& tensor = tensors[bias_tensor_id];
  ABSL_CHECK(tensor.data.raw_const != nullptr);
  if (tensor.type == kTfLiteFloat32) {
    return std::vector<float>(tensor.data.f, tensor.data.f + out_features);
  }
  ABSL_CHECK_EQ(tensor.type, kTfLiteFloat16);
  const uint16_t* src =
      reinterpret_cast<const uint16_t*>(tensor.data.raw_const);
  std::vector<float> out(out_features);
  for (int i = 0; i < out_features; ++i) {
    out[i] = fp16_ieee_to_fp32_value(src[i]);
  }
  return out;
}

RotatedLinearQuantizedFcOpSpec BuildRotatedLinearQuantizedFcOpSpec(
    const RotatedLinearWeightSpec& spec, std::vector<float> bias) {
  switch (spec.type) {
    case kTfLiteInt8:
      return MakeQuantizedFcOpSpec<::ml_drift::FullyConnectedInt8Attributes,
                                   DataType::kInt8>(
          OperationType::kFullyConnectedInt8, spec, std::move(bias));
    case kTfLiteInt4:
      return MakeQuantizedFcOpSpec<::ml_drift::FullyConnectedInt4Attributes,
                                   DataType::kInt4>(
          OperationType::kFullyConnectedInt4, spec, std::move(bias));
    case kTfLiteInt2:
      return MakeQuantizedFcOpSpec<::ml_drift::FullyConnectedInt2Attributes,
                                   DataType::kInt2>(
          OperationType::kFullyConnectedInt2, spec, std::move(bias));
    default:
      ABSL_LOG(FATAL) << "Unsupported quantized FullyConnected weight type: "
                      << TfLiteTypeGetName(spec.type);
  }
}

absl::Status RotatedLinearOperationParser::IsSupported(
    const TfLiteContext* context, const TfLiteNode* tflite_node,
    const TfLiteRegistration*) {
  ABSL_RETURN_IF_ERROR(PreCheckReadValue(context, tflite_node, 0));
  ABSL_RETURN_IF_ERROR(PreCheckOutputs(context, tflite_node));
  return ResolveRotatedLinearPlan(
             context->tensors, context->tensors_size, *tflite_node,
             IsRotatedLinearMainWeightExternal(context, tflite_node), context)
      .status();
}

void RotatedLinearOperationParser::Parse(const TfLiteNode* tflite_node,
                                         const TfLiteRegistration*,
                                         GraphFloat32* graph,
                                         ObjectReader* reader) {
  const absl::Span<const TfLiteTensor> tensors = reader->GetTensors();
  if (tflite_node->inputs != nullptr && tflite_node->inputs->size >= 2) {
    const int weight_id = tflite_node->inputs->data[1];
    if (IsValidTensorId(weight_id, tensors.size()) &&
        IsRotatedLinearQuantizedWeightType(tensors[weight_id].type)) {
      reader->AllowSharingInput(1);
    }
  }
  const bool main_weight_is_external =
      reader->GetSharingInfoByNodeInputIndex(1).HasExternalBufferId();
  const absl::StatusOr<ResolvedRotatedLinearPlan> plan =
      ResolveRotatedLinearPlan(tensors.data(), tensors.size(), *tflite_node,
                               main_weight_is_external, reader->GetContext());
  ABSL_CHECK_OK(plan.status());

  PreparedWeight main_weight =
      PrepareWeight(tensors, reader, plan->weight, /*allow_sharing=*/true);
  std::vector<float> bias_data;
  if (plan->bias_tensor_id.has_value()) {
    bias_data =
        ExtractRotatedLinearHostBias(tensors.data(), tensors.size(),
                                     *plan->bias_tensor_id, plan->out_features);
  }
  std::optional<PreparedWeight> rot_d_prepared;
  if (plan->rot_d_weight.has_value()) {
    rot_d_prepared = PrepareWeight(tensors, reader, *plan->rot_d_weight,
                                   /*allow_sharing=*/false);
  }
  std::optional<PreparedWeight> rot_m_prepared;
  if (plan->rot_m_weight.has_value()) {
    rot_m_prepared = PrepareWeight(tensors, reader, *plan->rot_m_weight,
                                   /*allow_sharing=*/false);
  }

  Value* cur = reader->ReadValue(0);
  Value* out_val = reader->ReadValueByTensorIdx(tflite_node->outputs->data[0]);
  const DataType dtype = cur->tensor.type;
  const BHWC orig_shape = cur->tensor.shape;

  // Optional Kronecker input rotation: Y = rot_m @ (X @ rot_d^T).
  if (rot_d_prepared.has_value() &&
      ShouldUseKroneckerRotationKernels(orig_shape, plan->rot_d, plan->rot_m,
                                        rot_m_prepared.has_value())) {
    std::vector<float> outer_weights;
    if (rot_m_prepared.has_value()) {
      outer_weights = std::move(rot_m_prepared->host_fallback);
    }
    cur = AddKroneckerRotationNode(graph, cur, plan->rot_d, plan->rot_m,
                                   std::move(rot_d_prepared->host_fallback),
                                   std::move(outer_weights));
  } else if (rot_d_prepared.has_value()) {
    const int tokens = orig_shape.b * orig_shape.h * orig_shape.w;
    if (plan->rot_m > 1) {
      cur = AddReshape(graph, cur, BHWC(1, tokens, plan->rot_m, plan->rot_d));
    }
    Value* d_out = BuildIntermediateValue(graph, dtype, cur->tensor.shape);
    AddHostFloatFcOp(graph, cur, d_out, rot_d_prepared->spec,
                     std::move(rot_d_prepared->host_fallback));
    cur = d_out;

    if (rot_m_prepared.has_value()) {
      cur = AddSwapWCTranspose(graph, cur);
      Value* m_out = BuildIntermediateValue(graph, dtype, cur->tensor.shape);
      AddHostFloatFcOp(graph, cur, m_out, rot_m_prepared->spec,
                       std::move(rot_m_prepared->host_fallback));
      cur = AddSwapWCTranspose(graph, m_out);
    }

    if (plan->rot_m > 1) {
      cur = AddReshape(graph, cur, orig_shape);
    }
  }

  if (plan->attrs.act_quant == RotatedLinearActQuant::kStaticInt8) {
    cur = MaybeAddInt8QuantizeAndDequantize(graph, cur, plan->attrs.in_scale);
  }

  Value* fc_dst = plan->attrs.out_scale.has_value()
                      ? BuildIntermediateValue(graph, dtype, plan->output_shape)
                      : out_val;
  if (main_weight.is_shared) {
    // A shared weight with a zero point is consumed by the quantized
    // FullyConnected with external weights, which takes its bias from an input
    // tensor and ignores the one in the attributes. Add the bias after it.
    const bool bias_as_add =
        main_weight.spec.has_zero_point && !bias_data.empty();
    const bool add_centered_term = main_weight.spec.is_centered_affine_int2;
    Value* quantized_fc_dst =
        (add_centered_term || bias_as_add)
            ? BuildIntermediateValue(graph, dtype, plan->output_shape)
            : fc_dst;
    std::vector<float> fc_bias;
    std::vector<float> trailing_bias;
    if (bias_as_add) {
      trailing_bias = std::move(bias_data);
    } else {
      fc_bias = std::move(bias_data);
    }
    AddSharedQuantizedFcOp(graph, reader, cur, quantized_fc_dst,
                           main_weight.spec, main_weight.preferred_global_id,
                           std::move(fc_bias));
    Value* post_fc = quantized_fc_dst;
    if (add_centered_term) {
      Value* centered_dst =
          bias_as_add ? BuildIntermediateValue(graph, dtype, plan->output_shape)
                      : fc_dst;
      AddCenteredInt2Correction(
          graph, cur, post_fc, centered_dst,
          ExtractRotatedLinearHalfScales(tensors.data(), tensors.size(),
                                         main_weight.spec));
      post_fc = centered_dst;
    }
    if (bias_as_add) {
      AddBiasAddOp(graph, post_fc, fc_dst, std::move(trailing_bias));
    }
  } else {
    AddHostFloatFcOp(graph, cur, fc_dst, main_weight.spec,
                     std::move(main_weight.host_fallback),
                     std::move(bias_data));
  }

  if (plan->attrs.out_scale.has_value()) {
    Node* qdq = graph->NewNode();
    qdq->operation.type = ToString(OperationType::kQuantizeAndDequantize);
    QuantizeAndDequantizeAttributes attr;
    attr.min = -128.0f * (*plan->attrs.out_scale);
    attr.max = 127.0f * (*plan->attrs.out_scale);
    attr.scale = *plan->attrs.out_scale;
    qdq->operation.attributes = attr;
    graph->AddConsumer(qdq->id, fc_dst->id);
    graph->SetProducer(qdq->id, out_val->id);
  }
}

}  // namespace litert::ml_drift
