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

#include "ml_drift_delegate/delegate/composite/ir/moe_experts_parser.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/convert/convert_aux.h"
#include "ml_drift_delegate/tflite/custom_ir_operation_parser.h"
#include "ml_drift_delegate/tflite/ir_model_builder_helper.h"
#include "ml_drift_delegate/tflite/model_builder_helper.h"
#include "tflite/builtin_ops.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"
#include "tflite/kernels/kernel_util.h"

namespace litert::ml_drift::ir {

namespace {

constexpr int kFp32InputCount = 7;
constexpr int kInt8InputCount = 10;

constexpr int kInputSrc = 0;
constexpr int kInputTopWeights = 1;
constexpr int kInputTopIndices = 2;
constexpr int kInputFp32GateWeight = 3;
constexpr int kInputFp32Ff1Weight = 4;
constexpr int kInputFp32LinearWeight = 5;
constexpr int kInputFp32PerExpertScale = 6;
constexpr int kInputInt8GateWeight = 3;
constexpr int kInputInt8GateScale = 4;
constexpr int kInputInt8Ff1Weight = 5;
constexpr int kInputInt8Ff1Scale = 6;
constexpr int kInputInt8LinearWeight = 7;
constexpr int kInputInt8LinearScale = 8;
constexpr int kInputInt8PerExpertScale = 9;

bool IsMissing(const flexbuffers::Map& map, absl::string_view key) {
  return map[std::string(key)].IsNull();
}

absl::Status ValidateShape(const ::ml_drift::BHWC& shape,
                           const ::ml_drift::BHWC& expected,
                           absl::string_view name) {
  if (shape != expected) {
    return absl::InvalidArgumentError(absl::StrCat(
        "moe expected ", name, " shape [", expected.b, ", ", expected.h, ", ",
        expected.w, ", ", expected.c, "], got [", shape.b, ", ", shape.h, ", ",
        shape.w, ", ", shape.c, "]."));
  }
  return absl::OkStatus();
}

absl::Status ValidateExpertWeight(const TfLiteTensor* tensor, int experts,
                                  int out_channels, int in_channels,
                                  absl::string_view name) {
  if (tensor->dims == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("moe ", name, " is missing dimensions."));
  }
  const ::ml_drift::BHWC shape = ::litert::ml_drift::ExtractTensorShape(tensor);
  absl::Status status = ValidateShape(
      shape, ::ml_drift::BHWC(out_channels, experts, 1, in_channels), name);
  if (!status.ok()) return status;
  if (tensor->type == kTfLiteInt2) {
    if (tensor->dims->size != 4 || experts <= 0 || out_channels <= 0 ||
        in_channels <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("moe int2 ", name, " must have 4 positive dimensions."));
    }
    const uint64_t o = static_cast<uint64_t>(out_channels);
    const uint64_t e = static_cast<uint64_t>(experts);
    const uint64_t i = static_cast<uint64_t>(in_channels);
    if (o > std::numeric_limits<uint64_t>::max() / e ||
        o * e > std::numeric_limits<uint64_t>::max() / i) {
      return absl::InvalidArgumentError(
          absl::StrCat("moe int2 ", name, " element count overflows."));
    }
    const uint64_t num_elements = o * e * i;
    if (num_elements % 4 != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "moe int2 ", name, " element count must be a multiple of 4."));
    }
    const uint64_t expected_bytes = num_elements / 4;
    if (tensor->data.raw_const == nullptr ||
        static_cast<uint64_t>(tensor->bytes) != expected_bytes) {
      return absl::InvalidArgumentError(absl::StrCat(
          "moe int2 ", name, " has missing data or unexpected byte size."));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateScale(const TfLiteTensor* tensor, int channels,
                           absl::string_view name) {
  if (tensor->type != kTfLiteFloat32 && tensor->type != kTfLiteFloat16) {
    return absl::InvalidArgumentError(
        absl::StrCat("moe expects ", name, " to be float32 or float16."));
  }
  const ::ml_drift::BHWC shape = ::litert::ml_drift::ExtractTensorShape(tensor);
  return ValidateShape(shape, ::ml_drift::BHWC(1, 1, 1, channels), name);
}

// The scale tensor is shaped [out_channels, experts, 1, blocks_per_row].
// `blocks_per_row == 1` is the per-output-channel case; larger values mean the
// input axis is split into that many equally sized blocks, each with its own
// scale. The block size is therefore `in_channels / blocks_per_row`, so the
// block count has to divide the input axis evenly.
absl::Status ValidateExpertScale(const TfLiteTensor* tensor, int experts,
                                 int out_channels, int in_channels,
                                 absl::string_view name) {
  if (tensor->type != kTfLiteFloat32 && tensor->type != kTfLiteFloat16) {
    return absl::InvalidArgumentError(
        absl::StrCat("moe expects ", name, " to be float32 or float16."));
  }
  const ::ml_drift::BHWC shape = ::litert::ml_drift::ExtractTensorShape(tensor);
  if (shape.b != out_channels || shape.h != experts || shape.w != 1) {
    return absl::InvalidArgumentError(absl::StrCat(
        "moe expected ", name, " shape [", out_channels, ", ", experts,
        ", 1, blocks], got [", shape.b, ", ", shape.h, ", ", shape.w, ", ",
        shape.c, "]."));
  }
  if (shape.c < 1 || in_channels % shape.c != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "moe expects the ", name, " block count to divide the input channel "
        "count evenly; got ", shape.c, " blocks for ", in_channels,
        " input channels."));
  }
  return absl::OkStatus();
}

absl::Status ValidateAffineInt8ZeroPoint(const TfLiteAffineQuantization* quant,
                                         absl::string_view name) {
  if (!quant->zero_point) {
    return absl::InvalidArgumentError(
        absl::StrCat("moe missing zero points for ", name, "."));
  }
  for (int i = 0; i < quant->zero_point->size; ++i) {
    if (quant->zero_point->data[i] != 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("moe only supports symmetric int8 "
                       "weights; non-zero zero point in ",
                       name, "."));
    }
  }
  return absl::OkStatus();
}

// Blockwise quantization stores the zero points in a separate tensor rather
// than inline, so the index has to be resolved against the subgraph. An index
// below zero follows the tflite optional-tensor convention and means the zero
// point is 0, i.e. the weights are symmetric. When `allow_fractional` is true
// (used for `kTfLiteBlockwiseQuantizationV2` on `int2` weights, aligned with
// linear `cint2`), a constant float32 zero-point tensor with a uniform finite
// value (e.g. broadcast `[1, 1, 1, 1]` containing `-0.5f`) is accepted and its
// scalar value is returned.
absl::StatusOr<float> ReadAndValidateBlockwiseZeroPoint(
    const TfLiteTensor* tensors, size_t tensors_size, int32_t zero_point_index,
    absl::string_view name, bool allow_fractional) {
  if (zero_point_index < 0) {
    return 0.0f;
  }
  if (tensors == nullptr ||
      static_cast<size_t>(zero_point_index) >= tensors_size) {
    return absl::InvalidArgumentError(absl::StrCat(
        "moe zero point tensor index is out of range for ", name, "."));
  }
  const TfLiteTensor& zero_point = tensors[zero_point_index];
  if (!tflite::IsConstantTensor(&zero_point) || zero_point.dims == nullptr ||
      zero_point.data.raw_const == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "moe expects a constant zero point tensor with valid data for ", name,
        "."));
  }
  size_t elem_size = 0;
  switch (zero_point.type) {
    case kTfLiteInt8:
      elem_size = sizeof(int8_t);
      break;
    case kTfLiteInt32:
      elem_size = sizeof(int32_t);
      break;
    case kTfLiteFloat32:
      elem_size = sizeof(float);
      break;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "moe has an unsupported zero point tensor type for ", name, "."));
  }
  const size_t max_elements = zero_point.bytes / elem_size;
  size_t num_elements = 1;
  for (int d = 0; d < zero_point.dims->size; ++d) {
    const int extent = zero_point.dims->data[d];
    if (extent <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "moe zero point tensor has non-positive dimension for ", name, "."));
    }
    if (static_cast<size_t>(extent) > max_elements / num_elements) {
      return absl::InvalidArgumentError(absl::StrCat(
          "moe zero point tensor buffer is too small for ", name, "."));
    }
    num_elements *= static_cast<size_t>(extent);
  }
  if (num_elements > max_elements) {
    return absl::InvalidArgumentError(absl::StrCat(
        "moe zero point tensor buffer is too small for ", name, "."));
  }
  switch (zero_point.type) {
    case kTfLiteInt8:
      for (size_t i = 0; i < num_elements; ++i) {
        if (zero_point.data.int8[i] != 0) {
          return absl::InvalidArgumentError(
              absl::StrCat("moe only supports symmetric weights; non-zero "
                           "zero point in ",
                           name, "."));
        }
      }
      return 0.0f;
    case kTfLiteInt32:
      for (size_t i = 0; i < num_elements; ++i) {
        if (zero_point.data.i32[i] != 0) {
          return absl::InvalidArgumentError(
              absl::StrCat("moe only supports symmetric weights; non-zero "
                           "zero point in ",
                           name, "."));
        }
      }
      return 0.0f;
    case kTfLiteFloat32: {
      if (!allow_fractional || num_elements == 0) {
        return absl::InvalidArgumentError(absl::StrCat(
            "moe has an unsupported zero point tensor type for ", name, "."));
      }
      const float zp0 = zero_point.data.f[0];
      if (!std::isfinite(zp0)) {
        return absl::InvalidArgumentError(
            absl::StrCat("moe zero point must be finite for ", name, "."));
      }
      for (size_t i = 1; i < num_elements; ++i) {
        if (zero_point.data.f[i] != zp0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "moe requires a uniform scalar zero point for ", name, "."));
        }
      }
      return zp0;
    }
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "moe has an unsupported zero point tensor type for ", name, "."));
  }
}

absl::StatusOr<float> ReadAndValidateWeightZeroPoint(
    const TfLiteTensor* tensors, size_t tensors_size,
    const TfLiteTensor* tensor, absl::string_view name, bool allow_fractional) {
  if (tensor->quantization.params == nullptr) {
    return absl::InvalidArgumentError(absl::StrCat(
        "moe expects affine or blockwise quantization for ", name, "."));
  }
  switch (tensor->quantization.type) {
    case kTfLiteAffineQuantization: {
      absl::Status status = ValidateAffineInt8ZeroPoint(
          static_cast<const TfLiteAffineQuantization*>(
              tensor->quantization.params),
          name);
      if (!status.ok()) return status;
      return 0.0f;
    }
    case kTfLiteBlockwiseQuantization:
      return ReadAndValidateBlockwiseZeroPoint(
          tensors, tensors_size,
          static_cast<const TfLiteBlockwiseQuantization*>(
              tensor->quantization.params)
              ->zero_point,
          name, /*allow_fractional=*/false);
    case kTfLiteMultiAxisQuantization:
      // Emitted by the converter for per-expert blockwise weights. The block
      // scales are also passed to the op as the separate *_scale inputs.
      return ReadAndValidateBlockwiseZeroPoint(
          tensors, tensors_size,
          static_cast<const TfLiteMultiAxisQuantization*>(
              tensor->quantization.params)
              ->zero_points,
          name, /*allow_fractional=*/false);
    case kTfLiteBlockwiseQuantizationV2:
      return ReadAndValidateBlockwiseZeroPoint(
          tensors, tensors_size,
          static_cast<const TfLiteBlockwiseQuantizationV2*>(
              tensor->quantization.params)
              ->zero_point,
          name, allow_fractional);
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "moe expects affine or blockwise quantization for ", name, "."));
  }
}

bool IsMissingCustomOptions(const TfLiteNode* tflite_node,
                            const TfLiteRegistration* registration) {
  return registration != nullptr &&
         registration->builtin_code == kTfLiteBuiltinCustom &&
         (tflite_node->custom_initial_data == nullptr ||
          tflite_node->custom_initial_data_size == 0);
}

absl::StatusOr<flexbuffers::Map> ReadAttributeMap(
    const TfLiteNode* tflite_node, const TfLiteRegistration* registration) {
  if (registration == nullptr) {
    return absl::InvalidArgumentError("moe is missing registration.");
  }
  if (registration->builtin_code == kTfLiteBuiltinCustom) {
    if (IsMissingCustomOptions(tflite_node, registration)) {
      return absl::InvalidArgumentError("moe is missing custom options.");
    }
    return flexbuffers::GetRoot(
               static_cast<const uint8_t*>(tflite_node->custom_initial_data),
               tflite_node->custom_initial_data_size)
        .AsMap();
  }
  return absl::InvalidArgumentError("moe has unsupported op carrier.");
}

absl::StatusOr<MoeExpertsAttributes> ReadAttributes(
    const TfLiteNode* tflite_node, const TfLiteRegistration* registration) {
  auto map_or = ReadAttributeMap(tflite_node, registration);
  if (!map_or.ok()) return map_or.status();
  const flexbuffers::Map map = map_or.value();

  for (absl::string_view key : {"num_experts", "num_active_experts",
                                "model_dim", "hidden_dim", "weight_type"}) {
    if (IsMissing(map, key)) {
      return absl::InvalidArgumentError(
          absl::StrCat("moe is missing ", key, "."));
    }
  }
  // The kernel emits the tanh approximation of GELU, which is what Gemma 4's
  // reference implementation (`F.gelu(..., approximate="tanh")`) uses.
  // "gelu_tanh" is the accurate label; "gelu" is the legacy spelling emitted by
  // older exporters for the same math and is still accepted.
  MoeExpertsAttributes::Activation parsed_activation =
      MoeExpertsAttributes::Activation::kGeluTanh;
  if (!IsMissing(map, "activation")) {
    const std::string activation = map["activation"].AsString().str();
    if (activation == "gelu" || activation == "gelu_tanh") {
      parsed_activation = MoeExpertsAttributes::Activation::kGeluTanh;
    } else if (activation == "silu" || activation == "swish") {
      parsed_activation = MoeExpertsAttributes::Activation::kSilu;
    } else {
      return absl::InvalidArgumentError(
          "moe only supports activation in {'gelu_tanh', 'gelu', 'silu', "
          "'swish'}.");
    }
  }
  if (!IsMissing(map, "renormalized_top_weights") &&
      !map["renormalized_top_weights"].AsBool()) {
    return absl::InvalidArgumentError(
        "moe expects renormalized_top_weights=true.");
  }

  MoeExpertsAttributes attr;
  attr.activation = parsed_activation;
  attr.num_experts = map["num_experts"].AsInt32();
  attr.num_active_experts = map["num_active_experts"].AsInt32();
  attr.model_dim = map["model_dim"].AsInt32();
  attr.hidden_dim = map["hidden_dim"].AsInt32();
  if (!IsMissing(map, "gate_softcap")) {
    attr.gate_softcap = map["gate_softcap"].AsFloat();
  }
  if (!IsMissing(map, "up_softcap")) {
    attr.up_softcap = map["up_softcap"].AsFloat();
  }
  if (!IsMissing(map, "hidden_rot_q2_input_index")) {
    attr.hidden_rot_q2_input_index =
        map["hidden_rot_q2_input_index"].AsInt32();
  }
  if (!IsMissing(map, "hidden_rot_q1_input_index")) {
    attr.hidden_rot_q1_input_index =
        map["hidden_rot_q1_input_index"].AsInt32();
  }
  if (attr.hidden_rot_q1_input_index >= 0 &&
      attr.hidden_rot_q2_input_index < 0) {
    return absl::InvalidArgumentError(
        "moe hidden_rot_q1_input_index requires hidden_rot_q2_input_index.");
  }
  if (!std::isfinite(attr.gate_softcap) || attr.gate_softcap < 0.0f ||
      !std::isfinite(attr.up_softcap) || attr.up_softcap < 0.0f) {
    return absl::InvalidArgumentError(
        "moe gate_softcap and up_softcap must be finite and non-negative.");
  }
  if ((attr.gate_softcap > 0.0f || attr.up_softcap > 0.0f) &&
      attr.activation != MoeExpertsAttributes::Activation::kSilu) {
    return absl::InvalidArgumentError(
        "moe gate_softcap and up_softcap require silu activation.");
  }
  const std::string weight_type = map["weight_type"].AsString().str();
  if (weight_type == "fp32") {
    attr.weight_type = MoeExpertsAttributes::WeightType::kFp32;
  } else if (weight_type == "int8") {
    attr.weight_type = MoeExpertsAttributes::WeightType::kInt8;
  } else if (weight_type == "int4") {
    attr.weight_type = MoeExpertsAttributes::WeightType::kInt4;
  } else if (weight_type == "int2") {
    attr.weight_type = MoeExpertsAttributes::WeightType::kInt2;
  } else {
    return absl::InvalidArgumentError(
        absl::StrCat("moe unsupported weight_type: ", weight_type));
  }

  if (attr.num_experts <= 0 || attr.num_active_experts <= 0 ||
      attr.model_dim <= 0 || attr.hidden_dim <= 0) {
    return absl::InvalidArgumentError("moe dimensions must be positive.");
  }
  if (attr.num_active_experts > attr.num_experts) {
    return absl::InvalidArgumentError(
        "moe num_active_experts must be <= num_experts.");
  }
  return attr;
}

absl::StatusOr<MoeExpertsAttributes> InferAttributesFromTensors(
    const TfLiteNode* tflite_node, const TfLiteTensor* src,
    const TfLiteTensor* top_indices, const TfLiteTensor* gate_weight,
    const TfLiteTensor* linear_weight) {
  MoeExpertsAttributes attr;
  if (tflite_node->inputs->size == kFp32InputCount) {
    attr.weight_type = MoeExpertsAttributes::WeightType::kFp32;
  } else if (tflite_node->inputs->size == kInt8InputCount) {
    attr.weight_type = (gate_weight->type == kTfLiteInt2)
                           ? MoeExpertsAttributes::WeightType::kInt2
                       : (gate_weight->type == kTfLiteInt4)
                           ? MoeExpertsAttributes::WeightType::kInt4
                           : MoeExpertsAttributes::WeightType::kInt8;
  } else {
    return absl::InvalidArgumentError(
        "moe cannot infer weight_type from input count.");
  }

  const ::ml_drift::BHWC src_shape =
      ::litert::ml_drift::ExtractTensorShape(src);
  const ::ml_drift::BHWC top_indices_shape =
      ::litert::ml_drift::ExtractTensorShape(top_indices);
  const ::ml_drift::BHWC gate_shape =
      ::litert::ml_drift::ExtractTensorShape(gate_weight);
  const ::ml_drift::BHWC linear_shape =
      ::litert::ml_drift::ExtractTensorShape(linear_weight);
  attr.model_dim = src_shape.c;
  attr.hidden_dim = gate_shape.b;
  attr.num_experts = gate_shape.h;
  attr.num_active_experts = top_indices_shape.c;

  if (attr.num_experts <= 0 || attr.num_active_experts <= 0 ||
      attr.model_dim <= 0 || attr.hidden_dim <= 0) {
    return absl::InvalidArgumentError(
        "moe inferred dimensions must be positive.");
  }
  if (attr.num_active_experts > attr.num_experts) {
    return absl::InvalidArgumentError(
        "moe inferred num_active_experts must be <= num_experts.");
  }
  if (src_shape.b != 1 || src_shape.h != 1 || top_indices_shape.b != 1 ||
      top_indices_shape.h != 1 || top_indices_shape.w != src_shape.w ||
      gate_shape.w != 1 || gate_shape.c != attr.model_dim ||
      linear_shape.b != attr.model_dim || linear_shape.h != attr.num_experts ||
      linear_shape.w != 1 || linear_shape.c != attr.hidden_dim) {
    return absl::InvalidArgumentError(
        "moe cannot infer consistent attributes from shapes.");
  }
  return attr;
}

absl::Status GetInputTensor(const TfLiteContext* context,
                            const TfLiteNode* tflite_node, int index,
                            const TfLiteTensor** tensor) {
  if (index < 0 || index >= tflite_node->inputs->size) {
    return absl::InvalidArgumentError("moe invalid input index.");
  }
  int tensor_index = tflite_node->inputs->data[index];
  if (tensor_index == kTfLiteOptionalTensor) {
    return absl::InvalidArgumentError("moe input is optional tensor.");
  }
  *tensor = &context->tensors[tensor_index];
  return absl::OkStatus();
}

absl::StatusOr<MoeExpertsAttributes> ReadAttributesOrInfer(
    const TfLiteContext* context, const TfLiteNode* tflite_node,
    const TfLiteRegistration* registration) {
  absl::StatusOr<MoeExpertsAttributes> attr =
      ReadAttributes(tflite_node, registration);
  if (attr.ok() || !IsMissingCustomOptions(tflite_node, registration)) {
    return attr;
  }
  if (tflite_node->inputs->size != kFp32InputCount &&
      tflite_node->inputs->size != kInt8InputCount) {
    return attr.status();
  }

  const TfLiteTensor* src = nullptr;
  const TfLiteTensor* top_indices = nullptr;
  const TfLiteTensor* gate_weight = nullptr;
  const TfLiteTensor* linear_weight = nullptr;
  auto status = GetInputTensor(context, tflite_node, kInputSrc, &src);
  if (!status.ok()) return status;
  status = GetInputTensor(context, tflite_node, kInputTopIndices, &top_indices);
  if (!status.ok()) return status;
  status =
      GetInputTensor(context, tflite_node, kInputInt8GateWeight, &gate_weight);
  if (!status.ok()) return status;
  const int linear_weight_index = tflite_node->inputs->size == kFp32InputCount
                                      ? kInputFp32LinearWeight
                                      : kInputInt8LinearWeight;
  status =
      GetInputTensor(context, tflite_node, linear_weight_index, &linear_weight);
  if (!status.ok()) return status;

  return InferAttributesFromTensors(tflite_node, src, top_indices, gate_weight,
                                    linear_weight);
}

absl::Status MoeExpertsIsSupported(const TfLiteContext* context,
                                   const TfLiteNode* tflite_node,
                                   const TfLiteRegistration* registration) {
  auto attr_or = ReadAttributesOrInfer(context, tflite_node, registration);
  if (!attr_or.ok()) return attr_or.status();
  const MoeExpertsAttributes attr = attr_or.value();

  const int base_inputs =
      attr.weight_type == MoeExpertsAttributes::WeightType::kFp32
          ? kFp32InputCount
          : kInt8InputCount;
  const int q2_idx = attr.hidden_rot_q2_input_index;
  const int q1_idx = attr.hidden_rot_q1_input_index;
  const int expected_inputs =
      base_inputs + (q2_idx >= 0 ? 1 : 0) + (q1_idx >= 0 ? 1 : 0);
  if (tflite_node->inputs->size != expected_inputs) {
    return absl::UnavailableError(
        absl::StrCat("moe expects ", expected_inputs, " inputs."));
  }
  if ((q2_idx >= 0 &&
       (q2_idx < base_inputs || q2_idx >= tflite_node->inputs->size)) ||
      (q1_idx >= 0 && (q1_idx < base_inputs ||
                       q1_idx >= tflite_node->inputs->size ||
                       q1_idx == q2_idx))) {
    return absl::InvalidArgumentError(
        "moe has out-of-range hidden_rot input indices.");
  }
  if (tflite_node->outputs->size != 1) {
    return absl::InvalidArgumentError("moe expects 1 output.");
  }

  const TfLiteTensor* src = nullptr;
  auto status = GetInputTensor(context, tflite_node, kInputSrc, &src);
  if (!status.ok()) return status;
  const ::ml_drift::BHWC src_shape =
      ::litert::ml_drift::ExtractTensorShape(src);
  if (src_shape.b != 1 || src_shape.h != 1 || src_shape.c != attr.model_dim) {
    return absl::UnavailableError(
        "moe expects src shape [1, seq, model_dim] or "
        "[1, 1, seq, model_dim].");
  }
  const int sequence_size = src_shape.w;

  const TfLiteTensor* top_weights = nullptr;
  status = GetInputTensor(context, tflite_node, kInputTopWeights, &top_weights);
  if (!status.ok()) return status;
  status = ValidateShape(
      ::litert::ml_drift::ExtractTensorShape(top_weights),
      ::ml_drift::BHWC(1, 1, sequence_size, attr.num_active_experts),
      "top_weights");
  if (!status.ok()) return status;

  const TfLiteTensor* top_indices = nullptr;
  status = GetInputTensor(context, tflite_node, kInputTopIndices, &top_indices);
  if (!status.ok()) return status;
  if (top_indices->type != kTfLiteInt32) {
    return absl::InvalidArgumentError("moe expects int32 top_indices.");
  }
  status = ValidateShape(
      ::litert::ml_drift::ExtractTensorShape(top_indices),
      ::ml_drift::BHWC(1, 1, sequence_size, attr.num_active_experts),
      "top_indices");
  if (!status.ok()) return status;

  if (attr.weight_type == MoeExpertsAttributes::WeightType::kFp32) {
    const TfLiteTensor* gate_weight = nullptr;
    const TfLiteTensor* ff1_weight = nullptr;
    const TfLiteTensor* linear_weight = nullptr;
    const TfLiteTensor* per_expert_scale = nullptr;
    status = GetInputTensor(context, tflite_node, kInputFp32GateWeight,
                            &gate_weight);
    if (!status.ok()) return status;
    status =
        GetInputTensor(context, tflite_node, kInputFp32Ff1Weight, &ff1_weight);
    if (!status.ok()) return status;
    status = GetInputTensor(context, tflite_node, kInputFp32LinearWeight,
                            &linear_weight);
    if (!status.ok()) return status;
    status = GetInputTensor(context, tflite_node, kInputFp32PerExpertScale,
                            &per_expert_scale);
    if (!status.ok()) return status;

    if (!tflite::IsConstantTensor(gate_weight) ||
        !tflite::IsConstantTensor(ff1_weight) ||
        !tflite::IsConstantTensor(linear_weight) ||
        !tflite::IsConstantTensor(per_expert_scale)) {
      return absl::InvalidArgumentError(
          "moe v1 expects constant weights and scales.");
    }
    status =
        ValidateExpertWeight(gate_weight, attr.num_experts, attr.hidden_dim,
                             attr.model_dim, "ff_gate_weight");
    if (!status.ok()) return status;
    status = ValidateExpertWeight(ff1_weight, attr.num_experts, attr.hidden_dim,
                                  attr.model_dim, "ff1_weight");
    if (!status.ok()) return status;
    status =
        ValidateExpertWeight(linear_weight, attr.num_experts, attr.model_dim,
                             attr.hidden_dim, "linear_weight");
    if (!status.ok()) return status;
    status =
        ValidateScale(per_expert_scale, attr.num_experts, "per_expert_scale");
    if (!status.ok()) return status;
  } else {
    const int weight_indices[] = {kInputInt8GateWeight, kInputInt8Ff1Weight,
                                  kInputInt8LinearWeight};
    absl::string_view weight_names[] = {"ff_gate_weight", "ff1_weight",
                                        "linear_weight"};
    const bool allow_fractional_zp =
        attr.weight_type == MoeExpertsAttributes::WeightType::kInt2;
    std::optional<float> expected_zp;
    for (int i = 0; i < 3; ++i) {
      const TfLiteTensor* weight = nullptr;
      status = GetInputTensor(context, tflite_node, weight_indices[i], &weight);
      if (!status.ok()) return status;
      if (!tflite::IsConstantTensor(weight)) {
        return absl::InvalidArgumentError(
            "moe v1 expects constant quantized weights.");
      }
      const TfLiteType expected_type =
          attr.weight_type == MoeExpertsAttributes::WeightType::kInt2
              ? kTfLiteInt2
          : attr.weight_type == MoeExpertsAttributes::WeightType::kInt4
              ? kTfLiteInt4
              : kTfLiteInt8;
      const char* type_name =
          attr.weight_type == MoeExpertsAttributes::WeightType::kInt2 ? "int2"
          : attr.weight_type == MoeExpertsAttributes::WeightType::kInt4
              ? "int4"
              : "int8";
      if (weight->type != expected_type) {
        return absl::InvalidArgumentError(
            absl::StrCat("moe expects ", type_name, " ", weight_names[i], "."));
      }
      absl::StatusOr<float> zp = ReadAndValidateWeightZeroPoint(
          context->tensors, context->tensors_size, weight, weight_names[i],
          allow_fractional_zp);
      if (!zp.ok()) return zp.status();
      if (!expected_zp.has_value()) {
        expected_zp = *zp;
      } else if (*expected_zp != *zp) {
        return absl::InvalidArgumentError(
            "moe expects matching weight zero points across gate, ff1, and "
            "linear weights.");
      }
    }
    const TfLiteTensor* gate_weight = nullptr;
    const TfLiteTensor* ff1_weight = nullptr;
    const TfLiteTensor* linear_weight = nullptr;
    status = GetInputTensor(context, tflite_node, kInputInt8GateWeight,
                            &gate_weight);
    if (!status.ok()) return status;
    status =
        GetInputTensor(context, tflite_node, kInputInt8Ff1Weight, &ff1_weight);
    if (!status.ok()) return status;
    status = GetInputTensor(context, tflite_node, kInputInt8LinearWeight,
                            &linear_weight);
    if (!status.ok()) return status;

    status =
        ValidateExpertWeight(gate_weight, attr.num_experts, attr.hidden_dim,
                             attr.model_dim, "ff_gate_weight");
    if (!status.ok()) return status;
    status = ValidateExpertWeight(ff1_weight, attr.num_experts, attr.hidden_dim,
                                  attr.model_dim, "ff1_weight");
    if (!status.ok()) return status;
    status =
        ValidateExpertWeight(linear_weight, attr.num_experts, attr.model_dim,
                             attr.hidden_dim, "linear_weight");
    if (!status.ok()) return status;

    const TfLiteTensor* gate_scale = nullptr;
    const TfLiteTensor* ff1_scale = nullptr;
    const TfLiteTensor* linear_scale = nullptr;
    const TfLiteTensor* per_expert_scale = nullptr;
    status =
        GetInputTensor(context, tflite_node, kInputInt8GateScale, &gate_scale);
    if (!status.ok()) return status;
    status =
        GetInputTensor(context, tflite_node, kInputInt8Ff1Scale, &ff1_scale);
    if (!status.ok()) return status;
    status = GetInputTensor(context, tflite_node, kInputInt8LinearScale,
                            &linear_scale);
    if (!status.ok()) return status;
    status = GetInputTensor(context, tflite_node, kInputInt8PerExpertScale,
                            &per_expert_scale);
    if (!status.ok()) return status;

    if (!tflite::IsConstantTensor(gate_scale) ||
        !tflite::IsConstantTensor(ff1_scale) ||
        !tflite::IsConstantTensor(linear_scale) ||
        !tflite::IsConstantTensor(per_expert_scale)) {
      return absl::InvalidArgumentError("moe v1 expects constant int8 scales.");
    }
    status = ValidateExpertScale(gate_scale, attr.num_experts, attr.hidden_dim,
                                 attr.model_dim, "ff_gate_scale");
    if (!status.ok()) return status;
    status = ValidateExpertScale(ff1_scale, attr.num_experts, attr.hidden_dim,
                                 attr.model_dim, "ff1_scale");
    if (!status.ok()) return status;
    status = ValidateExpertScale(linear_scale, attr.num_experts, attr.model_dim,
                                 attr.hidden_dim, "linear_scale");
    if (!status.ok()) return status;
    status =
        ValidateScale(per_expert_scale, attr.num_experts, "per_expert_scale");
    if (!status.ok()) return status;
  }

  if (q2_idx >= 0) {
    const TfLiteTensor* q2 = nullptr;
    status = GetInputTensor(context, tflite_node, q2_idx, &q2);
    if (!status.ok()) return status;
    if (!tflite::IsConstantTensor(q2) || q2->data.raw_const == nullptr ||
        (q2->type != kTfLiteFloat32 && q2->type != kTfLiteFloat16) ||
        q2->dims == nullptr || q2->dims->size != 2 ||
        q2->dims->data[0] != q2->dims->data[1] || q2->dims->data[0] <= 0 ||
        attr.hidden_dim % q2->dims->data[0] != 0) {
      return absl::InvalidArgumentError(
          "moe expects constant fp32/fp16 [d, d] hidden_rot_q2 dividing "
          "hidden_dim.");
    }
    const int d = q2->dims->data[0];
    const uint64_t q2_elem_size =
        q2->type == kTfLiteFloat32 ? sizeof(float) : sizeof(uint16_t);
    const uint64_t d_u64 = static_cast<uint64_t>(d);
    if (d_u64 > std::numeric_limits<uint64_t>::max() / d_u64 ||
        d_u64 * d_u64 > std::numeric_limits<uint64_t>::max() / q2_elem_size ||
        static_cast<uint64_t>(q2->bytes) != d_u64 * d_u64 * q2_elem_size) {
      return absl::InvalidArgumentError(
          "moe hidden_rot_q2 byte size does not match [d, d] shape.");
    }
    if (q1_idx >= 0) {
      const TfLiteTensor* q1 = nullptr;
      status = GetInputTensor(context, tflite_node, q1_idx, &q1);
      if (!status.ok()) return status;
      const int expected_m = attr.hidden_dim / d;
      if (!tflite::IsConstantTensor(q1) || q1->data.raw_const == nullptr ||
          (q1->type != kTfLiteFloat32 && q1->type != kTfLiteFloat16) ||
          q1->dims == nullptr || q1->dims->size != 2 ||
          q1->dims->data[0] != expected_m || q1->dims->data[1] != expected_m) {
        return absl::InvalidArgumentError(
            "moe expects constant fp32/fp16 [m, m] hidden_rot_q1 with "
            "m * d == hidden_dim.");
      }
      const uint64_t q1_elem_size =
          q1->type == kTfLiteFloat32 ? sizeof(float) : sizeof(uint16_t);
      const uint64_t m_u64 = static_cast<uint64_t>(expected_m);
      if (m_u64 > std::numeric_limits<uint64_t>::max() / m_u64 ||
          m_u64 * m_u64 > std::numeric_limits<uint64_t>::max() / q1_elem_size ||
          static_cast<uint64_t>(q1->bytes) != m_u64 * m_u64 * q1_elem_size) {
        return absl::InvalidArgumentError(
            "moe hidden_rot_q1 byte size does not match [m, m] shape.");
      }
    }
  }

  return absl::OkStatus();
}

bool IsNonSharedFloatWeightOrScaleInput(
    MoeExpertsAttributes::WeightType weight_type, int input_index) {
  if (weight_type == MoeExpertsAttributes::WeightType::kFp32) {
    return input_index == kInputFp32GateWeight ||
           input_index == kInputFp32Ff1Weight ||
           input_index == kInputFp32LinearWeight ||
           input_index == kInputFp32PerExpertScale;
  }
  return input_index == kInputInt8PerExpertScale;
}

// Reads only tensor id and logical OHWI shape (`res.data` stays empty). Used
// when the block-scale tensor is shared via SharedMemoryManager: its GPU buffer
// is passed as a shared IR tensor input (inputs 4/6/8) to
// CreateMoeExpertsFromIrOp, avoiding duplicating float32 scale bytes in op
// attributes while still providing `res.shape` to BuildExpertWeights.
MoeScaleTensor ReadScaleTensorShapeOnly(const TfLiteContext& context,
                                        const TfLiteNode& tflite_node,
                                        int index) {
  const TfLiteTensor* t = &context.tensors[tflite_node.inputs->data[index]];
  auto shape = ::litert::ml_drift::ExtractTensorShape(t);
  MoeScaleTensor res;
  res.id = tflite_node.inputs->data[index];
  res.shape = ::ml_drift::OHWI(shape.b, shape.h, shape.w, shape.c);
  return res;
}

MoeScaleTensor ReadScaleTensor(const TfLiteContext& context,
                               const TfLiteNode& tflite_node, int index) {
  MoeScaleTensor res = ReadScaleTensorShapeOnly(context, tflite_node, index);
  const TfLiteTensor* t = &context.tensors[tflite_node.inputs->data[index]];
  res.data.resize(res.shape.DimensionsProduct());
  ::litert::ml_drift::ir::CopyFloat32Data(t, res.data.data());
  return res;
}

bool IsSharedIrTensor(
    const ::ml_drift::ir::IrModel& ir_model,
    const absl::flat_hash_map<int, ::ml_drift::ir::IrTensorId>& tensor_map,
    const TfLiteNode& tflite_node, int input_index) {
  const int tfl_id = tflite_node.inputs->data[input_index];
  if (tfl_id == kTfLiteOptionalTensor) return false;
  auto it = tensor_map.find(tfl_id);
  if (it == tensor_map.end()) return false;
  const ::ml_drift::ir::IrTensor* t = ir_model.tensor(it->second);
  return t != nullptr && t->buffer_source.is_shared;
}

void MoeExpertsConvert(
    const TfLiteContext& context, const TfLiteNode& tflite_node,
    const TfLiteRegistration& registration,
    absl::flat_hash_map<int, ::ml_drift::ir::IrTensorId>& tensor_map,
    const IrModelBuilderOptions& /*options*/,
    ::ml_drift::ir::IrModel& ir_model) {
  ::ml_drift::ir::IrOp* op = ir_model.add_op();
  op->name = "moe_experts";

  absl::StatusOr<MoeExpertsAttributes> attr =
      ReadAttributesOrInfer(&context, &tflite_node, &registration);
  bool share_block_scales = false;
  if (attr.ok()) {
    if (attr->weight_type == MoeExpertsAttributes::WeightType::kInt8 ||
        attr->weight_type == MoeExpertsAttributes::WeightType::kInt4 ||
        attr->weight_type == MoeExpertsAttributes::WeightType::kInt2) {
      if (attr->weight_type == MoeExpertsAttributes::WeightType::kInt2) {
        const TfLiteTensor* gate_weight = nullptr;
        if (GetInputTensor(&context, &tflite_node, kInputInt8GateWeight,
                           &gate_weight)
                .ok()) {
          absl::StatusOr<float> zp = ReadAndValidateWeightZeroPoint(
              context.tensors, context.tensors_size, gate_weight,
              "ff_gate_weight", /*allow_fractional=*/true);
          if (zp.ok()) {
            attr->weight_zero_point = *zp;
          }
        }
      }
      share_block_scales = IsSharedIrTensor(ir_model, tensor_map, tflite_node,
                                            kInputInt8GateScale) &&
                           IsSharedIrTensor(ir_model, tensor_map, tflite_node,
                                            kInputInt8Ff1Scale) &&
                           IsSharedIrTensor(ir_model, tensor_map, tflite_node,
                                            kInputInt8LinearScale);
      if (share_block_scales) {
        attr->ff_gate_scale =
            ReadScaleTensorShapeOnly(context, tflite_node, kInputInt8GateScale);
        attr->ff1_scale =
            ReadScaleTensorShapeOnly(context, tflite_node, kInputInt8Ff1Scale);
        attr->linear_scale = ReadScaleTensorShapeOnly(context, tflite_node,
                                                      kInputInt8LinearScale);
      } else {
        attr->ff_gate_scale =
            ReadScaleTensor(context, tflite_node, kInputInt8GateScale);
        attr->ff1_scale =
            ReadScaleTensor(context, tflite_node, kInputInt8Ff1Scale);
        attr->linear_scale =
            ReadScaleTensor(context, tflite_node, kInputInt8LinearScale);
      }
    }
    auto read_rot_tensor = [&](int index) -> MoeScaleTensor {
      const TfLiteTensor* t = &context.tensors[tflite_node.inputs->data[index]];
      const int d = t->dims->data[0];
      MoeScaleTensor res;
      res.shape = ::ml_drift::OHWI(d, 1, 1, d);
      res.data.resize(res.shape.DimensionsProduct());
      ::litert::ml_drift::ir::CopyFloat32Data(t, res.data.data());
      return res;
    };
    if (attr->hidden_rot_q2_input_index >= 0) {
      attr->hidden_rot_q2 = read_rot_tensor(attr->hidden_rot_q2_input_index);
    }
    if (attr->hidden_rot_q1_input_index >= 0) {
      attr->hidden_rot_q1 = read_rot_tensor(attr->hidden_rot_q1_input_index);
    }
    op->attr = *attr;
  }

  for (int i = 0; i < tflite_node.inputs->size; ++i) {
    if (attr.ok() && (i == attr->hidden_rot_q2_input_index ||
                      i == attr->hidden_rot_q1_input_index)) {
      continue;
    }
    if (attr.ok() && !share_block_scales &&
        (attr->weight_type == MoeExpertsAttributes::WeightType::kInt8 ||
         attr->weight_type == MoeExpertsAttributes::WeightType::kInt4 ||
         attr->weight_type == MoeExpertsAttributes::WeightType::kInt2)) {
      if (i == kInputInt8GateScale || i == kInputInt8Ff1Scale ||
          i == kInputInt8LinearScale) {
        continue;
      }
    }
    const int tflite_tensor_id = tflite_node.inputs->data[i];
    if (tflite_tensor_id == kTfLiteOptionalTensor) {
      continue;
    }
    const TfLiteTensor& tfl_tensor = context.tensors[tflite_tensor_id];
    if (attr.ok() && IsNonSharedFloatWeightOrScaleInput(attr->weight_type, i) &&
        tflite::IsConstantTensor(&tfl_tensor) &&
        tfl_tensor.data.raw != nullptr) {
      const ::ml_drift::ir::IrTensor* const_tensor =
          AddConstInput(context, tflite_tensor_id, ir_model,
                        SizedLayout{.layout_1d = ::ml_drift::Layout::kScalar});
      ir_model.AddConsumer(const_tensor->id, op->id);
    } else {
      ir_model.AddConsumer(tensor_map[tflite_tensor_id], op->id);
    }
  }

  for (int i = 0; i < tflite_node.outputs->size; ++i) {
    int tflite_tensor_id = tflite_node.outputs->data[i];
    if (tflite_tensor_id != kTfLiteOptionalTensor) {
      ir_model.SetProducer(tensor_map[tflite_tensor_id], op->id);
    }
  }
}

}  // namespace

CustomIrOpParser GetMoeExpertsParser() {
  return {
      .is_supported = MoeExpertsIsSupported,
      .convert = MoeExpertsConvert,
  };
}

}  // namespace litert::ml_drift::ir
