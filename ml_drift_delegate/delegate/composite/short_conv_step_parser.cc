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

#include "ml_drift_delegate/delegate/composite/short_conv_step_parser.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift_delegate/tflite/object_reader.h"
#include "ml_drift_delegate/tflite/operation_parser.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {

ShortConvStepAttributes ParseShortConvStepAttributes(
    const TfLiteNode& tflite_node) {
  ShortConvStepAttributes attr;
  const uint8_t* buffer_t = nullptr;
  size_t length = 0;
  if (tflite_node.custom_initial_data &&
      tflite_node.custom_initial_data_size > 0) {
    buffer_t =
        reinterpret_cast<const uint8_t*>(tflite_node.custom_initial_data);
    length = tflite_node.custom_initial_data_size;
  } else if (tflite_node.builtin_data) {
    const auto* composite_params =
        static_cast<const TfLiteStablehloCompositeParams*>(
            tflite_node.builtin_data);
    if (composite_params && composite_params->attributes &&
        composite_params->attributes_size > 0) {
      buffer_t = reinterpret_cast<const uint8_t*>(composite_params->attributes);
      length = composite_params->attributes_size;
    }
  }
  if (buffer_t && length > 0) {
    const flexbuffers::Map flexbuffer_map =
        flexbuffers::GetRoot(buffer_t, length).AsMap();
    if (!flexbuffer_map["conv_L_cache"].IsNull()) {
      attr.conv_L_cache = flexbuffer_map["conv_L_cache"].AsInt32();
    }
    if (!flexbuffer_map["is_gated"].IsNull()) {
      attr.is_gated = flexbuffer_map["is_gated"].AsBool();
    }
    if (!flexbuffer_map["use_silu"].IsNull()) {
      attr.use_silu = flexbuffer_map["use_silu"].AsBool();
    }
    if (!flexbuffer_map["channels_last"].IsNull()) {
      attr.channels_last = flexbuffer_map["channels_last"].AsBool();
    }
    if (!flexbuffer_map["num_heads"].IsNull()) {
      attr.num_heads = flexbuffer_map["num_heads"].AsInt32();
    }
    if (!flexbuffer_map["residual_scale"].IsNull()) {
      attr.residual_scale = flexbuffer_map["residual_scale"].AsFloat();
    }
  }
  return attr;
}

namespace {

// Returns the tensor at `indices->data[index]`, verifying pointers and bounds.
absl::StatusOr<const TfLiteTensor*> GetTensor(const TfLiteContext* context,
                                              const TfLiteIntArray* indices,
                                              int index,
                                              absl::string_view name) {
  if (context == nullptr || context->tensors == nullptr || indices == nullptr ||
      index < 0 || index >= indices->size) {
    return absl::InvalidArgumentError(
        absl::StrCat("ShortConvStep is missing ", name, "."));
  }
  const int tensor_index = indices->data[index];
  if (tensor_index < 0 ||
      static_cast<size_t>(tensor_index) >= context->tensors_size) {
    return absl::InvalidArgumentError(
        absl::StrCat("ShortConvStep has out-of-range ", name, " index."));
  }
  const TfLiteTensor* tensor = &context->tensors[tensor_index];
  if (tensor->dims == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat("ShortConvStep requires a static ", name, " shape."));
  }
  return tensor;
}

// Returns the dims of `tensor`, or an error naming `name` if it has none.
absl::StatusOr<const TfLiteIntArray*> GetDims(const TfLiteContext* context,
                                              const TfLiteIntArray* indices,
                                              int index,
                                              absl::string_view name) {
  ABSL_ASSIGN_OR_RETURN(const TfLiteTensor* tensor,
                        GetTensor(context, indices, index, name));
  return tensor->dims;
}

bool IsFloatType(TfLiteType type) {
  return type == kTfLiteFloat32 || type == kTfLiteFloat16;
}

bool IsSingleElementInt32(const TfLiteTensor& tensor) {
  if (tensor.type != kTfLiteInt32 || tensor.dims == nullptr) {
    return false;
  }
  int64_t num_elements = 1;
  for (int i = 0; i < tensor.dims->size; ++i) {
    if (tensor.dims->data[i] != 1) {
      return false;
    }
    num_elements *= tensor.dims->data[i];
  }
  return num_elements == 1;
}

bool IsValidConvBiasShape(const TfLiteIntArray& dims, int hidden_size) {
  if (dims.size == 0 || dims.data[dims.size - 1] != hidden_size) {
    return false;
  }
  for (int i = 0; i < dims.size - 1; ++i) {
    if (dims.data[i] != 1) {
      return false;
    }
  }
  return true;
}

std::string DimsToString(const TfLiteIntArray& dims) {
  std::string s = "[";
  for (int i = 0; i < dims.size; ++i) {
    absl::StrAppend(&s, i > 0 ? ", " : "", dims.data[i]);
  }
  return s + "]";
}

}  // namespace

absl::Status ValidateShortConvLCache(int conv_l_cache) {
  if (conv_l_cache < kMinShortConvLCache ||
      conv_l_cache > kMaxShortConvLCache) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ShortConvStep supports conv_L_cache in [", kMinShortConvLCache, ", ",
        kMaxShortConvLCache, "], but got ", conv_l_cache));
  }
  return absl::OkStatus();
}

absl::Status CheckShortConvStepSupported(const TfLiteContext* context,
                                         const TfLiteNode* tflite_node) {
  if (context == nullptr || context->tensors == nullptr ||
      tflite_node == nullptr || tflite_node->inputs == nullptr ||
      tflite_node->outputs == nullptr) {
    return absl::InvalidArgumentError(
        "ShortConvStep received null context or node tensors.");
  }
  if (tflite_node->inputs->size < 3 || tflite_node->inputs->size > 5) {
    return absl::InvalidArgumentError(
        absl::StrCat("ShortConvStep expects 3 to 5 inputs, but got ",
                     tflite_node->inputs->size));
  }
  if (tflite_node->outputs->size != 2) {
    return absl::InvalidArgumentError(
        absl::StrCat("ShortConvStep expects 2 outputs, but got ",
                     tflite_node->outputs->size));
  }
  const ShortConvStepAttributes attr =
      ParseShortConvStepAttributes(*tflite_node);
  ABSL_RETURN_IF_ERROR(ValidateShortConvLCache(attr.conv_L_cache));
  if (!std::isfinite(attr.residual_scale)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ShortConvStep residual_scale must be finite, got ",
        attr.residual_scale));
  }
  if (!attr.channels_last) {
    return absl::UnimplementedError(
        "ShortConvStep supports only channels-last conv_state and "
        "conv_weight (channels_last = false).");
  }

  // conv_state is [1, L - 1, H] and conv_weight [1, L, H]; H comes from the
  // state so that in_proj may be wider than the output.
  const int taps = attr.conv_L_cache;
  ABSL_ASSIGN_OR_RETURN(const TfLiteIntArray* in_proj,
                        GetDims(context, tflite_node->inputs, 0, "in_proj"));
  ABSL_ASSIGN_OR_RETURN(const TfLiteIntArray* state,
                        GetDims(context, tflite_node->inputs, 1, "conv_state"));
  ABSL_ASSIGN_OR_RETURN(
      const TfLiteIntArray* weight,
      GetDims(context, tflite_node->inputs, 2, "conv_weight"));
  if (state->size != 3 || state->data[0] != 1 || state->data[1] != taps - 1 ||
      state->data[2] <= 0) {
    return absl::UnimplementedError(absl::StrCat(
        "ShortConvStep supports only a channels-last conv_state [1, ", taps - 1,
        ", H], but got ", DimsToString(*state)));
  }
  const int hidden_size = state->data[2];
  if (weight->size != 3 || weight->data[0] != 1 || weight->data[1] != taps ||
      weight->data[2] != hidden_size) {
    return absl::UnimplementedError(absl::StrCat(
        "ShortConvStep supports only a channels-last conv_weight [1, ", taps,
        ", ", hidden_size, "], but got ", DimsToString(*weight)));
  }
  const int expected_in_channels =
      attr.is_gated ? (3 * hidden_size) : hidden_size;
  if (in_proj->size != 3 || in_proj->data[0] != 1 || in_proj->data[1] <= 0 ||
      in_proj->data[2] != expected_in_channels) {
    return absl::UnimplementedError(absl::StrCat(
        "ShortConvStep expects in_proj [1, T, ", expected_in_channels,
        "] with T > 0, but got ", DimsToString(*in_proj)));
  }
  const int seq_len = in_proj->data[1];
  ABSL_ASSIGN_OR_RETURN(const TfLiteIntArray* out,
                        GetDims(context, tflite_node->outputs, 0, "output"));
  if (out->size != 3 || out->data[0] != 1 || out->data[1] != seq_len ||
      out->data[2] != hidden_size) {
    return absl::UnimplementedError(absl::StrCat(
        "ShortConvStep expects output [1, ", seq_len, ", ", hidden_size,
        "], but got ", DimsToString(*out)));
  }
  ABSL_ASSIGN_OR_RETURN(
      const TfLiteIntArray* next_state,
      GetDims(context, tflite_node->outputs, 1, "next_state"));
  if (next_state->size != 3 || next_state->data[0] != 1 ||
      next_state->data[1] != taps - 1 || next_state->data[2] != hidden_size) {
    return absl::UnimplementedError(absl::StrCat(
        "ShortConvStep expects next_state [1, ", taps - 1, ", ", hidden_size,
        "], but got ", DimsToString(*next_state)));
  }
  if (attr.num_heads < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "ShortConvStep num_heads must be >= 0, got ", attr.num_heads));
  }
  if (attr.num_heads > 0) {
    if (attr.is_gated) {
      return absl::UnimplementedError(
          "ShortConvStep with dynamic num_heads does not support is_gated.");
    }
    if (taps != 4) {
      return absl::UnimplementedError(absl::StrCat(
          "ShortConvStep with dynamic num_heads requires conv_L_cache == 4, "
          "got ",
          taps));
    }
    if (hidden_size % attr.num_heads != 0 ||
        (hidden_size / attr.num_heads) % 4 != 0) {
      return absl::UnimplementedError(absl::StrCat(
          "ShortConvStep with dynamic num_heads requires head_dim divisible by "
          "4, got hidden_size=",
          hidden_size, " num_heads=", attr.num_heads));
    }
    if (tflite_node->inputs->size < 4 || tflite_node->inputs->size > 5) {
      return absl::InvalidArgumentError(absl::StrCat(
          "ShortConvStep with dynamic num_heads expects 4 or 5 inputs, got ",
          tflite_node->inputs->size));
    }
    ABSL_ASSIGN_OR_RETURN(
        const TfLiteTensor* dyn_w_tensor,
        GetTensor(context, tflite_node->inputs, 3, "dyn_weight"));
    const TfLiteIntArray* dyn_w = dyn_w_tensor->dims;
    if (!IsFloatType(dyn_w_tensor->type) || dyn_w->size != 3 ||
        dyn_w->data[0] != 1 || dyn_w->data[1] != seq_len ||
        dyn_w->data[2] != attr.num_heads * taps) {
      return absl::UnimplementedError(absl::StrCat(
          "ShortConvStep expects float dyn_weight [1, ", seq_len, ", ",
          attr.num_heads * taps, "], but got ", DimsToString(*dyn_w)));
    }
    if (tflite_node->inputs->size == 5) {
      ABSL_ASSIGN_OR_RETURN(
          const TfLiteTensor* valid_tensor,
          GetTensor(context, tflite_node->inputs, 4, "num_valid_tokens"));
      if (!IsSingleElementInt32(*valid_tensor)) {
        return absl::UnimplementedError(
            "ShortConvStep with dynamic num_heads expects 5th input "
            "num_valid_tokens to be a single-element int32 tensor.");
      }
    }
  } else {
    bool has_bias = false;
    bool has_num_valid = false;
    for (int i = 3; i < tflite_node->inputs->size; ++i) {
      ABSL_ASSIGN_OR_RETURN(
          const TfLiteTensor* extra,
          GetTensor(context, tflite_node->inputs, i, "optional_input"));
      if (IsSingleElementInt32(*extra)) {
        if (has_num_valid) {
          return absl::InvalidArgumentError(
              "ShortConvStep received duplicate num_valid_tokens input.");
        }
        has_num_valid = true;
      } else if (IsFloatType(extra->type) &&
                 IsValidConvBiasShape(*extra->dims, hidden_size)) {
        if (has_bias) {
          return absl::InvalidArgumentError(
              "ShortConvStep received duplicate conv_bias input.");
        }
        has_bias = true;
      } else {
        return absl::UnimplementedError(absl::StrCat(
            "ShortConvStep optional input ", i, " has unsupported shape ",
            DimsToString(*extra->dims)));
      }
    }
  }
  return absl::OkStatus();
}

absl::Status ShortConvStepOperationParser::IsSupported(
    const TfLiteContext* context, const TfLiteNode* tflite_node,
    const TfLiteRegistration*) {
  ABSL_RETURN_IF_ERROR(CheckShortConvStepSupported(context, tflite_node));
  for (int i = 0; i < tflite_node->inputs->size; ++i) {
    ABSL_RETURN_IF_ERROR(
        PreCheckRuntimeOrConstantInput(context, tflite_node, i));
  }
  ABSL_RETURN_IF_ERROR(PreCheckOutputs(context, tflite_node));
  return absl::OkStatus();
}

void ShortConvStepOperationParser::Parse(const TfLiteNode* tflite_node,
                                         const TfLiteRegistration*,
                                         ::ml_drift::GraphFloat32* graph,
                                         ObjectReader* reader) {
  auto* node = graph->NewNode();
  node->operation.type = kShortConvStepType;
  for (int i = 0; i < tflite_node->inputs->size; ++i) {
    // Input 1 (conv_state) is not added to the GPU node; the kernel reads and
    // updates output 1 (next_state) in-place on GPU, matching
    // odml.cache_update.
    if (i == 1) continue;
    if (reader->IsConstantTensor(i)) {
      const ::ml_drift::Value* input = reader->AddConstInput(i, /*layout=*/{});
      graph->AddConsumer(node->id, input->id);
    } else {
      reader->AddInput(node, i);
    }
  }
  reader->AddOutputs(node);
  node->operation.attributes = ParseShortConvStepAttributes(*tflite_node);
}

}  // namespace litert::ml_drift
