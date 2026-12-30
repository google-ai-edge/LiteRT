// Copyright 2025 Google LLC.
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

#include "litert/runtime/magic_number_utils.h"

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "flatbuffers/vector.h"  // from @flatbuffers
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/environment.h"
#include "litert/core/model/model.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/runtime/model_buffer_writes.h"
#include "tflite/converter/schema/schema_generated.h"
#include "tflite/model_builder.h"

namespace litert::internal {
namespace {

// Composite ops which may include magic numbers in the composite attributes.
constexpr absl::string_view kCompositeOpsWhichMayHaveMagicNumbers[] = {
    "odml.cache_update",
};

const LiteRtSignatureT* GetSignature(const LiteRtModelT& model,
                                     absl::string_view signature_key) {
  for (const auto* signature : model.Signatures()) {
    if (signature->Key() == signature_key) {
      return signature;
    }
  }
  return nullptr;
}

int GetSubgraphIndex(const LiteRtModelT& model,
                     const LiteRtSubgraphT& subgraph) {
  int index = 0;
  for (const auto* s : model.Subgraphs()) {
    if (s == &subgraph) {
      return index;
    }
    ++index;
  }
  return -1;
}

// Returns the index of the input parameter in a given op which may contain
// magic numbers, e.g. shape in Reshape op, or limit in Range op, or -1 if op
// doesn't have a such input parameter.
int GetInputIndexOfMagicNumber(const LiteRtOpT& op) {
  switch (op.OpCode()) {
    case kLiteRtOpCodeTflFill:  // 1st input is the dim parameter.
      return 0;
    case kLiteRtOpCodeTflReshape:      // 2nd input is the shape parameter.
    case kLiteRtOpCodeTflBroadcastTo:  // 2nd input is the shape parameter.
    case kLiteRtOpCodeTflRange:        // 2nd input is the limit parameter.
      return 1;
    case kLiteRtOpCodeTflSlice:  // 3rd input is the size parameter.
      return 2;
    default:
      return -1;
  }
}

// Logs debug info about the model and magic number configs which is only called
// when magic number configs are set.
void LogDebugInfo(
    const LiteRtModelT& model,
    const LiteRtMagicNumberConfigs& magic_number_configs,
    const LiteRtMagicNumberVerifications* magic_number_verifications) {
  LITERT_LOG(LITERT_INFO, "Loaded: num_subgraphs=%d, num_signatures=%d",
             model.NumSubgraphs(), model.Signatures().size());
  for (const auto* signature : model.Signatures()) {
    const auto& subgraph = signature->GetSubgraph();
    LITERT_LOG(LITERT_INFO,
               "  signature=%s, subgraph_index=%d, num_tensors=%d, "
               "num_inputs=%d, num_outputs=%d, num_ops=%d",
               signature->Key().data(), GetSubgraphIndex(model, subgraph),
               subgraph.Tensors().size(), subgraph.NumInputs(),
               subgraph.NumOutputs(), subgraph.Ops().size());
  }

  LITERT_LOG(LITERT_INFO, "Magic number configs: num_configs=%" PRId64,
             magic_number_configs.num_configs);
  for (int i = 0; i < magic_number_configs.num_configs; ++i) {
    const auto& config = magic_number_configs.configs[i];
    LITERT_LOG(LITERT_INFO,
               "  config[%d]: magic_number=%" PRId64 ", target_number=%" PRId64
               ", signature_prefix=%s",
               i, config.magic_number, config.target_number,
               config.signature_prefix ? config.signature_prefix : "null");
  }

  if (magic_number_verifications != nullptr) {
    LITERT_LOG(LITERT_INFO,
               "Magic number verifications: num_verifications=%" PRId64,
               magic_number_verifications->num_verifications);
    for (int i = 0; i < magic_number_verifications->num_verifications; ++i) {
      const auto& verification = magic_number_verifications->verifications[i];
      LITERT_LOG(LITERT_INFO,
                 "  verification[%d]: signature=%s, test_signature=%s", i,
                 verification.signature, verification.test_signature);
    }
  }
}

// Returns the factor of magic_number that divides value, or 0 if no such
// factor exists.
int64_t GetMagicNumberFactor(int64_t value, int64_t magic_number) {
  int64_t factor = value / magic_number;
  return factor * magic_number == value ? factor : 0;
}

Expected<size_t> ElementByteSize(LiteRtElementType element_type) {
  switch (element_type) {
    case kLiteRtElementTypeBool:
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
    case kLiteRtElementTypeFloat8E4M3FN:
    case kLiteRtElementTypeFloat8E5M2:
      return 1;
    case kLiteRtElementTypeInt16:
    case kLiteRtElementTypeUInt16:
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeBFloat16:
      return 2;
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeUInt32:
    case kLiteRtElementTypeFloat32:
      return 4;
    case kLiteRtElementTypeInt64:
    case kLiteRtElementTypeUInt64:
    case kLiteRtElementTypeFloat64:
    case kLiteRtElementTypeComplex64:
      return 8;
    case kLiteRtElementTypeComplex128:
      return 16;
    default:
      return Unexpected(kLiteRtStatusErrorUnsupported,
                        "Unsupported element type for magic-number constant "
                        "buffer resize");
  }
}

Expected<size_t> TensorByteSize(const LiteRtRankedTensorType& tensor_type) {
  const auto& layout = tensor_type.layout;
  size_t num_elements = 1;
  for (int i = 0; i < layout.rank; ++i) {
    if (layout.dimensions[i] < 0) {
      return Unexpected(kLiteRtStatusErrorUnsupported,
                        "Dynamic dimension in magic-number constant buffer");
    }
    const size_t dim = static_cast<size_t>(layout.dimensions[i]);
    if (dim != 0 && num_elements > std::numeric_limits<size_t>::max() / dim) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Constant tensor byte size overflow");
    }
    num_elements *= dim;
  }

  switch (tensor_type.element_type) {
    case kLiteRtElementTypeInt2:
      return (num_elements + 3) / 4;
    case kLiteRtElementTypeInt4:
    case kLiteRtElementTypeUInt4:
      return (num_elements + 1) / 2;
    default: {
      LITERT_ASSIGN_OR_RETURN(size_t element_size,
                              ElementByteSize(tensor_type.element_type));
      if (element_size != 0 &&
          num_elements > std::numeric_limits<size_t>::max() / element_size) {
        return Unexpected(kLiteRtStatusErrorInvalidArgument,
                          "Constant tensor byte size overflow");
      }
      return num_elements * element_size;
    }
  }
}

Expected<void> ResizeConstantBufferToTensorShape(LiteRtTensorT& tensor) {
  const auto weights = tensor.Weights().Buffer();
  if (weights.Size() == 0) {
    return {};
  }

  LITERT_ASSIGN_OR_RETURN(
      size_t expected_size,
      TensorByteSize(tensor.Type().second.ranked_tensor_type));
  if (weights.Size() == expected_size) {
    return {};
  }
  if (weights.Size() < expected_size) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Magic-number constant buffer is smaller than updated "
                      "tensor shape");
  }

  LITERT_LOG(LITERT_DEBUG,
             "Resize constant buffer of tensor=%d from %zu to %zu bytes after "
             "magic-number shape update",
             tensor.TensorIndex(), weights.Size(), expected_size);
  litert::OwningBufferRef<uint8_t> resized(weights.Data(), expected_size);
  SetWeightsFromOwnedBuffer(tensor.Weights(), std::move(resized));
  return {};
}

// The flatbuffer may be a file view of the model that is read-only until a
// range of it is written to (MakeModelBufferWritable).
Expected<void> MakeWritable(const void* data, size_t size) {
  return MakeModelBufferWritable(data, size);
}

// Returns `value` with the first of `replacements` whose magic number divides
// it applied, or `value` itself if there is none. A replaced value is not
// matched against the other magic numbers again. Fails if the result does not
// fit T. `replacements` must be valid (see ValidateReplacements()).
template <typename T>
Expected<T> TryApplyingReplacements(
    T value, absl::Span<const MagicNumberReplacement> replacements) {
  for (const auto& replacement : replacements) {
    const int64_t factor =
        GetMagicNumberFactor(value, replacement.magic_number);
    if (factor == 0) {
      continue;
    }
    // |factor| < 2^60 as magic numbers are greater than 10, so it can be
    // negated.
    const int64_t limit =
        std::numeric_limits<int64_t>::max() / replacement.target_number;
    if (factor <= limit && factor >= -limit) {
      const int64_t replaced = replacement.target_number * factor;
      if (replaced <= std::numeric_limits<T>::max() &&
          replaced >= std::numeric_limits<T>::min()) {
        return static_cast<T>(replaced);
      }
    }
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Magic number target overflows");
  }
  return value;
}

Expected<void> ValidateReplacements(
    absl::Span<const MagicNumberReplacement> replacements) {
  for (const auto& replacement : replacements) {
    // Magic numbers are primes greater than 10, so that they are not mistaken
    // for ordinary dimensions.
    if (replacement.magic_number <= 10 || replacement.target_number <= 0) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Invalid magic number replacement");
    }
  }
  return {};
}

// Returns the size of the elements of shape parameter `tensor`, or 0 if it is
// not an int32 or int64 tensor. The kernels of the ops listed in
// GetInputIndexOfMagicNumber() only take shape parameters of these two types.
size_t ShapeParamElementSize(const LiteRtTensorT& tensor) {
  if (tensor.Type().first != kLiteRtRankedTensorType) {
    return 0;
  }
  switch (tensor.Type().second.ranked_tensor_type.element_type) {
    case kLiteRtElementTypeInt32:
      return sizeof(int32_t);
    case kLiteRtElementTypeInt64:
      return sizeof(int64_t);
    default:
      return 0;
  }
}

// Returns the new contents recorded in `overrides` for constant
// `tensor_index`, or nullptr.
std::vector<uint8_t>* FindConstantOverride(MagicNumberOverrides& overrides,
                                           int tensor_index) {
  for (auto& [index, bytes] : overrides.constant_overrides) {
    if (index == tensor_index) {
      return &bytes;
    }
  }
  return nullptr;
}

// Magic numbers are either replaced in the model and its flatbuffer
// (Update...), or what that would change is recorded in a MagicNumberOverrides
// and the model is left untouched (Record...).

// Keeps a value from being replaced twice, which would match a target that
// happens to be a multiple of another magic number. Shape parameters can be
// shared by several ops (and, in the flatbuffer, by several tensors), and
// subgraphs by several composite ops and signatures.
//   - Replacing in the model: the addresses of the values replaced so far, in
//     all signatures.
//   - Recording: the shape parameters and decomposition subgraphs seen so far.
using Visited = absl::flat_hash_set<const void*>;

// Replaces the magic numbers in the dimensions of `type`, a copy of the type
// of `tensor`, but for the dimensions of `tensor` that are in `replaced`, if
// given. Returns the number of dimensions updated.
Expected<int> UpdateMagicNumberInTensorType(
    absl::Span<const MagicNumberReplacement> replacements,
    const LiteRtTensorT& tensor, LiteRtRankedTensorType& type,
    const Visited* replaced) {
  const auto& layout = tensor.Type().second.ranked_tensor_type.layout;
  int num_updated = 0;
  for (int i = 0; i < type.layout.rank; ++i) {
    if (replaced != nullptr && replaced->contains(&layout.dimensions[i])) {
      continue;
    }
    LITERT_ASSIGN_OR_RETURN(const int32_t new_dim,
                            TryApplyingReplacements<int32_t>(
                                type.layout.dimensions[i], replacements));
    if (new_dim == type.layout.dimensions[i]) {
      continue;
    }
    LITERT_LOG(LITERT_DEBUG, "Update shape[%d] of tensor=%d from %d to %d", i,
               tensor.TensorIndex(), type.layout.dimensions[i], new_dim);
    type.layout.dimensions[i] = new_dim;
    ++num_updated;
  }
  return num_updated;
}

// Updates the dimensions of a given tensor whose number is a magic number, in
// the model and in the flatbuffer. Returns the number of dimensions updated.
Expected<int> UpdateMagicNumberInDimensions(
    absl::Span<const MagicNumberReplacement> replacements,
    LiteRtTensorT& tensor, const tflite::SubGraph& tfl_subgraph,
    Visited& replaced) {
  if (tensor.Type().first != kLiteRtRankedTensorType) {
    return 0;
  }
  LiteRtRankedTensorType type = tensor.Type().second.ranked_tensor_type;
  LITERT_ASSIGN_OR_RETURN(
      const int num_updated,
      UpdateMagicNumberInTensorType(replacements, tensor, type, &replaced));
  if (num_updated == 0) {
    return 0;
  }

  const auto* tflite_tensor = tfl_subgraph.tensors()->Get(tensor.TensorIndex());
  LITERT_RETURN_IF_ERROR(tflite_tensor != nullptr);
  auto* shape =
      const_cast<::flatbuffers::Vector<int32_t>*>(tflite_tensor->shape());
  LITERT_RETURN_IF_ERROR(
      MakeWritable(shape->data(), shape->size() * sizeof(int32_t)));
  auto& layout = tensor.Type().second.ranked_tensor_type.layout;
  for (int i = 0; i < layout.rank; ++i) {
    if (layout.dimensions[i] != type.layout.dimensions[i]) {
      layout.dimensions[i] = type.layout.dimensions[i];
      shape->Mutate(i, layout.dimensions[i]);
      replaced.insert(&layout.dimensions[i]);
    }
  }
  LITERT_RETURN_IF_ERROR(ResizeConstantBufferToTensorShape(tensor));
  return num_updated;
}

// Records in `overrides` what UpdateMagicNumberInDimensions() would change:
// the new dims of the tensor and, for a constant, its resized contents.
// Returns the number of dimensions updated.
Expected<int> RecordMagicNumberInDimensions(
    absl::Span<const MagicNumberReplacement> replacements,
    const LiteRtTensorT& tensor, MagicNumberOverrides& overrides) {
  if (tensor.Type().first != kLiteRtRankedTensorType) {
    return 0;
  }
  LiteRtRankedTensorType type = tensor.Type().second.ranked_tensor_type;
  LITERT_ASSIGN_OR_RETURN(const int num_updated, UpdateMagicNumberInTensorType(
                                                     replacements, tensor, type,
                                                     /*replaced=*/nullptr));
  if (num_updated == 0) {
    return 0;
  }

  for (int i = 0; i < type.layout.rank; ++i) {
    // A shape with a dynamic dimension cannot be set on a tensor. It is only
    // known once the subgraph is prepared, from its input shapes.
    if (type.layout.dimensions[i] < 0) {
      return 0;
    }
  }

  const int tidx = tensor.TensorIndex();
  const auto weights = tensor.Weights().Buffer();
  if (weights.Size() == 0) {
    // The new contents of a constant whose bytes are in an external buffer
    // that is not loaded cannot be given.
    auto context = tensor.Weights().GetBufferManager()->GetContext(
        tensor.Weights().GetBufferId());
    if (context && context->get().external.has_value()) {
      return Unexpected(kLiteRtStatusErrorUnsupported,
                        "A magic number is used by the shape of a constant "
                        "whose external buffer is not loaded");
    }
  }
  overrides.tensor_dims.emplace_back(
      tidx, std::vector<int>(type.layout.dimensions,
                             type.layout.dimensions + type.layout.rank));
  // Like ResizeConstantBufferToTensorShape(): a constant keeps the leading
  // bytes that fit its new shape.
  if (weights.Size() != 0) {
    LITERT_ASSIGN_OR_RETURN(size_t expected_size, TensorByteSize(type));
    if (weights.Size() < expected_size) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument,
                        "Magic-number constant buffer is smaller than updated "
                        "tensor shape");
    }
    overrides.constant_overrides.emplace_back(
        tidx,
        std::vector<uint8_t>(weights.Data(), weights.Data() + expected_size));
  }
  return num_updated;
}

// A util template to update magic numbers among the elements of a given type
// in [data, data_end). If `replaced` is given, the elements are in the
// flatbuffer and those in `replaced` are skipped.
// Returns the number of elements updated.
template <typename T>
Expected<int> UpdateMagicNumber(
    absl::Span<const MagicNumberReplacement> replacements, LiteRtOpCode op_code,
    unsigned char* data, const unsigned char* data_end, Visited* replaced) {
  int num_updated = 0;
  for (int i = 0; static_cast<size_t>(data_end - data) >= sizeof(T);
       ++i, data += sizeof(T)) {
    if (replaced != nullptr && replaced->contains(data)) {
      continue;
    }
    T value = 0;
    memcpy(&value, data, sizeof(T));
    LITERT_ASSIGN_OR_RETURN(const T new_value,
                            TryApplyingReplacements<T>(value, replacements));
    if (new_value == value) {
      continue;
    }

    LITERT_LOG(LITERT_DEBUG,
               "Update param data[%d] of op=%d from %" PRId64 " to %" PRId64, i,
               op_code, static_cast<int64_t>(value),
               static_cast<int64_t>(new_value));
    if (replaced != nullptr) {
      if (num_updated == 0) {
        LITERT_RETURN_IF_ERROR(MakeWritable(data, data_end - data));
      }
      replaced->insert(data);
    }
    memcpy(data, &new_value, sizeof(T));
    ++num_updated;
  }
  return num_updated;
}

// Records in `overrides` what UpdateMagicNumberInParam() would change: the new
// contents of the parameter. Must be called once per parameter. Returns the
// number of elements updated.
Expected<int> RecordMagicNumberInParam(
    absl::Span<const MagicNumberReplacement> replacements, LiteRtOpCode op_code,
    const LiteRtTensorT& tensor, MagicNumberOverrides& overrides) {
  const size_t element_size = ShapeParamElementSize(tensor);
  const auto weights = tensor.Weights().Buffer();
  if (element_size == 0 || weights.Size() == 0) {
    return 0;
  }
  // A parameter whose own shape changed already has an override, which is
  // updated in place.
  const int tidx = tensor.TensorIndex();
  std::vector<uint8_t>* existing = FindConstantOverride(overrides, tidx);
  std::vector<uint8_t> copy;
  if (existing == nullptr) {
    copy.assign(weights.Data(), weights.Data() + weights.Size());
  }
  std::vector<uint8_t>& bytes = existing != nullptr ? *existing : copy;
  unsigned char* data = bytes.data();
  // Not a conditional expression: MSVC does not compile one of Expected.
  int num_updated = 0;
  if (element_size == sizeof(int32_t)) {
    LITERT_ASSIGN_OR_RETURN(
        num_updated,
        UpdateMagicNumber<int32_t>(replacements, op_code, data,
                                   data + bytes.size(), /*replaced=*/nullptr));
  } else {
    LITERT_ASSIGN_OR_RETURN(
        num_updated,
        UpdateMagicNumber<int64_t>(replacements, op_code, data,
                                   data + bytes.size(), /*replaced=*/nullptr));
  }
  if (num_updated > 0 && existing == nullptr) {
    overrides.constant_overrides.emplace_back(tidx, std::move(copy));
  }
  return num_updated;
}

// Updates the parameter of a given tensor in the flatbuffer.
// Returns the number of elements updated.
Expected<int> UpdateMagicNumberInParam(
    absl::Span<const MagicNumberReplacement> replacements, LiteRtOpCode op_code,
    const LiteRtTensorT& tensor, const tflite::FlatBufferModel& fb_model,
    const tflite::SubGraph& tfl_subgraph, Visited& replaced) {
  int param_tensor_index = tensor.TensorIndex();
  const auto* param_tensor = tfl_subgraph.tensors()->Get(param_tensor_index);
  LITERT_RETURN_IF_ERROR(param_tensor != nullptr);

  auto buffer_index = param_tensor->buffer();
  const auto* buffer = fb_model->buffers()->Get(buffer_index);
  LITERT_RETURN_IF_ERROR(buffer != nullptr);

  unsigned char* data = nullptr;
  const unsigned char* data_end = nullptr;
  if (buffer->data() != nullptr) {
    data = const_cast<unsigned char*>(buffer->data()->data());
    data_end = data + buffer->data()->size();
  } else if (buffer->offset() > 1 && fb_model.allocation() != nullptr) {
    data = static_cast<unsigned char*>(
               const_cast<void*>(fb_model.allocation()->base())) +
           buffer->offset();
    data_end = data + buffer->size();
  } else {
    return 0;
  }
  if (param_tensor->type() == tflite::TensorType_INT32) {
    return UpdateMagicNumber<int32_t>(replacements, op_code, data, data_end,
                                      &replaced);
  } else if (param_tensor->type() == tflite::TensorType_INT64) {
    return UpdateMagicNumber<int64_t>(replacements, op_code, data, data_end,
                                      &replaced);
  }
  return 0;
}

Expected<const tflite::StableHLOCompositeOptionsT*>
GetStableHLOCompositeOptions(const LiteRtOpT& op) {
  LITERT_RETURN_IF_ERROR(op.OpCode() == kLiteRtOpCodeShloComposite);
  const auto* opts =
      litert::internal::GetTflOptions2(op).AsStableHLOCompositeOptions();
  LITERT_RETURN_IF_ERROR(opts != nullptr);
  return opts;
}

// Whether the op is required to update composite attributes.
bool IsOpRequiredToUpdateCompositeAttributes(const LiteRtOpT& op) {
  auto opts = GetStableHLOCompositeOptions(op);
  if (opts.HasValue()) {
    for (const auto& name : kCompositeOpsWhichMayHaveMagicNumbers) {
      if (opts.Value()->name == name) {
        return true;
      }
    }
  }
  return false;
}

// Updates the composite attributes of a given op. They are shared by every
// instance of the op's subgraph, so they cannot be recorded in `overrides`:
// fails instead if there is something to update. When recording,
// `replacements` are only those that are not applied to the model.
// Returns the number of elements updated.
Expected<int> UpdateMagicNumberInCompositeAttributes(
    absl::Span<const MagicNumberReplacement> replacements, const LiteRtOpT& op,
    const tflite::Operator* tflite_op, MagicNumberOverrides* overrides,
    Visited& replaced) {
  LITERT_ASSIGN_OR_RETURN(const auto* opts, GetStableHLOCompositeOptions(op));
  if (opts->composite_attributes.empty() ||
      !flexbuffers::VerifyBuffer(opts->composite_attributes.data(),
                                 opts->composite_attributes.size())) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid composite attributes");
  }
  auto root = flexbuffers::GetRoot(opts->composite_attributes);
  if (!root.IsMap()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid composite attributes");
  }
  flexbuffers::Map flexbuffer_map = root.AsMap();
  auto keys = flexbuffer_map.Keys();
  // Values are read by position: a lookup by key is a binary search, which
  // could miss an attribute if the keys of a malformed map are not sorted.
  auto values = flexbuffer_map.Values();
  if (values.size() != keys.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Invalid composite attributes");
  }
  int num_updated = 0;
  for (size_t k = 0; k < keys.size(); ++k) {
    auto value = values[k];
    // Stands for the address of the value, which flexbuffers does not give.
    const void* value_key = opts->composite_attributes.data() + k;
    if (!value.IsIntOrUint() ||
        (overrides == nullptr && replaced.contains(value_key))) {
      continue;
    }

    const int64_t old_value = value.AsInt64();
    LITERT_ASSIGN_OR_RETURN(
        const int64_t new_value,
        TryApplyingReplacements<int64_t>(old_value, replacements));
    if (new_value == old_value) {
      continue;
    }
    if (overrides != nullptr) {
      return Unexpected(
          kLiteRtStatusErrorUnsupported,
          absl::StrCat("A magic number is used by attribute '",
                       keys[k].AsString().str(), "' of composite op '",
                       opts->name,
                       "', which cannot differ between instances of a "
                       "subgraph"));
    }

    LITERT_LOG(
        LITERT_DEBUG,
        "Update composite attributes, %s of %s from %" PRId64 " to %" PRId64,
        keys[k].AsString().c_str(), opts->name.c_str(), old_value, new_value);
    value.MutateInt(new_value);
    replaced.insert(value_key);
    ++num_updated;
  }

  if (num_updated > 0) {
    // Update the flatbuffer accordingly.
    const auto* tflite_opts =
        tflite_op->builtin_options_2_as_StableHLOCompositeOptions()
            ->composite_attributes();
    // Overwrite the composite_attributes entirely as it's not easy to
    // get the start offset of the given entry.
    LITERT_RETURN_IF_ERROR(
        MakeWritable(tflite_opts->data(), opts->composite_attributes.size()));
    memcpy(const_cast<unsigned char*>(tflite_opts->data()),
           opts->composite_attributes.data(),
           opts->composite_attributes.size());
  }
  return num_updated;
}

Expected<int> GetDecompositionSubgraphIndex(const LiteRtModelT& model,
                                            const LiteRtOpT& op) {
  LITERT_ASSIGN_OR_RETURN(const auto* opts, GetStableHLOCompositeOptions(op));
  LITERT_RETURN_IF_ERROR(opts->decomposition_subgraph_index <
                         model.NumSubgraphs());
  return opts->decomposition_subgraph_index;
}

std::string GetParamIndices(const std::vector<LiteRtTensor>& params) {
  std::vector<int> param_indices;
  param_indices.reserve(params.size());
  for (const auto& p : params) {
    param_indices.push_back(p->TensorIndex());
  }
  return absl::StrJoin(param_indices, ",");
}

// Replaces the magic numbers of `subgraph` and of the decompositions of its
// composite ops in the model, or, if `overrides` is not null, records what
// that would change in `overrides`. The flatbuffer arguments are only used to
// replace in the model and are null otherwise. Returns the number of values
// updated.
//
// The attributes and the decomposition of a composite op are shared by every
// instance of `subgraph`, so their changes cannot be recorded in `overrides`.
// When recording, only `unshared` is looked for there, the replacements that
// are not applied to the model as well: an attribute fails, and a constant of
// a decomposition is reported by `composite_decompositions_have_magic_numbers`.
// The tensor shapes of a decomposition are set from the inputs of the
// composite op when it is prepared.
Expected<int> ReplaceMagicNumbersInSubgraph(
    absl::Span<const MagicNumberReplacement> replacements,
    absl::Span<const MagicNumberReplacement> unshared, LiteRtModelT& model,
    const tflite::FlatBufferModel* fb_model,
    const tflite::SubGraph* tfl_subgraph, LiteRtSubgraphT& subgraph,
    MagicNumberOverrides* overrides, Visited& visited, int depth) {
  constexpr int kMaxCompositeDepth = 16;
  if (depth > kMaxCompositeDepth) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Composite ops are nested too deeply");
  }

  int updated_tensors = 0;
  for (auto* tensor : subgraph.Tensors()) {
    if (overrides != nullptr) {
      LITERT_ASSIGN_OR_RETURN(
          int num_updated,
          RecordMagicNumberInDimensions(replacements, *tensor, *overrides));
      updated_tensors += num_updated;
    } else {
      LITERT_ASSIGN_OR_RETURN(
          int num_updated, UpdateMagicNumberInDimensions(
                               replacements, *tensor, *tfl_subgraph, visited));
      updated_tensors += num_updated;
    }
  }

  for (int i = 0; i < subgraph.Ops().size(); ++i) {
    auto* op = subgraph.Ops()[i];
    LITERT_LOG(LITERT_DEBUG, "op[%d]=%d, inputs=[%s], outputs=[%s]", i,
               op->OpCode(), GetParamIndices(op->Inputs()).c_str(),
               GetParamIndices(op->Outputs()).c_str());

    if (op->OpCode() == kLiteRtOpCodeShloComposite) {
      // Update subgraphs of this composite op.
      LITERT_ASSIGN_OR_RETURN(int decomp_index,
                              GetDecompositionSubgraphIndex(model, *op));
      LiteRtSubgraphT& decomp = model.Subgraph(decomp_index);
      if (overrides != nullptr) {
        if (!unshared.empty() && visited.insert(&decomp).second) {
          // Recorded apart: these changes are not of `subgraph`. Recording
          // does not touch the flatbuffer, so there is none to pass.
          MagicNumberOverrides decomp_overrides;
          LITERT_ASSIGN_OR_RETURN(
              [[maybe_unused]] int num_updated,
              ReplaceMagicNumbersInSubgraph(
                  unshared, unshared, model, /*fb_model=*/nullptr,
                  /*tfl_subgraph=*/nullptr, decomp, &decomp_overrides, visited,
                  depth + 1));
          if (!decomp_overrides.constant_overrides.empty() ||
              decomp_overrides.composite_decompositions_have_magic_numbers) {
            overrides->composite_decompositions_have_magic_numbers = true;
          }
        }
      } else {
        const auto* decomp_subgraph =
            (*fb_model)->subgraphs()->Get(decomp_index);
        LITERT_RETURN_IF_ERROR(decomp_subgraph != nullptr);
        LITERT_ASSIGN_OR_RETURN(
            auto num_tensors_updated,
            ReplaceMagicNumbersInSubgraph(replacements, unshared, model,
                                          fb_model, decomp_subgraph, decomp,
                                          overrides, visited, depth + 1));
        if (num_tensors_updated > 0) {
          LITERT_LOG(LITERT_DEBUG,
                     "%d tensors of subgraph %d have been updated for magic "
                     "numbers",
                     num_tensors_updated, decomp_index);
        }
        updated_tensors += num_tensors_updated;
      }

      if (IsOpRequiredToUpdateCompositeAttributes(*op)) {
        if (overrides != nullptr) {
          if (!unshared.empty()) {
            LITERT_RETURN_IF_ERROR(UpdateMagicNumberInCompositeAttributes(
                unshared, *op, /*tflite_op=*/nullptr, overrides, visited));
          }
        } else {
          const auto* tflite_op = tfl_subgraph->operators()->Get(i);
          LITERT_RETURN_IF_ERROR(tflite_op != nullptr);
          LITERT_ASSIGN_OR_RETURN(
              int num_updated,
              UpdateMagicNumberInCompositeAttributes(
                  replacements, *op, tflite_op, overrides, visited));
          updated_tensors += num_updated;
        }
      }

      continue;
    }

    // Update shape parameters if any.
    int magic_param_index = GetInputIndexOfMagicNumber(*op);
    if (magic_param_index == -1) {
      continue;
    }
    LITERT_RETURN_IF_ERROR(magic_param_index < op->NumInputs());
    const LiteRtTensorT& param = op->Input(magic_param_index);
    if (overrides != nullptr) {
      if (visited.insert(&param).second) {
        LITERT_ASSIGN_OR_RETURN(int num_updated, RecordMagicNumberInParam(
                                                     replacements, op->OpCode(),
                                                     param, *overrides));
        updated_tensors += num_updated;
      }
    } else {
      LITERT_ASSIGN_OR_RETURN(
          int num_updated,
          UpdateMagicNumberInParam(replacements, op->OpCode(), param, *fb_model,
                                   *tfl_subgraph, visited));
      updated_tensors += num_updated;
    }
  }

  return updated_tensors;
}

Expected<int> UpdateMagicNumbersInModel(
    const LiteRtMagicNumberConfigs& magic_number_configs, LiteRtModelT& model) {
  const auto& fb_model =
      litert::internal::GetTflFlatbuffer(model).FlatbufferModel();
  int total_updated_tensors = 0;
  Visited replaced;
  for (auto* signature : model.Signatures()) {
    const std::vector<MagicNumberReplacement> replacements =
        GetMagicNumberReplacements(magic_number_configs, signature->Key());
    if (replacements.empty()) {
      continue;
    }
    LITERT_RETURN_IF_ERROR(ValidateReplacements(replacements));

    auto& subgraph = signature->GetSubgraph();
    int subgraph_index = GetSubgraphIndex(model, subgraph);
    const auto* tfl_subgraph = fb_model->subgraphs()->Get(subgraph_index);
    LITERT_RETURN_IF_ERROR(tfl_subgraph != nullptr);

    LITERT_ASSIGN_OR_RETURN(
        int updated_tensors,
        ReplaceMagicNumbersInSubgraph(replacements, /*unshared=*/{}, model,
                                      &fb_model, tfl_subgraph, subgraph,
                                      /*overrides=*/nullptr, replaced,
                                      /*depth=*/0));
    if (updated_tensors == 0) {
      LITERT_LOG(LITERT_DEBUG, "No magic number found in signature=%s",
                 signature->Key().data());
      continue;
    }
    total_updated_tensors += updated_tensors;
    LITERT_LOG(LITERT_INFO,
               "%d tensors of signature %s have been updated for magic numbers",
               updated_tensors, signature->Key().data());
  }

  return total_updated_tensors;
}

Expected<void> VerifyShapeSame(const LiteRtTensorT& t1, const LiteRtTensorT& t2,
                               const tflite::SubGraph& tfl_subgraph1,
                               const tflite::SubGraph& tfl_subgraph2) {
  LITERT_RETURN_IF_ERROR(t1.Type().first == t2.Type().first);
  if (t1.Type().first == kLiteRtUnrankedTensorType) {
    return {};
  }
  LITERT_RETURN_IF_ERROR(t1.Type().first == kLiteRtRankedTensorType);

  const auto& layout_1 = t1.Type().second.ranked_tensor_type.layout;
  const auto& layout_2 = t2.Type().second.ranked_tensor_type.layout;
  LITERT_RETURN_IF_ERROR(layout_1.rank == layout_2.rank);

  for (int i = 0; i < layout_1.rank; ++i) {
    LITERT_RETURN_IF_ERROR(layout_1.dimensions[i] == layout_2.dimensions[i]);
  }

  int tidx1 = t1.TensorIndex();
  const auto* tflite_t1 = tfl_subgraph1.tensors()->Get(tidx1);
  LITERT_RETURN_IF_ERROR(tflite_t1 != nullptr);

  int tidx2 = t2.TensorIndex();
  const auto* tflite_t2 = tfl_subgraph2.tensors()->Get(tidx2);
  LITERT_RETURN_IF_ERROR(tflite_t2 != nullptr);

  LITERT_RETURN_IF_ERROR(tflite_t1->type() == tflite_t2->type());

  auto shape1 = tflite_t1->shape();
  auto shape2 = tflite_t2->shape();
  LITERT_RETURN_IF_ERROR(shape1->size() == shape2->size());
  for (int i = 0; i < shape1->size(); ++i) {
    LITERT_RETURN_IF_ERROR(shape1->Get(i) == shape2->Get(i));
  }

  return {};
}

Expected<void> VerifyDataSame(const LiteRtTensorT& t1, const LiteRtTensorT& t2,
                              const tflite::FlatBufferModel& fb_model,
                              const tflite::SubGraph& tfl_subgraph1,
                              const tflite::SubGraph& tfl_subgraph2) {
  int tidx1 = t1.TensorIndex();
  const auto* tflite_t1 = tfl_subgraph1.tensors()->Get(tidx1);
  LITERT_RETURN_IF_ERROR(tflite_t1 != nullptr);

  int tidx2 = t2.TensorIndex();
  const auto* tflite_t2 = tfl_subgraph2.tensors()->Get(tidx2);
  LITERT_RETURN_IF_ERROR(tflite_t2 != nullptr);

  LITERT_RETURN_IF_ERROR(tflite_t1->type() == tflite_t2->type());

  auto bidx1 = tflite_t1->buffer();
  const auto* b1 = fb_model->buffers()->Get(bidx1);
  LITERT_RETURN_IF_ERROR(b1 != nullptr);

  auto bidx2 = tflite_t2->buffer();
  const auto* b2 = fb_model->buffers()->Get(bidx2);
  LITERT_RETURN_IF_ERROR(b2 != nullptr);
  if (b1->data() == nullptr) {
    LITERT_RETURN_IF_ERROR(b2->data() == nullptr);
    return {};
  }

  LITERT_RETURN_IF_ERROR(b1->data()->size() == b2->data()->size());
  LITERT_RETURN_IF_ERROR(
      memcmp(b1->data()->data(), b2->data()->data(), b1->data()->size()) == 0);
  return {};
}

// Forward declaration to be called in VerifyOpSame().
Expected<void> VerifySubgraphSame(const LiteRtModelT& model,
                                  const LiteRtSubgraphT& subgraph1,
                                  const LiteRtSubgraphT& subgraph2,
                                  const tflite::FlatBufferModel& fb_model,
                                  const tflite::SubGraph& tfl_subgraph1,
                                  const tflite::SubGraph& tfl_subgraph2);

Expected<void> VerifyOpSame(const LiteRtModelT& model, const LiteRtOpT& op1,
                            const LiteRtOpT& op2,
                            const tflite::FlatBufferModel& fb_model,
                            const tflite::SubGraph& tfl_subgraph1,
                            const tflite::SubGraph& tfl_subgraph2) {
  LITERT_RETURN_IF_ERROR(op1.OpCode() == op2.OpCode());
  LITERT_RETURN_IF_ERROR(op1.NumInputs() == op2.NumInputs());
  LITERT_RETURN_IF_ERROR(op1.NumOutputs() == op2.NumOutputs());
  for (int j = 0; j < op1.NumInputs(); ++j) {
    LITERT_RETURN_IF_ERROR(VerifyShapeSame(op1.Input(j), op2.Input(j),
                                           tfl_subgraph1, tfl_subgraph2));
  }
  for (int j = 0; j < op1.NumOutputs(); ++j) {
    LITERT_RETURN_IF_ERROR(VerifyShapeSame(op1.Output(j), op2.Output(j),
                                           tfl_subgraph1, tfl_subgraph2));
  }

  if (op1.OpCode() == kLiteRtOpCodeShloComposite) {
    LITERT_ASSIGN_OR_RETURN(int decomp_index1,
                            GetDecompositionSubgraphIndex(model, op1));
    const auto* decomp_subgraph1 = fb_model->subgraphs()->Get(decomp_index1);
    LITERT_RETURN_IF_ERROR(decomp_subgraph1 != nullptr);

    LITERT_ASSIGN_OR_RETURN(int decomp_index2,
                            GetDecompositionSubgraphIndex(model, op2));
    const auto* decomp_subgraph2 = fb_model->subgraphs()->Get(decomp_index2);
    LITERT_RETURN_IF_ERROR(decomp_subgraph2 != nullptr);
    return VerifySubgraphSame(model, model.Subgraph(decomp_index1),
                              model.Subgraph(decomp_index2), fb_model,
                              *decomp_subgraph1, *decomp_subgraph2);
  }

  int magic_param_index = GetInputIndexOfMagicNumber(op1);
  if (magic_param_index < 0) {
    return {};
  }

  LITERT_RETURN_IF_ERROR(magic_param_index < op1.NumInputs());
  return VerifyDataSame(op1.Input(magic_param_index),
                        op2.Input(magic_param_index), fb_model, tfl_subgraph1,
                        tfl_subgraph2);
}

Expected<void> VerifySubgraphSame(const LiteRtModelT& model,
                                  const LiteRtSubgraphT& subgraph1,
                                  const LiteRtSubgraphT& subgraph2,
                                  const tflite::FlatBufferModel& fb_model,
                                  const tflite::SubGraph& tfl_subgraph1,
                                  const tflite::SubGraph& tfl_subgraph2) {
  LITERT_RETURN_IF_ERROR(subgraph1.Tensors().size() ==
                         subgraph2.Tensors().size());
  LITERT_RETURN_IF_ERROR(subgraph1.NumInputs() == subgraph2.NumInputs());
  LITERT_RETURN_IF_ERROR(subgraph1.NumOutputs() == subgraph2.NumOutputs());
  LITERT_RETURN_IF_ERROR(subgraph1.Ops().size() == subgraph2.Ops().size());

  for (int i = 0; i < subgraph1.Tensors().size(); ++i) {
    LITERT_RETURN_IF_ERROR(VerifyShapeSame(subgraph1.Tensor(i),
                                           subgraph2.Tensor(i), tfl_subgraph1,
                                           tfl_subgraph2));
  }

  for (int i = 0; i < subgraph1.Ops().size(); ++i) {
    LITERT_RETURN_IF_ERROR(VerifyOpSame(model, subgraph1.Op(i), subgraph2.Op(i),
                                        fb_model, tfl_subgraph1,
                                        tfl_subgraph2));
  }
  return {};
}

// Verify that subgraph1 is a superset of subgraph2 assuming that the order of
// ops in subgraph1 is the same as the order of ops in subgraph2.
Expected<void> VerifySubgraphSuperset(const LiteRtModelT& model,
                                      const LiteRtSubgraphT& subgraph1,
                                      const LiteRtSubgraphT& subgraph2,
                                      const tflite::FlatBufferModel& fb_model,
                                      const tflite::SubGraph& tfl_subgraph1,
                                      const tflite::SubGraph& tfl_subgraph2) {
  LITERT_RETURN_IF_ERROR(subgraph1.Tensors().size() >=
                         subgraph2.Tensors().size());
  LITERT_RETURN_IF_ERROR(subgraph1.NumInputs() == subgraph2.NumInputs());
  LITERT_RETURN_IF_ERROR(subgraph1.NumOutputs() == subgraph2.NumOutputs());
  LITERT_RETURN_IF_ERROR(subgraph1.Ops().size() >= subgraph2.Ops().size());
  LITERT_RETURN_IF_ERROR(!subgraph2.Ops().empty());

  int max_mismatches_allowed = subgraph1.Ops().size() - subgraph2.Ops().size();
  int i1 = 0, i2 = 0;
  while (i1 < subgraph1.Ops().size() && i2 < subgraph2.Ops().size() &&
         max_mismatches_allowed >= 0) {
    const auto& op1 = subgraph1.Op(i1);
    const auto& op2 = subgraph2.Op(i2);
    if (VerifyOpSame(model, op1, op2, fb_model, tfl_subgraph1, tfl_subgraph2)) {
      ++i2;  // Matched. advance i2.
    } else {
      --max_mismatches_allowed;  // Allow mismatch.
      LITERT_LOG(LITERT_WARNING,
                 "Op[%d]=%d doesn't match with Op[%d]=%d in test signature.",
                 i1, op1.OpCode(), i2, op2.OpCode());
    }
    ++i1;  // Advance i1 regardless of match or mismatch.
  }

  if (i2 == subgraph2.Ops().size() && max_mismatches_allowed >= 0) {
    return {};
  }
  return ::litert::Error(kLiteRtStatusErrorNotFound,
                         "Not all ops in test signature are in the signature.");
}

Expected<void> VerifyWithTestSignatures(
    const LiteRtModelT& model,
    const LiteRtMagicNumberVerifications& verifications) {
  const auto& fb_model =
      litert::internal::GetTflFlatbuffer(model).FlatbufferModel();
  for (int i = 0; i < verifications.num_verifications; ++i) {
    LITERT_LOG(LITERT_INFO, "Verifying signature %s with test signature %s.",
               verifications.verifications[i].signature,
               verifications.verifications[i].test_signature);
    const auto* signature =
        GetSignature(model, verifications.verifications[i].signature);
    LITERT_RETURN_IF_ERROR(signature != nullptr);
    const auto& subgraph = signature->GetSubgraph();
    int subgraph_index = GetSubgraphIndex(model, subgraph);
    const auto* tfl_subgraph = fb_model->subgraphs()->Get(subgraph_index);
    LITERT_RETURN_IF_ERROR(tfl_subgraph != nullptr);

    const auto* test_signature =
        GetSignature(model, verifications.verifications[i].test_signature);
    LITERT_RETURN_IF_ERROR(test_signature != nullptr);
    const auto& test_subgraph = test_signature->GetSubgraph();
    int test_subgraph_index = GetSubgraphIndex(model, test_subgraph);
    const auto* test_tfl_subgraph =
        fb_model->subgraphs()->Get(test_subgraph_index);
    LITERT_RETURN_IF_ERROR(test_tfl_subgraph != nullptr);

    if (verifications.verifications[i].is_superset) {
      LITERT_RETURN_IF_ERROR(
          VerifySubgraphSuperset(model, subgraph, test_subgraph, fb_model,
                                 *tfl_subgraph, *test_tfl_subgraph));
      LITERT_LOG(LITERT_INFO,
                 "Verified signature %s is a superset of test signature %s.",
                 verifications.verifications[i].signature,
                 verifications.verifications[i].test_signature);
    } else {
      LITERT_RETURN_IF_ERROR(VerifySubgraphSame(model, subgraph, test_subgraph,
                                                fb_model, *tfl_subgraph,
                                                *test_tfl_subgraph));
      LITERT_LOG(LITERT_INFO, "Verified signature %s with test signature %s.",
                 verifications.verifications[i].signature,
                 verifications.verifications[i].test_signature);
    }
  }
  return {};
}

}  // namespace

std::vector<MagicNumberReplacement> GetMagicNumberReplacements(
    const LiteRtMagicNumberConfigs& magic_number_configs,
    absl::string_view signature_key) {
  std::vector<MagicNumberReplacement> replacements;
  for (int64_t i = 0; i < magic_number_configs.num_configs; ++i) {
    const auto& config = magic_number_configs.configs[i];
    if (absl::StartsWith(signature_key,
                         absl::NullSafeStringView(config.signature_prefix))) {
      replacements.push_back({config.magic_number, config.target_number,
                              /*applied_to_model=*/true});
    }
  }
  return replacements;
}

Expected<MagicNumberOverrides> ComputeMagicNumberOverrides(
    const LiteRtModelT& model, const LiteRtSubgraphT& subgraph,
    absl::Span<const MagicNumberReplacement> replacements) {
  LITERT_RETURN_IF_ERROR(ValidateReplacements(replacements));
  MagicNumberOverrides overrides;
  if (replacements.empty()) {
    return overrides;
  }
  std::vector<MagicNumberReplacement> unshared;
  for (const auto& replacement : replacements) {
    if (!replacement.applied_to_model) {
      unshared.push_back(replacement);
    }
  }
  Visited visited;
  // The model is not modified when the changes go to `overrides`.
  LITERT_ASSIGN_OR_RETURN(
      [[maybe_unused]] int num_updated,
      ReplaceMagicNumbersInSubgraph(
          replacements, unshared, const_cast<LiteRtModelT&>(model),
          /*fb_model=*/nullptr, /*tfl_subgraph=*/nullptr,
          const_cast<LiteRtSubgraphT&>(subgraph), &overrides, visited,
          /*depth=*/0));
  return overrides;
}

Expected<int> ReplaceMagicNumbersIfAny(const LiteRtEnvironmentT& env,
                                       LiteRtModelT& model) {
  auto option_configs = env.GetOption(kLiteRtEnvOptionTagMagicNumberConfigs);
  if (!option_configs) {
    LITERT_LOG(LITERT_DEBUG, "No magic number configs found.");
    LiteRtMagicNumberConfigs configs{.num_configs = 0};
    LogDebugInfo(model, configs, nullptr);
    return 0;
  }

  const auto* magic_number_configs =
      reinterpret_cast<const LiteRtMagicNumberConfigs*>(
          option_configs->ptr_value);
  if (magic_number_configs->num_configs == 0) {
    LITERT_LOG(LITERT_WARNING, "Magic number configs are empty.");
    return 0;
  }

  const LiteRtMagicNumberVerifications* magic_number_verifications = nullptr;
  auto option_verifications =
      env.GetOption(kLiteRtEnvOptionTagMagicNumberVerifications);
  if (!option_verifications) {
    LITERT_LOG(LITERT_DEBUG, "No magic number verifications found.");
  } else {
    magic_number_verifications =
        reinterpret_cast<const LiteRtMagicNumberVerifications*>(
            option_verifications->ptr_value);
    if (magic_number_verifications->num_verifications == 0) {
      LITERT_LOG(LITERT_WARNING, "Magic number verifications are empty.");
      magic_number_verifications = nullptr;
    }
  }

  LogDebugInfo(model, *magic_number_configs, magic_number_verifications);

  // The pass asks for the same pages of the model's buffer many times.
  ScopedModelBufferWrites buffer_writes;
  Expected<int> total_updated_tensors =
      UpdateMagicNumbersInModel(*magic_number_configs, model);
  // Every write to the FlatBuffer counts as an update, and a failed pass may
  // have written some before failing.
  if (!total_updated_tensors || *total_updated_tensors > 0) {
    model.MarkFlatbufferModified();
  }
  LITERT_RETURN_IF_ERROR(total_updated_tensors);

  if (magic_number_verifications != nullptr) {
    LITERT_RETURN_IF_ERROR(
        VerifyWithTestSignatures(model, *magic_number_verifications));
  }

  return *total_updated_tensors;
}

}  // namespace litert::internal
