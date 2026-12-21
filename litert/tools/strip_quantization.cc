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

#include "litert/tools/strip_quantization.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/model/buffer_manager.h"
#include "litert/core/model/litert_to_flatbuffer.h"
#include "litert/core/model/model.h"
#include "litert/core/model/subgraph_refs.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tools {
namespace {

using ::litert::internal::BufferContext;
using ::litert::internal::BufferManager;
using ::litert::internal::Drop;
using ::litert::internal::FindInput;
using ::litert::internal::FindOutput;
using ::litert::internal::IsConstant;
using ::litert::internal::IsIO;
using ::litert::internal::MapTensorType;
using ::litert::internal::SetTflOpCodeInd;
using ::litert::internal::SetTflOpCodes;
using ::litert::internal::SetTflOptions;
using ::litert::internal::SetTflOptions2;
using ::litert::internal::SubgraphRefs;
using ::litert::internal::TakeTflOpCodes;
using ::litert::internal::TflOpCode;
using ::litert::internal::TflOpCodePtr;
using ::litert::internal::TflOptions;
using ::litert::internal::TflOptions2;
using BufferId = BufferManager::BufferId;

LiteRtElementType GetElementType(const LiteRtTensorT& tensor) {
  const auto& type = tensor.Type();
  return type.first == kLiteRtRankedTensorType
             ? type.second.ranked_tensor_type.element_type
             : type.second.unranked_tensor_type.element_type;
}

void SetElementType(LiteRtTensorT& tensor, LiteRtElementType element_type) {
  auto& type = tensor.Type();
  if (type.first == kLiteRtRankedTensorType) {
    type.second.ranked_tensor_type.element_type = element_type;
  } else {
    type.second.unranked_tensor_type.element_type = element_type;
  }
}

bool IsFloatingPoint(LiteRtElementType element_type) {
  switch (element_type) {
    case kLiteRtElementTypeFloat8E4M3FN:
    case kLiteRtElementTypeFloat8E5M2:
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeBFloat16:
    case kLiteRtElementTypeFloat32:
    case kLiteRtElementTypeFloat64:
      return true;
    default:
      return false;
  }
}

// Bits per element of the integer storage types affine quantization is
// stripped from, or nullopt for any other type.
std::optional<int> StorageBits(LiteRtElementType element_type) {
  switch (element_type) {
    case kLiteRtElementTypeInt2:
      return 2;
    case kLiteRtElementTypeInt4:
    case kLiteRtElementTypeUInt4:
      return 4;
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
      return 8;
    case kLiteRtElementTypeInt16:
    case kLiteRtElementTypeUInt16:
      return 16;
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeUInt32:
      return 32;
    case kLiteRtElementTypeInt64:
      return 64;
    default:
      return std::nullopt;
  }
}

// Number of `bits` wide elements that `num_bytes` bytes hold, saturated to the
// range of size_t.
size_t MaxElements(size_t num_bytes, int bits) {
  if (bits >= 8) {
    return num_bytes / (bits / 8);
  }
  const size_t per_byte = 8 / bits;
  return num_bytes > std::numeric_limits<size_t>::max() / per_byte
             ? std::numeric_limits<size_t>::max()
             : num_bytes * per_byte;
}

// Whether `tensor` carries quantization that this pass removes.
bool IsQuantizedInteger(const LiteRtTensorT& tensor) {
  return tensor.Qparams().first != kLiteRtQuantizationNone &&
         !IsFloatingPoint(GetElementType(tensor));
}

Expected<void> ValidateQuantization(const LiteRtTensorT& tensor) {
  const auto& [q_type, q] = tensor.Qparams();
  if (q_type != kLiteRtQuantizationPerTensor &&
      q_type != kLiteRtQuantizationPerChannel) {
    return Error(
        kLiteRtStatusErrorUnsupported,
        "Only per-tensor and per-channel quantization can be stripped");
  }
  if (!StorageBits(GetElementType(tensor)).has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported storage type for quantization stripping");
  }
  if (q_type == kLiteRtQuantizationPerChannel &&
      (q.per_channel.scales == nullptr || q.per_channel.num_channels == 0)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Per-channel quantization is missing scales");
  }
  return {};
}

template <typename T>
T ReadUnaligned(const uint8_t* data, size_t i) {
  T value;
  std::memcpy(&value, data + i * sizeof(T), sizeof(T));
  return value;
}

// Reads element `i` of storage of a type that `ValidateQuantization` accepts.
// TFLite packs the elements of int2, int4 and uint4 tensors from the low bits
// of each byte upwards.
int64_t ReadStorage(LiteRtElementType element_type, const uint8_t* data,
                    size_t i) {
  switch (element_type) {
    case kLiteRtElementTypeInt2:
    case kLiteRtElementTypeInt4:
    case kLiteRtElementTypeUInt4: {
      const int bits = element_type == kLiteRtElementTypeInt2 ? 2 : 4;
      const size_t bit = i * bits;
      const int64_t raw = (data[bit / 8] >> (bit % 8)) & ((1 << bits) - 1);
      const bool is_signed = element_type != kLiteRtElementTypeUInt4;
      return is_signed && raw >= (1 << (bits - 1)) ? raw - (1 << bits) : raw;
    }
    case kLiteRtElementTypeInt8:
      return static_cast<int8_t>(data[i]);
    case kLiteRtElementTypeUInt8:
      return data[i];
    case kLiteRtElementTypeInt16:
      return ReadUnaligned<int16_t>(data, i);
    case kLiteRtElementTypeUInt16:
      return ReadUnaligned<uint16_t>(data, i);
    case kLiteRtElementTypeInt32:
      return ReadUnaligned<int32_t>(data, i);
    case kLiteRtElementTypeUInt32:
      return ReadUnaligned<uint32_t>(data, i);
    default:
      return ReadUnaligned<int64_t>(data, i);
  }
}

struct AffineParams {
  absl::Span<const float> scales;
  // Empty for symmetric quantization.
  absl::Span<const int64_t> zero_points;
  // Number of consecutive elements sharing a channel.
  size_t inner_size = 1;
};

// Writes `(q - zero_point) * scale` as float32 for every element `q` of
// `data`.
void Dequantize(LiteRtElementType element_type, const uint8_t* data,
                size_t num_elements, const AffineParams& params, uint8_t* out) {
  const size_t num_channels = params.scales.size();
  for (size_t i = 0; i < num_elements; ++i) {
    const size_t c = (i / params.inner_size) % num_channels;
    const double zero_point =
        params.zero_points.empty() ? 0.0 : params.zero_points[c];
    // In double so that int32 values neither overflow nor round before they
    // are scaled.
    const float value = static_cast<float>(
        (static_cast<double>(ReadStorage(element_type, data, i)) - zero_point) *
        params.scales[c]);
    std::memcpy(out + i * sizeof(float), &value, sizeof(float));
  }
}

// Returns the float32 data of the quantized constant `tensor` with data
// `bytes`.
Expected<OwningBufferRef<uint8_t>> DequantizeConstant(
    const LiteRtTensorT& tensor, BufferRef<uint8_t> bytes) {
  if (tensor.Type().first != kLiteRtRankedTensorType) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Quantized constant is not ranked");
  }
  const auto& layout = tensor.Type().second.ranked_tensor_type.layout;
  const absl::Span<const int32_t> dims(layout.dimensions, layout.rank);
  const LiteRtElementType element_type = GetElementType(tensor);
  // Bounding the element count by the data size also keeps the sizes derived
  // from it from overflowing.
  const size_t max_elements =
      MaxElements(bytes.Size(), *StorageBits(element_type));
  size_t num_elements = 1;
  for (const int32_t dim : dims) {
    if (dim < 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Quantized constant has a dynamic shape");
    }
    if (dim > 0 && num_elements > max_elements / dim) {
      return Error(
          kLiteRtStatusErrorInvalidArgument,
          "Quantized constant data is smaller than its shape requires");
    }
    num_elements *= dim;
  }
  // Also covers scalars, which have no dimensions to check above.
  if (num_elements > max_elements) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Quantized constant data is smaller than its shape requires");
  }
  if (num_elements > std::numeric_limits<size_t>::max() / sizeof(float)) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Quantized constant is too large to dequantize");
  }

  const auto& [q_type, q] = tensor.Qparams();
  AffineParams params;
  if (q_type == kLiteRtQuantizationPerTensor) {
    params.scales = absl::MakeConstSpan(&q.per_tensor.scale, 1);
    params.zero_points = absl::MakeConstSpan(&q.per_tensor.zero_point, 1);
  } else {
    const auto& per_channel = q.per_channel;
    const int32_t dim = per_channel.quantized_dimension;
    if (dim < 0 || dim >= static_cast<int32_t>(dims.size()) ||
        static_cast<uint64_t>(dims[dim]) != per_channel.num_channels) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Per-channel quantization does not match the tensor shape");
    }
    params.scales =
        absl::MakeConstSpan(per_channel.scales, per_channel.num_channels);
    if (per_channel.zero_points != nullptr) {
      params.zero_points = absl::MakeConstSpan(per_channel.zero_points,
                                               per_channel.num_channels);
    }
    for (size_t i = dim + 1; i < dims.size(); ++i) {
      params.inner_size *= dims[i];
    }
  }

  OwningBufferRef<uint8_t> result(num_elements * sizeof(float));
  Dequantize(element_type, bytes.Data(), num_elements, params, result.Data());
  return result;
}

// Whether `a` and `b` dequantize identical data to identical values, so that
// constants sharing a buffer can keep sharing the dequantized one.
bool SameDequantization(const LiteRtTensorT& a, const LiteRtTensorT& b) {
  if (GetElementType(a) != GetElementType(b) ||
      a.Type().first != kLiteRtRankedTensorType ||
      b.Type().first != kLiteRtRankedTensorType) {
    return false;
  }
  const auto& layout_a = a.Type().second.ranked_tensor_type.layout;
  const auto& layout_b = b.Type().second.ranked_tensor_type.layout;
  if (layout_a.rank != layout_b.rank ||
      !std::equal(layout_a.dimensions, layout_a.dimensions + layout_a.rank,
                  layout_b.dimensions)) {
    return false;
  }
  const auto& [q_type_a, q_a] = a.Qparams();
  const auto& [q_type_b, q_b] = b.Qparams();
  if (q_type_a != q_type_b) {
    return false;
  }
  if (q_type_a == kLiteRtQuantizationPerTensor) {
    return q_a.per_tensor.scale == q_b.per_tensor.scale &&
           q_a.per_tensor.zero_point == q_b.per_tensor.zero_point;
  }
  const auto& pc_a = q_a.per_channel;
  const auto& pc_b = q_b.per_channel;
  if (pc_a.quantized_dimension != pc_b.quantized_dimension ||
      pc_a.num_channels != pc_b.num_channels ||
      !std::equal(pc_a.scales, pc_a.scales + pc_a.num_channels, pc_b.scales) ||
      (pc_a.zero_points == nullptr) != (pc_b.zero_points == nullptr)) {
    return false;
  }
  return pc_a.zero_points == nullptr ||
         std::equal(pc_a.zero_points, pc_a.zero_points + pc_a.num_channels,
                    pc_b.zero_points);
}

// Returns the index of a CAST op code in the op code table of `model`, adding
// one if there is none.
int32_t FindOrAddCastOpCode(LiteRtModelT& model) {
  std::vector<TflOpCodePtr> op_codes = TakeTflOpCodes(model);
  int32_t index = -1;
  for (size_t i = 0; i < op_codes.size(); ++i) {
    const auto& code = *op_codes[i];
    const int32_t builtin_code =
        std::max<int32_t>(code.builtin_code, code.deprecated_builtin_code);
    if (builtin_code == tflite::BuiltinOperator_CAST) {
      index = static_cast<int32_t>(i);
      break;
    }
  }
  if (index < 0) {
    auto code = std::make_unique<TflOpCode>();
    code->builtin_code = tflite::BuiltinOperator_CAST;
    code->deprecated_builtin_code =
        static_cast<int8_t>(tflite::BuiltinOperator_CAST);
    code->version = 1;
    index = static_cast<int32_t>(op_codes.size());
    op_codes.push_back(std::move(code));
  }
  SetTflOpCodes(model, std::move(op_codes));
  return index;
}

// Sets the options of the CAST `op` to the types of its tensors.
void SetCastOptions(LiteRtOpT& op) {
  TflOptions options;
  if (op.NumInputs() == 1 && op.NumOutputs() == 1) {
    auto in_type = MapTensorType(op.Input(0).Type());
    auto out_type = MapTensorType(op.Output(0).Type());
    if (in_type && out_type) {
      tflite::CastOptionsT cast_options;
      cast_options.in_data_type = in_type->first;
      cast_options.out_data_type = out_type->first;
      options.Set(std::move(cast_options));
    }
  }
  SetTflOptions(op, std::move(options));
  SetTflOptions2(op, TflOptions2());
}

// Whether the tensors bound positionally in `operands` and `subgraph_io` are
// either both quantized or both not. Lists of different sizes are not bound
// positionally.
bool SameQuantization(absl::Span<const LiteRtTensor> operands,
                      absl::Span<const LiteRtTensor> subgraph_io) {
  if (operands.size() != subgraph_io.size()) {
    return true;
  }
  for (size_t i = 0; i < operands.size(); ++i) {
    if (IsQuantizedInteger(*operands[i]) !=
        IsQuantizedInteger(*subgraph_io[i])) {
      return false;
    }
  }
  return true;
}

// Whether the 2 * N comparator inputs of a StableHLO SORT match the
// quantization of the op's N inputs (each input k is passed as arguments 2 * k
// and 2 * k + 1).
bool SameSortComparatorQuantization(
    absl::Span<const LiteRtTensor> operands,
    absl::Span<const LiteRtTensor> comparator_inputs) {
  if (comparator_inputs.size() != operands.size() * 2) {
    return true;
  }
  for (size_t i = 0; i < operands.size(); ++i) {
    const bool quantized = IsQuantizedInteger(*operands[i]);
    if (IsQuantizedInteger(*comparator_inputs[2 * i]) != quantized ||
        IsQuantizedInteger(*comparator_inputs[2 * i + 1]) != quantized) {
      return false;
    }
  }
  return true;
}

// Fails if `op` is a CAST or BITCAST of a quantized tensor, which uses its raw
// integer values, or if stripping would leave the operands of `op` with types
// that differ from the subgraphs it calls.
Expected<void> ValidateOp(const LiteRtModelT& model, const LiteRtOpT& op) {
  const auto is_quantized = [](LiteRtTensor t) {
    return IsQuantizedInteger(*t);
  };
  if ((op.OpCode() == kLiteRtOpCodeTflCast ||
       op.OpCode() == kLiteRtOpCodeTflBitcast) &&
      (absl::c_any_of(op.Inputs(), is_quantized) ||
       absl::c_any_of(op.Outputs(), is_quantized))) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "CAST and BITCAST use the raw values of quantized tensors, "
                 "which stripping the quantization would change");
  }
  const auto refs = SubgraphRefs(op);
  for (size_t i = 0; i < refs.size(); ++i) {
    if (refs[i] < 0 || refs[i] >= static_cast<int32_t>(model.NumSubgraphs())) {
      continue;
    }
    const LiteRtSubgraphT& callee = model.Subgraph(refs[i]);
    const bool is_while = op.OpCode() == kLiteRtOpCodeTflWhile ||
                          op.OpCode() == kLiteRtOpCodeShloWhile;
    const bool is_sort = op.OpCode() == kLiteRtOpCodeShloSort;
    // IF and StableHLO CASE pass all operands except the condition/index to
    // their branches.
    const size_t first_input = (op.OpCode() == kLiteRtOpCodeTflIf ||
                                op.OpCode() == kLiteRtOpCodeShloCase)
                                   ? 1
                                   : 0;
    // The condition of a WHILE and the comparator of a SORT return a boolean
    // instead of the op's outputs.
    const bool binds_outputs = !is_sort && (!is_while || i != 0);
    const bool inputs_match =
        is_sort ? SameSortComparatorQuantization(op.Inputs(), callee.Inputs())
                : (first_input > op.NumInputs() ||
                   SameQuantization(
                       absl::MakeConstSpan(op.Inputs()).subspan(first_input),
                       callee.Inputs()));
    if (!inputs_match ||
        (binds_outputs && !SameQuantization(op.Outputs(), callee.Outputs()))) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "The quantization of an operand differs from the subgraph "
                   "input or output it is bound to");
    }
  }
  return {};
}

// Makes every op reading `from` read `to` instead.
void ReplaceAllUses(LiteRtTensorT& from, LiteRtTensorT& to) {
  for (size_t i = 0; i < from.NumUses(); ++i) {
    LiteRtOp user = from.Users()[i];
    const LiteRtParamIndex arg_ind = from.UserArgInds()[i];
    user->Inputs()[arg_ind] = &to;
    to.Users().push_back(user);
    to.UserArgInds().push_back(arg_ind);
  }
  from.Users().clear();
  from.UserArgInds().clear();
}

// Disconnects the identity `op` (input -> output) from `subgraph`, making the
// consumers of its output read its input instead. If the output is a subgraph
// output, the input takes its place and its name. Returns false, leaving the
// graph unchanged, if `op` is not a plain edge between two tensors, or if that
// would make a subgraph output an input, constant or another output of the
// subgraph.
bool BypassIdentity(LiteRtModelT& model, LiteRtSubgraphT& subgraph,
                    LiteRtOpT& op) {
  LiteRtTensorT& input = op.Input(0);
  LiteRtTensorT& output = op.Output(0);
  if (&input == &output || output.DefiningOp() != &op ||
      FindInput(subgraph, output).has_value()) {
    return false;
  }
  if (FindOutput(subgraph, output).has_value()) {
    if (IsIO(subgraph, input) || IsConstant(input)) {
      return false;
    }
    for (LiteRtTensor& subgraph_output : subgraph.Outputs()) {
      if (subgraph_output == &output) {
        subgraph_output = &input;
      }
    }
    for (LiteRtSignature signature : model.Signatures()) {
      if (&signature->GetSubgraph() == &subgraph) {
        signature->RemapOutputTensor(&output, &input);
      }
    }
    input.SetName(std::string(output.Name()));
  }
  ReplaceAllUses(output, input);
  Drop(op);
  return true;
}

}  // namespace

Expected<StripQuantizationStats> StripQuantization(LiteRtModelT& model) {
  // Dequantizing int2, the narrowest storage type, into float32 grows data
  // 16x. Constants aliasing a buffer with different quantization may not grow
  // it further.
  constexpr size_t kMaxDequantizedGrowth = sizeof(float) * 8 / 2;

  // Everything that can fail runs before the model is modified.
  struct FloatBuffer {
    // The buffer dequantized, and the first constant it was dequantized for.
    BufferManager* manager;
    BufferId buffer_id;
    const LiteRtTensorT* source;
    OwningBufferRef<uint8_t> data;
    BufferContext context;
  };
  std::vector<FloatBuffer> float_buffers;
  // Index into `float_buffers` of the data of each dequantized constant.
  std::vector<std::pair<LiteRtTensorT*, size_t>> constants;
  std::vector<LiteRtTensorT*> tensors;
  size_t source_bytes = 0;
  size_t dequantized_bytes = 0;

  for (LiteRtSubgraph subgraph : model.Subgraphs()) {
    for (LiteRtTensor tensor : subgraph->Tensors()) {
      // Block-wise quantization references other tensors, which removing
      // QUANTIZE/DEQUANTIZE ops could free.
      if (tensor->Qparams().first == kLiteRtQuantizationBlockWise) {
        return Error(kLiteRtStatusErrorUnsupported,
                     "Cannot strip the quantization of a model using "
                     "block-wise quantization");
      }
      if (!IsQuantizedInteger(*tensor)) {
        continue;
      }
      LITERT_RETURN_IF_ERROR(ValidateQuantization(*tensor),
                             _ << " (tensor '" << tensor->Name() << "')");
      tensors.push_back(tensor);

      auto& weights = tensor->Weights();
      BufferManager* manager = weights.GetBufferManager();
      const BufferId buffer_id = weights.GetBufferId();
      // Dequantized data is up to 16x larger, so it is appended to the
      // flatbuffer to keep large models below its 2 GB limit.
      BufferContext context;
      context.should_append = true;
      bool is_external = false;
      if (auto old_context = manager->GetContext(buffer_id); old_context) {
        is_external = old_context->get().external.has_value();
      }
      auto bytes = manager->GetBuffer(buffer_id);
      if (!bytes || bytes->Size() == 0) {
        if (is_external) {
          return Error(kLiteRtStatusErrorUnsupported,
                       "Cannot strip the quantization of the unresolved "
                       "external constant '" +
                           std::string(tensor->Name()) + "'");
        }
        continue;
      }

      std::optional<size_t> same;
      bool buffer_seen = false;
      for (size_t i = 0; i < float_buffers.size() && !same; ++i) {
        const FloatBuffer& f = float_buffers[i];
        if (f.manager == manager && f.buffer_id == buffer_id) {
          buffer_seen = true;
          if (SameDequantization(*f.source, *tensor)) {
            same = i;
          }
        }
      }
      if (same.has_value()) {
        constants.emplace_back(tensor, *same);
        continue;
      }
      if (!buffer_seen) {
        source_bytes += bytes->Size();
      }
      LITERT_ASSIGN_OR_RETURN(auto float_data,
                              DequantizeConstant(*tensor, *bytes),
                              _ << " (tensor '" << tensor->Name() << "')");
      dequantized_bytes += float_data.Size();
      if (dequantized_bytes / kMaxDequantizedGrowth > source_bytes) {
        return Error(kLiteRtStatusErrorUnsupported,
                     "Dequantized constants would be too large for the data "
                     "they are dequantized from");
      }
      constants.emplace_back(tensor, float_buffers.size());
      float_buffers.push_back(
          {manager, buffer_id, tensor, std::move(float_data), context});
    }
  }

  StripQuantizationStats stats;
  if (tensors.empty()) {
    return stats;
  }
  for (LiteRtSubgraph subgraph : model.Subgraphs()) {
    for (LiteRtOp op : subgraph->Ops()) {
      LITERT_RETURN_IF_ERROR(ValidateOp(model, *op));
    }
  }

  std::vector<BufferId> float_buffer_ids;
  float_buffer_ids.reserve(float_buffers.size());
  for (auto& float_buffer : float_buffers) {
    float_buffer_ids.push_back(float_buffer.manager->RegisterOwnedBuffer(
        std::move(float_buffer.data), std::move(float_buffer.context)));
  }
  for (const auto& [tensor, index] : constants) {
    tensor->Weights().SetBufferId(float_buffer_ids[index]);
  }
  stats.constants_dequantized = constants.size();

  absl::flat_hash_set<const LiteRtTensorT*> retyped;
  for (LiteRtTensor tensor : tensors) {
    SetElementType(*tensor, kLiteRtElementTypeFloat32);
    tensor->SetQarams(MakeEmptyQuantization());
    retyped.insert(tensor);
    if (tensor->Subgraph() != nullptr && IsIO(*tensor->Subgraph(), *tensor)) {
      ++stats.io_tensors_dequantized;
    }
  }
  stats.tensors_dequantized = tensors.size();

  std::optional<int32_t> cast_op_code_index;
  auto make_cast = [&](LiteRtOpT& op) {
    if (!cast_op_code_index.has_value()) {
      cast_op_code_index = FindOrAddCastOpCode(model);
    }
    op.SetOpCode(kLiteRtOpCodeTflCast);
    SetTflOpCodeInd(op, *cast_op_code_index);
    SetCastOptions(op);
    ++stats.qdq_ops_replaced_with_cast;
  };

  for (LiteRtSubgraph subgraph : model.Subgraphs()) {
    // Bypassing an op rewires the inputs of the ops after it, so the QUANTIZE
    // and DEQUANTIZE ops to process are selected before any of them is.
    std::vector<LiteRtOp> qdq_ops;
    // Outputs of several ops (only in malformed models) must not be freed.
    absl::flat_hash_set<const LiteRtTensorT*> defined;
    absl::flat_hash_set<const LiteRtTensorT*> defined_twice;
    const auto is_retyped = [&](LiteRtTensor t) { return retyped.contains(t); };
    for (LiteRtOp op : subgraph->Ops()) {
      for (LiteRtTensor output : op->Outputs()) {
        if (!defined.insert(output).second) {
          defined_twice.insert(output);
        }
      }
      if ((op->OpCode() == kLiteRtOpCodeTflQuantize ||
           op->OpCode() == kLiteRtOpCodeTflDequantize) &&
          op->NumInputs() == 1 && op->NumOutputs() == 1 &&
          (is_retyped(&op->Input(0)) || is_retyped(&op->Output(0)))) {
        qdq_ops.push_back(op);
      }
    }
    absl::flat_hash_set<const LiteRtOpT*> removed_ops;
    absl::flat_hash_set<const LiteRtTensorT*> removed_tensors;
    for (LiteRtOp op : qdq_ops) {
      if (GetElementType(op->Input(0)) != GetElementType(op->Output(0))) {
        // E.g. a float16 tensor quantized into a stripped tensor. DEQUANTIZE
        // is still valid for the remaining conversions, QUANTIZE is not.
        if (op->OpCode() == kLiteRtOpCodeTflQuantize) {
          make_cast(*op);
        }
        continue;
      }
      LiteRtTensor output = &op->Output(0);
      if (!defined_twice.contains(output) &&
          BypassIdentity(model, *subgraph, *op)) {
        removed_ops.insert(op);
        removed_tensors.insert(output);
        ++stats.qdq_ops_removed;
      } else {
        make_cast(*op);
      }
    }
    if (!removed_ops.empty()) {
      subgraph->RemoveOpIf(
          [&](const LiteRtOpT& op) { return removed_ops.contains(&op); });
      subgraph->RemoveTensorIf([&](const LiteRtTensorT& tensor) {
        return removed_tensors.contains(&tensor);
      });
    }
  }

  return stats;
}

}  // namespace litert::tools
