// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include "litert/tools/convert_quant_to_float.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "tflite/kernels/internal/portable_tensor_utils.h"
#include "tflite/schema/schema_generated.h"

namespace litert::tools {
namespace {

Error Invalid(const std::string& message) {
  return Error(Status::kErrorInvalidArgument, message);
}

// Models larger than 2GB keep buffers after the flatbuffer; move them into the
// object API so they survive re-serialization.
Expected<void> MaterializeAppendedData(tflite::ModelT& model,
                                       BufferRef<uint8_t> file) {
  auto materialize = [&](std::vector<uint8_t>& data, uint64_t& offset,
                         uint64_t& size) -> Expected<void> {
    if (offset <= 1) {
      return {};
    }
    if (offset + size > file.Size()) {
      return Invalid("Appended data lies outside the model file");
    }
    data.assign(file.Data() + offset, file.Data() + offset + size);
    offset = 0;
    size = 0;
    return {};
  };
  for (auto& buffer : model.buffers) {
    LITERT_RETURN_IF_ERROR(
        materialize(buffer->data, buffer->offset, buffer->size));
  }
  for (auto& graph : model.subgraphs) {
    for (auto& op : graph->operators) {
      LITERT_RETURN_IF_ERROR(materialize(op->custom_options,
                                         op->large_custom_options_offset,
                                         op->large_custom_options_size));
    }
  }
  return {};
}

Expected<int> StorageBits(tflite::TensorType type) {
  switch (type) {
    case tflite::TensorType_INT2:
      return 2;
    case tflite::TensorType_INT4:
    case tflite::TensorType_UINT4:
      return 4;
    case tflite::TensorType_INT8:
    case tflite::TensorType_UINT8:
      return 8;
    case tflite::TensorType_INT16:
    case tflite::TensorType_UINT16:
      return 16;
    case tflite::TensorType_INT32:
    case tflite::TensorType_UINT32:
      return 32;
    default:
      return Invalid(std::string("Unsupported quantized storage type ") +
                     tflite::EnumNameTensorType(type));
  }
}

template <typename T>
std::vector<uint8_t> DequantizeData(const uint8_t* source, size_t count,
                                    const tflite::QuantizationParametersT& q,
                                    size_t inner_size) {
  std::vector<uint8_t> result(count * sizeof(float));
  for (size_t i = 0; i < count; ++i) {
    T value;
    std::memcpy(&value, source + i * sizeof(T), sizeof(T));
    const size_t channel = (i / inner_size) % q.scale.size();
    const int64_t zero_point = q.zero_point.empty() ? 0 : q.zero_point[channel];
    // In double so INT32 minus zero point neither overflows nor rounds early.
    const float dequantized =
        (static_cast<double>(value) - zero_point) * q.scale[channel];
    std::memcpy(result.data() + i * sizeof(float), &dequantized, sizeof(float));
  }
  return result;
}

Expected<std::vector<uint8_t>> DequantizeConstant(
    const tflite::TensorT& tensor, const std::vector<uint8_t>& data) {
  const auto& q = *tensor.quantization;
  LITERT_ASSIGN_OR_RETURN(int bits, StorageBits(tensor.type));
  size_t count = 1;
  for (int32_t dim : tensor.shape) count *= dim;
  if (data.size() != (count * bits + 7) / 8) {
    return Invalid("Buffer size does not match tensor shape");
  }
  // Elements per step along quantized_dimension.
  size_t inner_size = 1;
  for (size_t i = q.quantized_dimension + 1; i < tensor.shape.size(); ++i) {
    inner_size *= tensor.shape[i];
  }
  switch (tensor.type) {
    case tflite::TensorType_INT8:
      return DequantizeData<int8_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_UINT8:
      return DequantizeData<uint8_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_INT16:
      return DequantizeData<int16_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_UINT16:
      return DequantizeData<uint16_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_INT32:
      return DequantizeData<int32_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_UINT32:
      return DequantizeData<uint32_t>(data.data(), count, q, inner_size);
    case tflite::TensorType_INT2:
    case tflite::TensorType_INT4:
    case tflite::TensorType_UINT4: {
      std::vector<int8_t> unpacked(count);
      tflite::tensor_utils::UnpackPackedIntToInt8(
          reinterpret_cast<const int8_t*>(data.data()), count, bits,
          unpacked.data(), tensor.type == tflite::TensorType_UINT4);
      return DequantizeData<int8_t>(
          reinterpret_cast<const uint8_t*>(unpacked.data()), count, q,
          inner_size);
    }
    default:
      return Invalid("Unsupported constant storage type");
  }
}

Expected<void> ValidateQuantization(const tflite::TensorT& tensor) {
  const auto& q = *tensor.quantization;
  if (q.details.type != tflite::QuantizationDetails_NONE || q.scale.empty() ||
      (!q.zero_point.empty() && q.zero_point.size() != q.scale.size())) {
    return Invalid("Only affine quantization is supported");
  }
  if (q.scale.size() > 1 &&
      (q.quantized_dimension < 0 ||
       q.quantized_dimension >= static_cast<int>(tensor.shape.size()) ||
       tensor.shape[q.quantized_dimension] !=
           static_cast<int32_t>(q.scale.size()))) {
    return Invalid("Per-channel scale count does not match tensor shape");
  }
  if (tensor.sparsity || tensor.external_buffer != 0) {
    return Invalid("Sparse or external buffers are not supported");
  }
  return {};
}

}  // namespace

Expected<FloatConversionStats> ConvertQuantToFloat(tflite::ModelT& model) {
  // Everything that can fail runs before the model is modified.
  struct TensorUpdate {
    tflite::TensorT* tensor;
    std::vector<uint8_t> float_data;
  };
  std::vector<TensorUpdate> tensors;
  struct CastUpdate {
    tflite::SubGraphT* graph;
    tflite::OperatorT* op;
    bool is_qdq;
  };
  std::vector<CastUpdate> casts;
  FloatConversionStats stats;
  for (const auto& graph : model.subgraphs) {
    for (const auto& tensor : graph->tensors) {
      if (!internal::IsQuantized(tensor->quantization.get()) ||
          tensor->type == tflite::TensorType_FLOAT32 ||
          tensor->type == tflite::TensorType_FLOAT16) {
        continue;
      }
      LITERT_RETURN_IF_ERROR(ValidateQuantization(*tensor),
                             _ << " for tensor '" << tensor->name << "'");
      LITERT_ASSIGN_OR_RETURN(const auto* buffer,
                              internal::GetBuffer(model, tensor->buffer));
      TensorUpdate update{tensor.get(), {}};
      if (!buffer->data.empty()) {
        LITERT_ASSIGN_OR_RETURN(update.float_data,
                                DequantizeConstant(*tensor, buffer->data),
                                _ << " for tensor '" << tensor->name << "'");
      }
      tensors.push_back(std::move(update));
    }
    for (const auto& op : graph->operators) {
      LITERT_ASSIGN_OR_RETURN(auto code,
                              internal::GetTflOpCode(model, op->opcode_index));
      const bool is_qdq = code == tflite::BuiltinOperator_QUANTIZE ||
                          code == tflite::BuiltinOperator_DEQUANTIZE;
      if (is_qdq || code == tflite::BuiltinOperator_CAST) {
        casts.push_back({graph.get(), op.get(), is_qdq});
        stats.qdq_ops_replaced += is_qdq;
      }
    }
  }

  std::vector<uint32_t> replaced_buffers;
  for (auto& [tensor, float_data] : tensors) {
    if (!float_data.empty()) {
      replaced_buffers.push_back(tensor->buffer);
      tensor->buffer = model.buffers.size();
      model.buffers.push_back(std::make_unique<tflite::BufferT>());
      model.buffers.back()->data = std::move(float_data);
      ++stats.constants_dequantized;
    }
    tensor->type = tflite::TensorType_FLOAT32;
    tensor->quantization.reset();
    ++stats.tensors_dequantized;
  }

  // Clear replaced payloads nothing references any more. Slots are kept so
  // buffer indices don't shift.
  absl::flat_hash_set<uint32_t> in_use;
  for (const auto& graph : model.subgraphs) {
    for (const auto& tensor : graph->tensors) in_use.insert(tensor->buffer);
  }
  for (const auto& metadata : model.metadata) in_use.insert(metadata->buffer);
  for (uint32_t index : replaced_buffers) {
    if (!in_use.contains(index)) model.buffers[index]->data.clear();
  }

  // With quantized tensors gone, Q/DQ are float->float Casts. Existing Casts
  // need their dtype options refreshed too.
  int32_t cast_index = -1;
  for (size_t i = 0; i < model.operator_codes.size(); ++i) {
    const auto& code = *model.operator_codes[i];
    if (code.builtin_code == tflite::BuiltinOperator_CAST &&
        code.version == 1) {
      cast_index = i;
      break;
    }
  }
  if (cast_index < 0 && stats.qdq_ops_replaced > 0) {
    cast_index = model.operator_codes.size();
    auto& code = model.operator_codes.emplace_back(
        std::make_unique<tflite::OperatorCodeT>());
    code->builtin_code = tflite::BuiltinOperator_CAST;
    code->deprecated_builtin_code = tflite::BuiltinOperator_CAST;
    code->version = 1;
  }
  for (auto [graph, op, is_qdq] : casts) {
    tflite::CastOptionsT options;
    options.in_data_type = graph->tensors[op->inputs[0]]->type;
    options.out_data_type = graph->tensors[op->outputs[0]]->type;
    if (is_qdq) op->opcode_index = cast_index;
    op->builtin_options.Set(options);
    op->builtin_options_2.Reset();
  }
  return stats;
}

Expected<FloatConversionStats> ConvertQuantToFloatFile(
    const std::string& model_path, const std::string& output_path) {
  LITERT_ASSIGN_OR_RETURN(
      auto flatbuffer,
      internal::FlatbufferWrapper::CreateFromTflFile(model_path));
  auto model = flatbuffer->Unpack();
  LITERT_RETURN_IF_ERROR(MaterializeAppendedData(*model, flatbuffer->Buf()));
  LITERT_ASSIGN_OR_RETURN(auto stats, ConvertQuantToFloat(*model));
  const auto serialized = internal::SerializeFlatbuffer(*model);
  std::ofstream file(output_path, std::ios::binary);
  serialized.WriteStr(file);
  if (!file) {
    return Error(Status::kErrorFileIO, "Cannot write " + output_path);
  }
  return stats;
}

}  // namespace litert::tools
