/* Copyright 2025 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "tensor/arithmetic_graph.h"
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/backends/tflite/linked_flat_hash_map.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/internal/graph_traversal.h"
#include "tensor/internal/mixin.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tflite/c/c_api_types.h"
#include "tflite/core/interpreter_builder.h"
#include "tflite/core/kernels/register.h"
#include "tflite/interpreter.h"
#include "tflite/model_builder.h"
#include "tflite/schema/mutable/schema_generated.h"

namespace litert::tensor {
namespace {

static constexpr int kTfLiteSchemaVersion = 3;

// When a flatbuffer field is created, if no value is given to it, it will be
// elided from the final buffer and we won't be able to update it after the
// buffer is finalized. We use this value to force a field to be added to the
// buffer.
static constexpr size_t kFlatbufferPlaceholderValue = 0xfafafafafafafafa;

static constexpr size_t kFlatbufferAppendedDataAlignment = 64;

// Extra trailing bytes to pad after constant tensor buffers to prevent
// out-of-bounds reads by SIMD kernels (e.g. XNNPACK microkernels require up to
// 128 bytes on Qualcomm Hexagon DSP).
static constexpr size_t kFbTailPadding = 128;

absl::Status ValidateShapeSignature(const graph::Tensor& tensor,
                                    const Shape& signature) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& info,
                              GetInfo(tensor));
  if (signature.size() != info.shape.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Shape signature rank differs from concrete shape for ", info.name));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(auto producer, GetProducer(tensor));
  for (size_t axis = 0; axis < signature.size(); ++axis) {
    if (info.shape[axis] < 0 || signature[axis] < -1 ||
        (signature[axis] != -1 && signature[axis] != info.shape[axis])) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Invalid shape signature for ", info.name, " at axis ", axis,
          ": expected -1 or concrete extent ", info.shape[axis], ", got ",
          signature[axis]));
    }
    if (signature[axis] == -1 && producer == nullptr && info.buffer) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Constant tensor cannot have a dynamic shape signature: ",
          info.name));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<Type> FromTfLite(const TfLiteType type) {
  switch (type) {
    case kTfLiteNoType:
      return Type::kUnknown;
    case kTfLiteFloat32:
      return Type::kFP32;
    case kTfLiteInt32:
      return Type::kI32;
    case kTfLiteUInt8:
      return Type::kU8;
    case kTfLiteInt64:
      return Type::kI64;
    case kTfLiteString:
      return absl::FailedPreconditionError("String type is not supported.");
    case kTfLiteBool:
      return Type::kBOOL;
    case kTfLiteInt16:
      return Type::kI16;
    case kTfLiteComplex64:
      return absl::FailedPreconditionError("Complex64 type is not supported.");
    case kTfLiteInt8:
      return Type::kI8;
    case kTfLiteFloat16:
      return Type::kFP16;
    case kTfLiteFloat64:
      return Type::kFP64;
    case kTfLiteComplex128:
      return absl::FailedPreconditionError("Complex128 type is not supported.");
    case kTfLiteUInt64:
      return Type::kU64;
    case kTfLiteResource:
      return absl::FailedPreconditionError("Resource type is not supported.");
    case kTfLiteVariant:
      return absl::FailedPreconditionError("Variant type is not supported.");
    case kTfLiteUInt32:
      return Type::kU32;
    case kTfLiteUInt16:
      return Type::kU16;
    case kTfLiteUInt4:
      return Type::kU4;
    case kTfLiteInt4:
      return Type::kI4;
    case kTfLiteBFloat16:
      return Type::kBF16;
    case kTfLiteInt2:
      return Type::kI2;
    case kTfLiteFloat8E4M3FN:
      return absl::FailedPreconditionError(
          "Float8E4M3FN type is not supported.");
    case kTfLiteFloat8E5M2:
      return absl::FailedPreconditionError("Float8E5M2 type is not supported.");
  }
  return absl::UnimplementedError(
      "Type was not handled in the conversion from TFLite value.");
}

namespace {

std::string DebugInfo(const graph::Tensor& tensor) {
  std::string dbg_str = "tensor {";
  const char* sep = "";

  if (const auto& info = GetInfo(tensor); info.ok()) {
    if (!info->name.empty()) {
      absl::StrAppend(&dbg_str, "name: ", info->name);
      sep = ", ";
    }
    {
      absl::StrAppend(&dbg_str, sep, "type: ", ToString(info->type));
      sep = ", ";
    }
    if (!info->shape.empty()) {
      absl::StrAppend(&dbg_str, sep, "shape: [");
      sep = "";
      for (int dim : info->shape) {
        absl::StrAppend(&dbg_str, sep, dim);
        sep = ", ";
      }
      absl::StrAppend(&dbg_str, "]");
      sep = ", ";
    }
  }
  {
    absl::StrAppend(&dbg_str, sep, "idx: ", tensor.index);
    sep = ", ";
  }
  if (tensor.group) {
    absl::StrAppend(&dbg_str, sep,
                    "created_at: ", tensor.group->loc.file_name(), ":",
                    tensor.group->loc.line());
    sep = ", ";
  }

  if (const auto& maybe_producer = GetProducer(tensor);

      maybe_producer.ok() && *maybe_producer) {
    absl::StrAppend(&dbg_str, sep, "prod: ", (*maybe_producer)->GetName());
    sep = ", ";
  }

  absl::StrAppend(&dbg_str, "}");
  return dbg_str;
}

void WriteU8(std::vector<uint8_t>* out, uint8_t v) { out->push_back(v); }

void WriteU32(std::vector<uint8_t>* out, uint32_t v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  out->insert(out->end(), p, p + sizeof(uint32_t));
}

void WriteI64(std::vector<uint8_t>* out, int64_t v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  out->insert(out->end(), p, p + sizeof(int64_t));
}

void WriteF64(std::vector<uint8_t>* out, double v) {
  const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
  out->insert(out->end(), p, p + sizeof(double));
}

void WriteStr(std::vector<uint8_t>* out, absl::string_view s) {
  WriteU32(out, static_cast<uint32_t>(s.size()));
  out->insert(out->end(), reinterpret_cast<const uint8_t*>(s.data()),
              reinterpret_cast<const uint8_t*>(s.data()) + s.size());
}

}  // namespace

uint32_t ModelFactory::GetOrRegisterScopeId(
    const std::shared_ptr<graph::Scope>& scope) {
  if (scope == nullptr) {
    return 0xFFFFFFFFu;
  }
  if (auto it = scope_to_id_.find(scope.get()); it != scope_to_id_.end()) {
    return it->second;
  }
  const uint32_t parent_id = GetOrRegisterScopeId(scope->parent);
  const uint32_t id = static_cast<uint32_t>(serialized_scopes_.size());
  scope_to_id_[scope.get()] = id;
  SerializedScopeRecord rec;
  rec.ptr = scope;
  rec.kind = scope->kind;
  rec.name = scope->name;
  rec.parent_id = parent_id;
  rec.attrs = scope->attrs;
  serialized_scopes_.push_back(std::move(rec));
  return id;
}

std::vector<uint8_t> ModelFactory::EncodeScopesMetadata() const {
  std::vector<uint8_t> out;
  constexpr char kMagic[8] = {'L', 'R', 'T', 'S', 'C', 'O', 'P', 'E'};
  out.insert(out.end(), kMagic, kMagic + 8);
  WriteU32(&out, 1);  // format version 1
  WriteU32(&out, static_cast<uint32_t>(serialized_scopes_.size()));
  for (const SerializedScopeRecord& rec : serialized_scopes_) {
    WriteStr(&out, rec.kind);
    WriteStr(&out, rec.name);
    WriteU32(&out, rec.parent_id);

    std::vector<std::string> attr_keys;
    attr_keys.reserve(rec.attrs.size());
    for (const auto& [k, _] : rec.attrs) {
      attr_keys.push_back(k);
    }
    std::sort(attr_keys.begin(), attr_keys.end());
    WriteU32(&out, static_cast<uint32_t>(attr_keys.size()));
    for (const std::string& k : attr_keys) {
      WriteStr(&out, k);
      const graph::ScopeAttrValue& val = rec.attrs.at(k);
      if (const auto* iv = std::get_if<int64_t>(&val)) {
        WriteU8(&out, 0);
        WriteI64(&out, *iv);
      } else if (const auto* dv = std::get_if<double>(&val)) {
        WriteU8(&out, 1);
        WriteF64(&out, *dv);
      } else if (const auto* sv = std::get_if<std::string>(&val)) {
        WriteU8(&out, 2);
        WriteStr(&out, *sv);
      }
    }

    std::vector<SerializedBoundaryRef> sorted_boundaries = rec.boundaries;
    std::sort(
        sorted_boundaries.begin(), sorted_boundaries.end(),
        [](const SerializedBoundaryRef& a, const SerializedBoundaryRef& b) {
          if (a.subgraph_index != b.subgraph_index) {
            return a.subgraph_index < b.subgraph_index;
          }
          return a.role < b.role;
        });
    WriteU32(&out, static_cast<uint32_t>(sorted_boundaries.size()));
    for (const SerializedBoundaryRef& b : sorted_boundaries) {
      WriteU32(&out, b.subgraph_index);
      WriteStr(&out, b.role);
      WriteU32(&out, b.tensor_index);
    }
  }

  WriteU32(&out, static_cast<uint32_t>(subgraph_scope_infos_.size()));
  for (const SubgraphScopeSerializationInfo& sg : subgraph_scope_infos_) {
    WriteU32(&out, static_cast<uint32_t>(sg.op_scope_ids.size()));
    for (uint32_t scope_id : sg.op_scope_ids) {
      WriteU32(&out, scope_id);
    }
    WriteU32(&out, static_cast<uint32_t>(sg.auto_named_tensor_indices.size()));
    for (uint32_t tidx : sg.auto_named_tensor_indices) {
      WriteU32(&out, tidx);
    }
  }
  return out;
}

ModelFactory::ModelFactory() {
  model_.version = kTfLiteSchemaVersion;
  model_.buffers.push_back(std::make_unique<tflite::BufferT>());
}

// Explores the graph that is reachable from the given output tensors.
absl::Status ModelFactory::Explore(std::vector<TensorHandle> outputs) {
  tensors_.clear();
  operations_.clear();
  execution_plan_.clear();
  requested_outputs_.clear();

  if (outputs.empty()) {
    return absl::FailedPreconditionError(
        "No output tensor provided. No graph to explore.");
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(
      execution_plan_,
      GetExecutionPlan(absl::MakeConstSpan(outputs), execution_plan_order_));

  std::vector<graph::Tensor> visited_tensors;
  for (const auto& op : execution_plan_) {
    // Find the shared_ptr from the original map.
    for (auto const& [op_ptr, op_info] : operations_) {
      if (op_ptr.get() == op) {
        operations_.insert({op_ptr, OpSerializationInfo{}});
        break;
      }
    }
    for (const auto& input : op->inputs) {
      visited_tensors.push_back(input);
    }
    auto outputs_group = op->outputs_group.lock();
    if (!outputs_group) {
      return absl::NotFoundError("Null pointer to an outputs group.");
    }
    for (int i = 0; i < outputs_group->tensor_infos.size(); ++i) {
      visited_tensors.push_back(graph::GetTensor(i, outputs_group));
    }
  }

  for (const auto& tensor : visited_tensors) {
    tensors_.insert({tensor, TensorSerializationInfo{}});
  }

  requested_outputs_.reserve(outputs.size());
  for (TensorHandle& o : outputs) {
    tensors_[o.GetRaw()].is_output = true;
    requested_outputs_.push_back(o.GetRaw());
  }

  return absl::OkStatus();
}

absl::Status ModelFactory::Build() {
  const uint32_t current_subgraph_idx =
      static_cast<uint32_t>(model_.subgraphs.size());
  model_.subgraphs.push_back(std::make_unique<tflite::SubGraphT>());
  if (subgraph_scope_infos_.size() <= current_subgraph_idx) {
    subgraph_scope_infos_.resize(current_subgraph_idx + 1);
  }
  tflite::SubGraphT& subgraph = *model_.subgraphs.back();

  absl::flat_hash_map<const graph::Operation*, int> op_ordinal_in_scope;
  absl::flat_hash_map<const graph::Scope*, int> scope_op_counts;
  for (const graph::Operation* operation : execution_plan_) {
    GetOrRegisterScopeId(operation->scope);
    if (operation->scope != nullptr) {
      op_ordinal_in_scope[operation] =
          scope_op_counts[operation->scope.get()]++;
    }
  }

  std::vector<std::shared_ptr<Buffer>> inline_parameter_buffers;
  for (const graph::Operation* operation : execution_plan_) {
    int parameter_input = -1;
    if (operation->GetName() == "Fill") {
      parameter_input = 0;
    } else if (operation->GetName() == "Reshape" ||
               operation->GetName() == "BroadcastTo" ||
               operation->GetName() == "Range") {
      parameter_input = 1;
    } else if (operation->GetName() == "Slice") {
      parameter_input = 2;
    }
    if (parameter_input < 0 || parameter_input >= operation->inputs.size()) {
      continue;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& parameter_info,
                                GetInfo(operation->inputs[parameter_input]));
    if (parameter_info.buffer) {
      inline_parameter_buffers.push_back(parameter_info.buffer);
    }
  }

  size_t unnamed_input_idx = 0;
  size_t unnamed_output_idx = 0;
  // (tensor index, scales tensor name) of blockwise tensors whose scales are
  // an existing tensor of this subgraph.
  std::vector<std::pair<int, std::string>> named_scale_refs;
  std::vector<graph::Tensor> implicit_outputs;

  for (auto& [tensor, build_info] : tensors_) {
    // The const cast is safe: we hash on the tensor group shared_ptr and index
    // and we want to modify the stored info.
    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & tensor_info,
                                GetInfo(const_cast<graph::Tensor&>(tensor)));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::shared_ptr<const graph::Operation> producer,
        GetProducer(tensor), _ << DebugInfo(tensor));
    subgraph.tensors.push_back(std::make_unique<tflite::TensorT>());
    build_info.index = subgraph.tensors.size() - 1;
    if (producer == nullptr && tensor_info.buffer == nullptr) {
      subgraph.inputs.push_back(build_info.index);
      if (tensor_info.name.empty()) {
        tensor_info.name = absl::StrCat("unnamed_input_", unnamed_input_idx++);
      }
    }
    if (implicit_output_policy_ == ImplicitOutputPolicy::kInclude &&
        !build_info.is_output && tensor_info.consumers.empty()) {
      implicit_outputs.push_back(tensor);
    }
    tflite::TensorT& t = *subgraph.tensors.back();
    t.shape = tensor_info.shape;
    if (const auto signature = shape_signatures_.find(tensor);
        signature != shape_signatures_.end()) {
      LRT_TENSOR_RETURN_IF_ERROR(
          ValidateShapeSignature(tensor, signature->second));
      t.shape_signature = signature->second;
    }
    t.name = tensor_info.name;
    // If the producer isn't null, it means that the buffer was set by and eager
    // execution and we ignore it.
    if (tensor_info.buffer && producer == nullptr) {
      auto [it, inserted] =
          buffers_.insert({tensor_info.buffer, BufferSerializationInfo{}});
      if (std::find(inline_parameter_buffers.begin(),
                    inline_parameter_buffers.end(),
                    tensor_info.buffer) != inline_parameter_buffers.end()) {
        it->second.inline_data = true;
      }
      if (inserted) {
        it->second.index = buffer_list_.size() + 1;
        it->second.external_buffer_id = GetExternalBufferId(tensor);
        buffer_list_.push_back(tensor_info.buffer);
      }
      t.buffer = it->second.index;
      t.external_buffer =
          it->second.external_buffer_id ? *it->second.external_buffer_id : 0;
    } else {
      t.buffer = 0;  // 0 means no buffer associated.
    }

    LRT_TENSOR_ASSIGN_OR_RETURN(t.type, ToTfLite(tensor_info.type),
                                _ << DebugInfo(tensor));
    if (tensor_info.quantization) {
      if (auto pcq = tensor_info.quantization
                         ->As<const PerChannelAffineQuantization>();
          pcq.ok()) {
        t.quantization = std::make_unique<tflite::QuantizationParametersT>();
        t.quantization->scale = pcq->scales;
        LRT_TENSOR_ASSIGN_OR_RETURN(
            t.quantization->zero_point,
            pcq->zero_points.CopyAs<int64_t>(pcq->scales.size()));
        t.quantization->quantized_dimension = pcq->quantized_dimension;
      } else if (auto bwq = tensor_info.quantization
                                ->As<const BlockwiseQuantization>();
                 bwq.ok()) {
        // Lazily created parameters (e.g. large groupwise safetensors
        // weights) must be materialized before reading `scales` /
        // `zero_points`.
        bwq->EnsureMaterialized();
        t.quantization = std::make_unique<tflite::QuantizationParametersT>();
        t.quantization->quantized_dimension = bwq->quantized_dimension;
        tflite::BlockwiseQuantizationT q_details;
        q_details.block_size = bwq->block_size;
        if (!bwq->scales_tensor_name.empty()) {
          if (!bwq->zero_points.IsSymmetric()) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Blockwise non-zero zero points need inline scales: no zero "
                "point tensor is written with a scales_tensor_name. ",
                DebugInfo(tensor)));
          }
          // Scales live in an existing tensor of this subgraph; its index is
          // resolved once every tensor has one (see named_scale_refs below).
          q_details.scales = -1;
          q_details.zero_points = -1;
          q_details.block_shape = bwq->block_shape;
          named_scale_refs.emplace_back(build_info.index,
                                        bwq->scales_tensor_name);
        } else {
          if (!bwq->block_shape.empty()) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Blockwise block_shape needs a scales_tensor_name: inline "
                "scales are written for block_size only. ",
                DebugInfo(tensor)));
          }
          // Block quantization scales and zero points are passed as tensors.
          // Deduplicate scale buffers across subgraphs sharing the same
          // quantized weight tensor. Key by Quantization::id() (monotonic,
          // never reused) so released graphs cannot collide without retaining
          // Quantization instances in ModelFactory.
          std::shared_ptr<Buffer>& scale_buffer =
              blockwise_scale_buffers_[tensor_info.quantization->id()];
          if (!scale_buffer) {
            auto allocated =
                OwningCpuBuffer::Allocate<Type::kFP16>(bwq->scales.size());
            absl::c_copy(bwq->scales, allocated->Span<fp16_t>().begin());
            scale_buffer = std::move(allocated);
          }
          auto [it, inserted] =
              buffers_.insert({scale_buffer, BufferSerializationInfo{}});
          if (inserted) {
            it->second.index = buffer_list_.size() + 1;
            buffer_list_.push_back(scale_buffer);
          }
          auto scale_tensor = std::make_unique<tflite::TensorT>();
          scale_tensor->shape = {static_cast<int>(bwq->scales.size())};
          scale_tensor->type = tflite::TensorType_FLOAT16;
          scale_tensor->name = absl::StrCat(tensor_info.name, "_scales");
          scale_tensor->buffer = it->second.index;
          subgraph.tensors.push_back(std::move(scale_tensor));
          int scale_tensor_idx = subgraph.tensors.size() - 1;

          int zero_point_tensor_idx = -1;  // Default to 0 zero point.
          if (!bwq->zero_points.IsSymmetric()) {
            const int num_zero_points =
                static_cast<int>(bwq->zero_points.size());
            // Adds the tensor holding the zero points `buffer` of type `type`.
            const auto add_zero_point_tensor = [&](std::shared_ptr<Buffer>
                                                       zp_buffer,
                                                   tflite::TensorType type) {
              auto [it, inserted] =
                  buffers_.insert({zp_buffer, BufferSerializationInfo{}});
              if (inserted) {
                it->second.index = buffer_list_.size() + 1;
                buffer_list_.push_back(zp_buffer);
              }
              auto zp_tensor = std::make_unique<tflite::TensorT>();
              zp_tensor->shape = {num_zero_points};
              zp_tensor->type = type;
              zp_tensor->name = absl::StrCat(tensor_info.name, "_zero_points");
              zp_tensor->buffer = it->second.index;
              subgraph.tensors.push_back(std::move(zp_tensor));
              zero_point_tensor_idx = subgraph.tensors.size() - 1;
            };
            if (const auto float_zps = bwq->zero_points.Data<float>();
                float_zps.ok()) {
              add_zero_point_tensor(
                  OwningCpuBuffer::Copy<Type::kFP32>(*float_zps),
                  tflite::TensorType_FLOAT32);
            } else {
              LRT_TENSOR_ASSIGN_OR_RETURN(
                  const std::vector<int64_t>& int_zps,
                  bwq->zero_points.Data<int64_t>());
              add_zero_point_tensor(OwningCpuBuffer::Copy<Type::kI64>(int_zps),
                                    tflite::TensorType_INT64);
            }
          }

          q_details.scales = scale_tensor_idx;
          q_details.zero_points = zero_point_tensor_idx;
        }
        t.quantization->details.Set(std::move(q_details));
      } else {
        return absl::InvalidArgumentError(
            "Unsupported quantization type for TFLite serialization.");
      }
    }
  }

  if (!named_scale_refs.empty()) {
    // Tensor names are not unique: a name resolves to the first tensor that
    // has it.
    absl::flat_hash_map<absl::string_view, int> tensor_index_by_name;
    for (size_t j = 0; j < subgraph.tensors.size(); ++j) {
      tensor_index_by_name.try_emplace(subgraph.tensors[j]->name,
                                       static_cast<int>(j));
    }
    for (const auto& [tensor_index, scales_name] : named_scale_refs) {
      const auto it = tensor_index_by_name.find(scales_name);
      if (it == tensor_index_by_name.end()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Blockwise scales tensor '", scales_name,
                         "' is not a tensor of this subgraph."));
      }
      subgraph.tensors[tensor_index]
          ->quantization->details.AsBlockwiseQuantization()
          ->scales = it->second;
    }
  }

  // Emit explicit outputs in exact caller order (required for positional
  // binding of multi-output StableHLO composite decompositions), followed by
  // any implicit sink outputs.
  auto append_output = [&](graph::Tensor& out_tensor) -> absl::Status {
    auto it = tensors_.find(out_tensor);
    if (it == tensors_.end()) {
      return absl::InternalError(absl::StrCat(
          "Output tensor was not explored: ", DebugInfo(out_tensor)));
    }
    const int32_t out_idx = it->second.index;
    subgraph.outputs.push_back(out_idx);
    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & tensor_info,
                                GetInfo(out_tensor));
    if (tensor_info.name.empty()) {
      tensor_info.name = absl::StrCat("unnamed_output_", unnamed_output_idx++);
      subgraph.tensors[out_idx]->name = tensor_info.name;
    }
    return absl::OkStatus();
  };
  subgraph.outputs.reserve(requested_outputs_.size() + implicit_outputs.size());
  for (graph::Tensor& out_tensor : requested_outputs_) {
    LRT_TENSOR_RETURN_IF_ERROR(append_output(out_tensor));
  }
  for (graph::Tensor& out_tensor : implicit_outputs) {
    LRT_TENSOR_RETURN_IF_ERROR(append_output(out_tensor));
  }

  // Record scope boundary tensor references for this subgraph and assign
  // hierarchical scope-qualified names to unnamed intermediate tensors in the
  // FlatBuffer (`t.name`) without mutating `tensor_info.name`.
  absl::flat_hash_map<graph::Tensor, std::string> scope_boundary_names;
  for (SerializedScopeRecord& rec : serialized_scopes_) {
    std::vector<std::string> roles;
    roles.reserve(rec.ptr->boundary_tensors.size());
    for (const auto& [role, _] : rec.ptr->boundary_tensors) {
      roles.push_back(role);
    }
    std::sort(roles.begin(), roles.end());
    for (const std::string& role : roles) {
      std::optional<graph::Tensor> bt = rec.ptr->GetBoundaryTensor(role);
      if (!bt.has_value()) continue;
      auto it = tensors_.find(*bt);
      if (it == tensors_.end()) continue;
      const int tidx = it->second.index;
      if (tidx < 0) continue;
      rec.boundaries.push_back(SerializedBoundaryRef{
          .subgraph_index = current_subgraph_idx,
          .role = role,
          .tensor_index = static_cast<uint32_t>(tidx),
      });
      scope_boundary_names.try_emplace(
          *bt, absl::StrCat(rec.ptr->FullPath(), "/", role));
    }
  }
  for (const auto& [tensor, build_info] : tensors_) {
    if (build_info.index < 0 ||
        static_cast<size_t>(build_info.index) >= subgraph.tensors.size()) {
      continue;
    }
    tflite::TensorT& t = *subgraph.tensors[build_info.index];
    if (!t.name.empty()) continue;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::shared_ptr<const graph::Operation> producer,
        GetProducer(tensor), _ << DebugInfo(tensor));
    if (producer != nullptr && producer->scope != nullptr) {
      if (auto bit = scope_boundary_names.find(tensor);
          bit != scope_boundary_names.end()) {
        t.name = bit->second;
      } else {
        const int ord = op_ordinal_in_scope[producer.get()];
        t.name = absl::StrCat(producer->scope->FullPath(), "/",
                              producer->GetName(), "_", ord, ":", tensor.index);
      }
      subgraph_scope_infos_[current_subgraph_idx]
          .auto_named_tensor_indices.push_back(
              static_cast<uint32_t>(build_info.index));
    }
  }

  // Maps `(builtin_code, custom_code)` to its index in `model.operator_codes`.
  absl::flat_hash_map<std::pair<tflite::BuiltinOperator, std::string>, int>
      operator_codes;
  for (const graph::Operation* operation : execution_plan_) {
    subgraph_scope_infos_[current_subgraph_idx].op_scope_ids.push_back(
        GetOrRegisterScopeId(operation->scope));
    // [[maybe_unused]] OpSerializationInfo& build_info =
    // operations_[operation];

    const auto* tflite_op = operation->GetExtension<graph::TfLiteOperation>();
    if (tflite_op == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Operation ", operation->GetName(),
                       " does not implement TfLiteOperation."));
    }

    if (auto composite_or = const_cast<graph::Operation*>(operation)
                                ->As<graph::StableHLOCompositeOperation>();
        composite_or.ok()) {
      graph::StableHLOCompositeOperation& composite = composite_or.value();
      if (composite.decomposition_outputs.empty()) {
        return absl::FailedPreconditionError(
            "StableHLO composite has no decomposition outputs.");
      }
      std::vector<TensorHandle> decomposition_outputs;
      decomposition_outputs.reserve(composite.decomposition_outputs.size());
      for (const graph::Tensor& output : composite.decomposition_outputs) {
        decomposition_outputs.emplace_back(output);
      }
      std::vector<TensorHandle> decomposition_inputs;
      decomposition_inputs.reserve(composite.decomposition_inputs.size());
      for (const graph::Tensor& input : composite.decomposition_inputs) {
        decomposition_inputs.emplace_back(input);
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          composite.decomposition_subgraph_index,
          AddSubgraphInternal(std::move(decomposition_inputs),
                              std::move(decomposition_outputs),
                              ImplicitOutputPolicy::kOmit));
      model_.subgraphs[composite.decomposition_subgraph_index]->name =
          absl::StrCat(composite.name, ".impl_",
                       composite.decomposition_subgraph_index);
    }

    LRT_TENSOR_ASSIGN_OR_RETURN(graph::TfLiteOpBuildInfo build_info,
                                tflite_op->ToTfLite(*operation));

    std::string custom_code;
    if (build_info.builtin_code == tflite::BuiltinOperator_CUSTOM &&
        build_info.custom_code != nullptr) {
      custom_code = *build_info.custom_code;
    }
    auto [it, inserted] = operator_codes.emplace(
        std::make_pair(build_info.builtin_code, custom_code), -1);
    if (inserted) {
      it->second = model_.operator_codes.size();
      model_.operator_codes.push_back(
          std::make_unique<tflite::OperatorCodeT>());
      tflite::OperatorCodeT& operator_code = *model_.operator_codes.back();
      operator_code.builtin_code = build_info.builtin_code;
      operator_code.deprecated_builtin_code =
          static_cast<int8_t>(std::min<int32_t>(
              build_info.builtin_code,
              tflite::BuiltinOperator_PLACEHOLDER_FOR_GREATER_OP_CODES));
      if (build_info.builtin_code == tflite::BuiltinOperator_CUSTOM) {
        operator_code.custom_code = std::move(custom_code);
      }
    }
    subgraph.operators.push_back(std::make_unique<tflite::OperatorT>());
    tflite::OperatorT& op = *subgraph.operators.back();
    op.opcode_index = it->second;
    if (build_info.builtin_options.has_value()) {
      op.builtin_options = *build_info.builtin_options;
    }
    if (build_info.builtin_options_2.has_value()) {
      op.builtin_options_2 = std::move(*build_info.builtin_options_2);
    }
    if (build_info.builtin_code == tflite::BuiltinOperator_CUSTOM) {
      if (build_info.custom_options != nullptr) {
        op.custom_options = *build_info.custom_options;
      }
    }
    const auto& inputs =
        build_info.inputs.empty() ? operation->inputs : build_info.inputs;
    for (const auto& input : inputs) {
      const TensorSerializationInfo& info = tensors_[input];
      op.inputs.push_back(info.index);
    }
    std::shared_ptr<graph::TensorGroup> outputs_group =
        operation->outputs_group.lock();
    if (!outputs_group) {
      return absl::FailedPreconditionError(
          "Operation output group pointer is null.");
    }
    for (size_t o = 0; o < outputs_group->tensor_infos.size(); ++o) {
      const TensorSerializationInfo& info =
          tensors_[{.group = outputs_group, .index = o}];
      op.outputs.push_back(info.index);
    }
  }

  // Note: We have to defer setting the buffers' info until we write the file.
  // This is because the data will be appended after the flatbuffer. We need
  // to make sure that we have the final size of the flatbuffer to compute
  // their offsets.
  //
  // We're not sure that this is finished as other subgraphs could be added to
  // the builder.
  model_.buffers.reserve(buffer_list_.size() + 1);
  for (size_t i = model_.buffers.size(); i < buffer_list_.size() + 1; ++i) {
    model_.buffers.push_back(std::make_unique<tflite::BufferT>());
    auto& buffer_serialization_info = buffers_[buffer_list_[i - 1]];
    // If buffer is external, set offset/size to 0 and let the builder not
    // include them in the final buffer.
    if (buffer_serialization_info.external_buffer_id.has_value()) {
      model_.buffers.back()->offset = 0;
      model_.buffers.back()->size = 0;
    } else {
      model_.buffers.back()->offset = kFlatbufferPlaceholderValue;
      model_.buffers.back()->size = kFlatbufferPlaceholderValue;
    }
  }

  return absl::OkStatus();
}

static size_t Align(size_t value, size_t alignment) {
  size_t misalign = value % alignment;
  return misalign ? value + (alignment - misalign) : value;
}

// Updates the FINISHED flatbuffer builder TFLite buffer data with the
// corresponding sizes and offsets.
absl::Status ModelFactory::UpdateBufferData(
    flatbuffers::FlatBufferBuilder& fbb) {
  allocation_size_ = fbb.GetSize();

  auto* model = tflite::GetMutableModel(fbb.GetBufferPointer());
  if (!model) {
    return absl::InternalError(
        "Could not build a model from the flatbuffer builder..");
  }

  auto* const buffers = model->buffers();
  if (!buffers) {
    return absl::InternalError(
        "Could not get buffers from the flatbuffer builder.");
  }

  auto current_buffer = buffer_list_.begin();
  for (size_t i = 1; i < buffers->size(); ++i, ++current_buffer) {
    BufferSerializationInfo& buffer_build_info = buffers_[*current_buffer];
    if (buffer_build_info.external_buffer_id.has_value() ||
        buffer_build_info.inline_data) {
      continue;  // Stored outside the appended buffer region.
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(const size_t buffer_size,
                                current_buffer->get()->ByteSize());
    tflite::Buffer* fbb_buffer = buffers->GetMutableObject(i);
    allocation_size_ =
        Align(allocation_size_, kFlatbufferAppendedDataAlignment);
    buffer_build_info.serialization_offset = allocation_size_;
    fbb_buffer->mutate_offset(allocation_size_);
    fbb_buffer->mutate_size(buffer_size);
    allocation_size_ += buffer_size;
  }
  return absl::OkStatus();
}

void ModelFactory::PrepareBufferData() {
  if (!serialized_scopes_.empty() && !scopes_metadata_serialized_) {
    scopes_metadata_serialized_ = true;
    const std::vector<uint8_t> encoded = EncodeScopesMetadata();
    auto meta_buf = OwningCpuBuffer::Copy(
        reinterpret_cast<const char*>(encoded.data()), encoded.size());
    auto [it, inserted] =
        buffers_.insert({meta_buf, BufferSerializationInfo{}});
    if (inserted) {
      it->second.index = buffer_list_.size() + 1;
      it->second.inline_data = true;
      buffer_list_.push_back(meta_buf);
      model_.buffers.push_back(std::make_unique<tflite::BufferT>());
    }
    auto meta = std::make_unique<tflite::MetadataT>();
    meta->name = std::string(kLiteRtGraphScopesMetadataKey);
    meta->buffer = it->second.index;
    model_.metadata.push_back(std::move(meta));
  }
  for (const auto& [buffer, build_info] : buffers_) {
    tflite::BufferT& flatbuffer = *model_.buffers[build_info.index];
    if (build_info.external_buffer_id.has_value()) {
      flatbuffer.data.clear();
      flatbuffer.offset = 0;
      flatbuffer.size = 0;
    } else if (build_info.inline_data) {
      LockedBufferSpan<const uint8_t> data =
          buffer.get()->Lock().As<const uint8_t>();
      flatbuffer.data.assign(data.begin(), data.end());
      flatbuffer.offset = 0;
      flatbuffer.size = 0;
    } else {
      flatbuffer.data.clear();
      flatbuffer.offset = kFlatbufferPlaceholderValue;
      flatbuffer.size = kFlatbufferPlaceholderValue;
    }
  }
}

absl::Status ModelFactory::WriteBufferData(std::ofstream& output_file) {
  if (!output_file) {
    return absl::InternalError(
        "Can't write buffer data to an invalid output file handle.");
  }
  for (const auto& [buffer, build_info] : buffers_) {
    if (build_info.external_buffer_id.has_value() || build_info.inline_data) {
      continue;  // Stored outside the appended buffer region.
    }
    LockedBufferSpan<const char> data = buffer.get()->Lock().As<const char>();
    output_file.seekp(build_info.serialization_offset);
    output_file.write(data.data(), data.size());
    if (!output_file) {
      return absl::InternalError(
          "Failed to write tensor buffer data to output file.");
    }
  }
  // Extend the file to make sure that the last tensor buffer has at least
  // `kFbTailPadding` extra bytes.
  output_file.seekp(0, std::ios_base::end);
  const char extra_bytes[kFbTailPadding] = {};
  output_file.write(extra_bytes, kFbTailPadding);
  if (!output_file) {
    return absl::InternalError(
        "Failed to write flatbuffer tail padding to output file.");
  }
  return absl::OkStatus();
}

absl::StatusOr<int> ModelFactory::AddSubgraph(
    std::vector<TensorHandle> outputs) {
  return AddSubgraphInternal(std::move(outputs),
                             ImplicitOutputPolicy::kInclude);
}

absl::StatusOr<int> ModelFactory::AddSubgraphInternal(
    std::vector<TensorHandle> outputs,
    ImplicitOutputPolicy implicit_output_policy) {
  LinkedFlatHashMap<graph::Tensor, TensorSerializationInfo> parent_tensors;
  LinkedFlatHashMap<std::shared_ptr<graph::Operation>, OpSerializationInfo>
      parent_operations;
  std::vector<const graph::Operation*> parent_execution_plan;
  std::vector<graph::Tensor> parent_requested_outputs;
  const ImplicitOutputPolicy parent_implicit_output_policy =
      implicit_output_policy_;
  tensors_.swap(parent_tensors);
  operations_.swap(parent_operations);
  execution_plan_.swap(parent_execution_plan);
  requested_outputs_.swap(parent_requested_outputs);
  implicit_output_policy_ = implicit_output_policy;

  const auto restore_parent_state = [&]() {
    tensors_.swap(parent_tensors);
    operations_.swap(parent_operations);
    execution_plan_.swap(parent_execution_plan);
    requested_outputs_.swap(parent_requested_outputs);
    implicit_output_policy_ = parent_implicit_output_policy;
  };

  absl::Status status = Explore(std::move(outputs));
  if (!status.ok()) {
    restore_parent_state();
    return status;
  }
  const int subgraph_index = model_.subgraphs.size();
  status = Build();
  restore_parent_state();
  if (!status.ok()) {
    return status;
  }
  return subgraph_index;
}

absl::StatusOr<int> ModelFactory::AddSubgraph(
    std::vector<TensorHandle> inputs, std::vector<TensorHandle> outputs) {
  return AddSubgraphInternal(std::move(inputs), std::move(outputs),
                             ImplicitOutputPolicy::kInclude);
}

absl::StatusOr<int> ModelFactory::AddSubgraphInternal(
    std::vector<TensorHandle> inputs, std::vector<TensorHandle> outputs,
    ImplicitOutputPolicy implicit_output_policy) {
  std::vector<std::string> input_names;
  input_names.reserve(inputs.size());
  for (const TensorHandle& input : inputs) {
    if (input.GetName().empty()) {
      return absl::InvalidArgumentError(
          "Explicit subgraph inputs must have names.");
    }
    input_names.emplace_back(input.GetName());
  }

  const size_t num_explicit_outputs = outputs.size();
  outputs.insert(outputs.end(), inputs.begin(), inputs.end());
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int subgraph_index,
      AddSubgraphInternal(std::move(outputs), implicit_output_policy));

  tflite::SubGraphT& subgraph = *model_.subgraphs[subgraph_index];
  std::vector<int32_t> ordered_inputs;
  ordered_inputs.reserve(input_names.size());
  for (const std::string& input_name : input_names) {
    auto input_it = std::find_if(
        subgraph.inputs.begin(), subgraph.inputs.end(), [&](int32_t index) {
          return subgraph.tensors[index]->name == input_name;
        });
    if (input_it == subgraph.inputs.end()) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Explicit subgraph input is not a graph input: ", input_name));
    }
    ordered_inputs.push_back(*input_it);
  }
  // Remove only the inputs temporarily appended above for exploration, leaving
  // any pass-through inputs that were requested in `outputs` intact.
  subgraph.outputs.erase(
      subgraph.outputs.begin() + num_explicit_outputs,
      subgraph.outputs.begin() + num_explicit_outputs + input_names.size());
  subgraph.inputs = std::move(ordered_inputs);
  return subgraph_index;
}

absl::Status ModelFactory::AddSignature(std::vector<TensorHandle> outputs,
                                        std::string name) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const int subgraph_index,
                              AddSubgraph(std::move(outputs)));
  return AddSignatureDef(std::move(name), subgraph_index);
}

absl::Status ModelFactory::AddSignature(std::vector<TensorHandle> inputs,
                                        std::vector<TensorHandle> outputs,
                                        std::string name) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int subgraph_index,
      AddSubgraphInternal(std::move(inputs), std::move(outputs),
                          ImplicitOutputPolicy::kOmit));
  return AddSignatureDef(std::move(name), subgraph_index);
}

absl::Status ModelFactory::SetShapeSignature(const TensorHandle& tensor,
                                             Shape shape_signature) {
  LRT_TENSOR_RETURN_IF_ERROR(
      ValidateShapeSignature(tensor.GetRaw(), shape_signature));
  shape_signatures_.insert_or_assign(tensor.GetRaw(),
                                     std::move(shape_signature));
  return absl::OkStatus();
}

absl::Status ModelFactory::AddSignatureDef(std::string name,
                                           int subgraph_index) {
  auto signature_def = std::make_unique<tflite::SignatureDefT>();
  signature_def->signature_key = std::move(name);
  signature_def->subgraph_index = subgraph_index;
  for (const int& input_idx : model_.subgraphs[subgraph_index]->inputs) {
    const std::unique_ptr<tflite::TensorT>& tensor =
        model_.subgraphs[subgraph_index]->tensors[input_idx];
    auto tensor_map = std::make_unique<tflite::TensorMapT>();
    tensor_map->name = tensor->name;
    tensor_map->tensor_index = input_idx;
    signature_def->inputs.emplace_back(std::move(tensor_map));
  }
  for (const int& output_idx : model_.subgraphs[subgraph_index]->outputs) {
    const std::unique_ptr<tflite::TensorT>& tensor =
        model_.subgraphs[subgraph_index]->tensors[output_idx];
    auto tensor_map = std::make_unique<tflite::TensorMapT>();
    tensor_map->name = tensor->name;
    tensor_map->tensor_index = output_idx;
    signature_def->outputs.emplace_back(std::move(tensor_map));
  }
  model_.signature_defs.emplace_back(std::move(signature_def));
  return absl::OkStatus();
}

absl::Status ModelFactory::AddExternalBufferMap(
    const ExternalBufferMap& external_buffer_map) {
  for (const auto& [group_name, buffer_infos] : external_buffer_map) {
    auto group = std::make_unique<tflite::ExternalBufferGroupT>();
    group->name = group_name;
    uint32_t group_id = model_.external_buffer_groups.size();
    model_.external_buffer_groups.push_back(std::move(group));
    for (const auto& info : buffer_infos) {
      auto buffer = std::make_unique<tflite::ExternalBufferT>();
      buffer->id = model_.external_buffers.size() + 1;  // ID 0 means no buffer.
      buffer->group = group_id;
      buffer->offset = info.offset;
      buffer->length = info.length;
      tensor_to_external_buffer_id_[info.tensor.GetRaw()] = buffer->id;
      model_.external_buffers.push_back(std::move(buffer));
    }
  }
  return absl::OkStatus();
}

std::optional<uint32_t> ModelFactory::GetExternalBufferId(
    const graph::Tensor& tensor) const {
  auto it = tensor_to_external_buffer_id_.find(tensor);
  if (it == tensor_to_external_buffer_id_.end()) {
    return std::nullopt;
  }
  return it->second;
}

absl::Status ModelFactory::Save(absl::string_view path) {
  PrepareBufferData();
  flatbuffers::FlatBufferBuilder fbb;
  fbb.Finish(tflite::Model::Pack(fbb, &model_), tflite::ModelIdentifier());
  LRT_TENSOR_RETURN_IF_ERROR(UpdateBufferData(fbb));
  std::ofstream output_file(std::string(path),
                            std::ios::binary | std::ios::trunc);
  if (!output_file.is_open()) {
    return absl::InvalidArgumentError("Could not open output file");
  }
  output_file.write(reinterpret_cast<char*>(fbb.GetBufferPointer()),
                    fbb.GetSize());
  if (!output_file) {
    return absl::InternalError("Failed to write flatbuffer header.");
  }
  LRT_TENSOR_RETURN_IF_ERROR(WriteBufferData(output_file));
  output_file.flush();
  output_file.close();
  if (!output_file) {
    return absl::InternalError("Failed to finalize output file.");
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<char>> ModelFactory::CreateFlatbuffer() {
  PrepareBufferData();
  flatbuffers::FlatBufferBuilder fbb;
  fbb.Finish(tflite::Model::Pack(fbb, &model_), tflite::ModelIdentifier());
  LRT_TENSOR_RETURN_IF_ERROR(UpdateBufferData(fbb));

  std::vector<char> fb;
  fb.resize(allocation_size_ + kFbTailPadding);
  std::memcpy(fb.data(), fbb.GetBufferPointer(), fbb.GetSize());
  for (const auto& [buffer, build_info] : buffers_) {
    if (build_info.external_buffer_id.has_value() || build_info.inline_data) {
      continue;
    }
    LockedBufferSpan<const char> data = buffer.get()->Lock().As<const char>();
    std::memcpy(fb.data() + build_info.serialization_offset, data.data(),
                data.size());
  }
  return fb;
}

absl::Status Save(std::vector<TensorHandle> outputs, absl::string_view path) {
  ModelFactory serialization;
  LRT_TENSOR_RETURN_IF_ERROR(serialization.AddSubgraph(std::move(outputs)));
  LRT_TENSOR_RETURN_IF_ERROR(serialization.Save(path));
  return absl::OkStatus();
}

absl::Status Save(std::vector<TensorHandle> outputs, std::vector<char>& fb) {
  ModelFactory serialization;
  LRT_TENSOR_RETURN_IF_ERROR(serialization.AddSubgraph(std::move(outputs)));
  LRT_TENSOR_ASSIGN_OR_RETURN(auto fb_temp, serialization.CreateFlatbuffer());
  fb.insert(fb.end(), fb_temp.begin(), fb_temp.end());
  return absl::OkStatus();
}

absl::Status Run(std::vector<TensorHandle> outputs) {
  ModelFactory serialization;
  LRT_TENSOR_RETURN_IF_ERROR(serialization.AddSubgraph(outputs));
  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<char> fb,
                              serialization.CreateFlatbuffer());
  auto model_ptr =
      tflite::FlatBufferModel::BuildFromBuffer(fb.data(), fb.size());
  if (!model_ptr) {
    return absl::InternalError(
        "Could not build a model from the generated flatbuffer.");
  }
  std::unique_ptr<tflite::Interpreter> interpreter;
  tflite::ops::builtin::BuiltinOpResolverWithoutDefaultDelegates resolver;
  LRT_TENSOR_RETURN_IF_ERROR(tflite::InterpreterBuilder(*model_ptr, resolver)(
                                 &interpreter) == kTfLiteOk)
      << "Failed to build the interpreter";
  if (!interpreter) {
    return absl::InternalError("Failed to create the interpreter.");
  }

  // We rely on the fact that setting an input tensor buffer will not make it an
  // input to the model (since it's a constant buffer).
  if (!interpreter->inputs().empty()) {
    return absl::FailedPreconditionError(
        "To eagerly run a model, all the inputs must have an associated "
        "buffer.");
  }

  LRT_TENSOR_RETURN_IF_ERROR(interpreter->AllocateTensors() == kTfLiteOk)
      << "Failed to allocate tensors";
  LRT_TENSOR_RETURN_IF_ERROR(interpreter->Invoke() == kTfLiteOk)
      << "Failed to invoke interpreter";

  for (const int output_idx : interpreter->outputs()) {
    const TfLiteTensor* const output = interpreter->tensor(output_idx);
    for (TensorHandle& output_tensor : outputs) {
      if (output_tensor.GetName() == output->name) {
        LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & info,
                                    GetInfo(output_tensor.GetRaw()));
        LRT_TENSOR_ASSIGN_OR_RETURN(info.type, FromTfLite(output->type));
        info.shape.assign(output->dims->data,
                          output->dims->data + output->dims->size);
        info.buffer =
            OwningCpuBuffer::Copy(output->data.raw_const, output->bytes);
        break;
      }
    }
  }

  return absl::OkStatus();
}

using TfLiteOps = std::tuple<
    graph::AddOperation, graph::SubOperation, graph::MulOperation,
    graph::DivOperation, graph::AbsOperation, graph::ReluOperation,
    graph::Relu6Operation, graph::ReluN1To1Operation, graph::ZerosLikeOperation,
    graph::Relu0To1Operation, graph::LeakyReluOperation, graph::EluOperation,
    graph::ClampOperation, graph::HardSwishOperation, graph::PReluOperation,
    graph::L2NormalizationOperation, graph::SquareOperation,
    graph::RsqrtOperation, graph::PowOperation, graph::NegOperation,
    graph::PadOperation, graph::PadV2Operation, graph::SqrtOperation,
    graph::ExpOperation, graph::LogOperation, graph::CeilOperation,
    graph::FloorOperation, graph::FloorDivOperation, graph::FloorModOperation,
    graph::SignOperation, graph::RoundOperation, graph::SoftmaxOperation,
    graph::LogSoftmaxOperation, graph::SumOperation,
    graph::BatchMatMulOperation, graph::FullyConnectedOperation,
    graph::ConcatenationOperation, graph::PackOperation, graph::UnpackOperation,
    graph::SplitOperation, graph::TransposeOperation, graph::TileOperation,
    graph::GeluOperation, graph::CastOperation, graph::SelectOperation,
    graph::SelectV2Operation, graph::SliceOperation,
    graph::EmbeddingLookupOperation, graph::CustomOperation,
    graph::StableHLOCompositeOperation, graph::TopKOperation,
    graph::CumsumOperation, graph::ReverseOperation, graph::DequantizeOperation,
    graph::SpaceToDepthOperation, graph::DepthToSpaceOperation,
    graph::GatherOperation, graph::GatherNdOperation, graph::OneHotOperation,
    graph::AveragePool2DOperation, graph::MaxPool2DOperation,
    graph::Conv2DOperation, graph::DepthwiseConv2DOperation,
    graph::TransposeConvOperation, graph::TransposeConv2DOperation,
    graph::LstmOperation, graph::ArgMaxOperation, graph::LogisticOperation,
    graph::DynamicUpdateSliceOperation, graph::TanhOperation,
    graph::LessOperation, graph::LessEqualOperation, graph::GreaterOperation,
    graph::GreaterEqualOperation, graph::NotEqualOperation,
    graph::EqualOperation, graph::MinimumOperation, graph::MaximumOperation,
    graph::LogicalAndOperation, graph::LogicalOrOperation,
    graph::LogicalNotOperation, graph::BitwiseXorOperation,
    graph::RightShiftOperation, graph::CosOperation, graph::SinOperation,
    graph::ReshapeOperation, graph::SqueezeOperation,
    graph::ExpandDimsOperation, graph::QuantizeOperation,
    graph::ReduceMaxOperation, graph::MeanOperation, graph::ProbeOperation,
    graph::IdentityOperation, graph::ResizeBilinearOperation,
    graph::ResizeNearestNeighborOperation,
    graph::NonMaxSuppressionV5Operation>;

void TfLiteMixinRegistrar::Register(std::shared_ptr<graph::Operation> op) {
  graph::RegisterMixin<TfLiteMixinTag, TfLiteOps>(op);
}

}  // namespace litert::tensor
