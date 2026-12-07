// Copyright 2024 Google LLC.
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

#include "litert/core/model/model_load.h"

#include <algorithm>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/build_stamp.h"
#if !defined(LITERT_NO_BUILTIN_OPS)
#include "litert/core/dispatch_op_schema.h"
#endif  // !defined(LITERT_NO_BUILTIN_OPS)
#include "litert/core/model/buffer_manager.h"
#include "litert/core/model/flatbuffer_to_litert.h"
#include "litert/core/model/model.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "tflite/converter/allocation.h"
#include "tflite/converter/core/model_builder_base.h"
#include "tflite/core/api/error_reporter.h"
#include "tflite/schema/schema_generated.h"

namespace litert::internal {
namespace {

// Provides a view of model-level resources when constructing litert graph.
class FlatbufferContext {
 public:
  using LiteRtBufferId = uint32_t;
  using TflBufferInd = uint32_t;
  using BufferIdMap = absl::flat_hash_map<TflBufferInd, LiteRtBufferId>;

  FlatbufferContext(const FlatbufferWrapper& tfl_flatbuffer,
                    BufferManager* buffer_manager)
      : tfl_flatbuffer_(tfl_flatbuffer), buffer_manager_(buffer_manager) {}

#if !defined(LITERT_NO_BUILTIN_OPS)
  Expected<void> SetOpCode(LiteRtOpT& litert_op, uint32_t ind) {
    if (!PackedModel()->operator_codes() ||
        ind >= PackedModel()->operator_codes()->size()) {
      LITERT_LOG(LITERT_ERROR, "Operator code index out of range");
      return Error(kLiteRtStatusErrorInvalidFlatbuffer);
    }
    const auto* code = PackedModel()->operator_codes()->Get(ind);
    if (code == nullptr) {
      return Error(kLiteRtStatusErrorInvalidFlatbuffer);
    }
    const int32_t builtin_code = code->builtin_code();
    const int32_t dep_code = code->deprecated_builtin_code();
    const int32_t resolved_code = std::max(dep_code, builtin_code);
    if (builtin_code < 0 || resolved_code < 0 ||
        resolved_code > static_cast<int32_t>(kLiteRtOpCodeMaxValue) ||
        (dep_code < 0 && static_cast<int8_t>(builtin_code) !=
                             code->deprecated_builtin_code())) {
      LITERT_LOG(LITERT_ERROR,
                 "Invalid operator code: builtin_code=%d, "
                 "deprecated_builtin_code=%d",
                 builtin_code, dep_code);
      return Error(kLiteRtStatusErrorInvalidFlatbuffer);
    }
    litert_op.SetOpCode(static_cast<LiteRtOpCode>(resolved_code));
    if (code->custom_code()) {
      litert_op.SetCustomCode(code->custom_code()->str());
    }
    litert::internal::SetTflOpCodeInd(litert_op, ind);
    return {};
  }
#endif  // !defined(LITERT_NO_BUILTIN_OPS)

  // Get the buffer at the given index in the tflite model.
  Expected<const TflPackedBuffer*> GetTflBuffer(uint32_t ind) const {
    const auto* packed_model = tfl_flatbuffer_.PackedModel();
    if (!packed_model->buffers() || ind >= packed_model->buffers()->size()) {
      LITERT_LOG(LITERT_ERROR, "Buffer index out of range");
      return Error(kLiteRtStatusErrorInvalidArgument);
    }
    const auto* buf = packed_model->buffers()->Get(ind);
    if (buf == nullptr) {
      return Error(kLiteRtStatusErrorInvalidFlatbuffer);
    }
    return buf;
  }

  BufferManager* GetBufferManager() { return buffer_manager_; }

  const uint8_t* AllocBase() const { return tfl_flatbuffer_.AllocBase(); }
  size_t AllocSize() const { return tfl_flatbuffer_.Buf().Size(); }

  const TflPackedModel* PackedModel() const {
    return tfl_flatbuffer_.PackedModel();
  }

  BufferIdMap& RegisteredTflBufferIds() { return registered_tfl_buffer_ids_; }

  // The litert buffer registered for each external buffer id, so tensors that
  // share an external constant share its buffer.
  BufferIdMap& RegisteredExternalBufferIds() {
    return registered_external_buffer_ids_;
  }

  // The external buffer with the given id (Tensor.external_buffer), if the
  // model declares one.
  Expected<const ::tflite::ExternalBuffer*> GetExternalBuffer(
      uint32_t external_buffer_id) {
    if (!external_buffers_indexed_) {
      external_buffers_indexed_ = true;
      if (const auto* buffers = PackedModel()->external_buffers()) {
        for (const auto* buffer : *buffers) {
          if (buffer != nullptr) {
            external_buffers_.emplace(buffer->id(), buffer);
          }
        }
      }
    }
    if (auto it = external_buffers_.find(external_buffer_id);
        it != external_buffers_.end()) {
      return it->second;
    }
    LITERT_LOG(LITERT_ERROR, "Tensor refers to unknown external buffer %u",
               external_buffer_id);
    return Error(kLiteRtStatusErrorInvalidFlatbuffer);
  }

 private:
  const FlatbufferWrapper& tfl_flatbuffer_;
  BufferManager* buffer_manager_;
  BufferIdMap registered_tfl_buffer_ids_;
  BufferIdMap registered_external_buffer_ids_;
  bool external_buffers_indexed_ = false;
  absl::flat_hash_map<uint32_t, const ::tflite::ExternalBuffer*>
      external_buffers_;
};

bool IsRangeInAllocation(size_t offset, size_t size, size_t allocation_size) {
  return offset <= allocation_size && size <= allocation_size - offset;
}

class SilentErrorReporter : public tflite::ErrorReporter {
 public:
  int Report(const char* format, va_list args) override { return 0; }
};

bool IsAbsolutePath(absl::string_view path) {
  if (path.empty()) {
    return false;
  }
#if defined(_WIN32)
  if (path.size() >= 2 && path[1] == ':' &&
      ((path[0] >= 'A' && path[0] <= 'Z') ||
       (path[0] >= 'a' && path[0] <= 'z'))) {
    return true;
  }
  if (path.size() >= 2 && (path[0] == '\\' || path[0] == '/') &&
      (path[1] == '\\' || path[1] == '/')) {
    return true;
  }
  return path[0] == '\\' || path[0] == '/';
#else
  return path[0] == '/';
#endif
}

#if !defined(LITERT_NO_BUILTIN_OPS)
LiteRtStatus UnpackOp(FlatbufferContext& context, LiteRtSubgraphT& parent,
                      const TflPackedOp& tfl_op, LiteRtOpT& litert_op,
                      size_t op_index) {
  // I/O TENSORS

  if (tfl_op.intermediates() && !tfl_op.intermediates()->empty()) {
    // TODO: b/365299994 - Support intermediates.
    LITERT_LOG(LITERT_ERROR, "Intermediate tensors not yet supported.");
    return kLiteRtStatusErrorUnsupported;
  }

  if (tfl_op.mutating_variable_inputs() &&
      !tfl_op.mutating_variable_inputs()->empty()) {
    // TODO: b/365299994 - Support mutating variable inputs.
    LITERT_LOG(LITERT_ERROR, "Mutating variable inputs not yet supported.");
    return kLiteRtStatusErrorUnsupported;
  }

  const auto num_inputs = tfl_op.inputs() ? tfl_op.inputs()->size() : 0;
  for (auto i = 0; i < num_inputs; ++i) {
    const auto input_ind = tfl_op.inputs()->Get(i);
    // Skipping optional input tensor.
    if (input_ind == -1) {
      continue;
    }
    if (input_ind < 0 ||
        static_cast<size_t>(input_ind) >= parent.Tensors().size()) {
      LITERT_LOG(LITERT_ERROR,
                 "flatbuffer model has invalid op input index: %d", input_ind);
      return kLiteRtStatusErrorInvalidFlatbuffer;
    }
    AttachInput(&parent.Tensor(input_ind), litert_op);
  }

  const auto num_outputs = tfl_op.outputs() ? tfl_op.outputs()->size() : 0;
  for (auto i = 0; i < num_outputs; ++i) {
    const auto output_ind = tfl_op.outputs()->Get(i);
    if (output_ind < 0 ||
        static_cast<size_t>(output_ind) >= parent.Tensors().size()) {
      LITERT_LOG(LITERT_ERROR,
                 "flatbuffer model has invalid op output index: %d",
                 output_ind);
      return kLiteRtStatusErrorInvalidFlatbuffer;
    }
    AttachOutput(&parent.Tensor(output_ind), litert_op);
  }

  // OPTIONS

  const auto* custom_opts = tfl_op.custom_options();
  if (custom_opts) {
    litert_op.SetCustomOptions(custom_opts->data(), custom_opts->size());
  } else if (tfl_op.large_custom_options_offset() > 1) {
    const uint64_t offset = tfl_op.large_custom_options_offset();
    const uint64_t size = tfl_op.large_custom_options_size();
    const size_t alloc_size = context.AllocSize();
    if (offset > alloc_size || size > alloc_size - offset) {
      LITERT_LOG(LITERT_ERROR,
                 "Custom option offset out of bounds: offset=%lu, size=%lu, "
                 "alloc_size=%zu",
                 static_cast<unsigned long>(offset),
                 static_cast<unsigned long>(size), alloc_size);
      return kLiteRtStatusErrorInvalidFlatbuffer;
    }
    litert_op.SetCustomOptions(context.AllocBase() + offset, size);
  }

  // TODO figure out how to parse builtins with the packed flatbuffer api.
  TflOpPtr tfl_op_ptr(tfl_op.UnPack());
  litert::internal::SetTflOptions(litert_op,
                                  std::move(tfl_op_ptr->builtin_options));
  litert::internal::SetTflOptions2(litert_op,
                                   std::move(tfl_op_ptr->builtin_options_2));

  // OP CODE

  LITERT_RETURN_IF_ERROR(context.SetOpCode(litert_op, tfl_op.opcode_index()));
  litert_op.SetOpIndex(op_index);

  return kLiteRtStatusOk;
}
#endif  // !defined(LITERT_NO_BUILTIN_OPS)

struct TflBufferContext {
  BufferRef<uint8_t> buffer;
  // Is buffer appended to the flatbuffer?
  bool is_external;
};

Expected<TflBufferContext> ReadBuffer(FlatbufferContext& context,
                                      uint32_t buffer_ind) {
  auto buffer = context.GetTflBuffer(buffer_ind);
  if (!buffer) {
    return buffer.Error();
  }

  const auto& tfl_buffer = **buffer;

  if (tfl_buffer.offset() != 0) {
    // Data is appended to the end of the flatbuffer.

    const auto* alloc_base = context.AllocBase();
    const auto offset = tfl_buffer.offset();
    const auto size = tfl_buffer.size();
    if (!IsRangeInAllocation(offset, size, context.AllocSize())) {
      LITERT_LOG(LITERT_ERROR,
                 "flatbuffer model has invalid external buffer range: offset "
                 "%zu, size %zu, allocation size %zu",
                 offset, size, context.AllocSize());
      return Error(kLiteRtStatusErrorInvalidFlatbuffer);
    }

    return TflBufferContext{BufferRef<uint8_t>(alloc_base + offset, size),
                            true};
  } else if (tfl_buffer.data()) {
    // Data is in the flatbuffer.

    const auto* start = tfl_buffer.data()->data();
    const auto size = tfl_buffer.data()->size();

    return TflBufferContext{BufferRef<uint8_t>(start, size), false};
  } else {
    return TflBufferContext{};
  }
}

LiteRtStatus UnpackTensor(FlatbufferContext& context, LiteRtSubgraphT& parent,
                          const TflPackedTensor& tfl_tensor,
                          LiteRtTensorT& litert_tensor) {
  const auto buffer_ind = tfl_tensor.buffer();
  if (buffer_ind != 0) {
    auto buffer = ReadBuffer(context, buffer_ind);
    if (!buffer) {
      return buffer.Error().Status();
    }

    auto it = context.RegisteredTflBufferIds().find(buffer_ind);
    if (it != context.RegisteredTflBufferIds().end()) {
      litert_tensor.Weights().SetBufferId(it->second);
    } else {
      BufferContext lrt_buf_ctx;
      lrt_buf_ctx.should_append = buffer->is_external;
      SetWeightsFromUnownedBuffer(litert_tensor.Weights(), buffer->buffer,
                                  lrt_buf_ctx);
      context.RegisteredTflBufferIds()[buffer_ind] =
          litert_tensor.Weights().GetBufferId();
    }
  } else if (const auto external_buffer_id = tfl_tensor.external_buffer();
             external_buffer_id != 0) {
    // A constant stored outside the flatbuffer. The bytes stay empty here: a
    // runtime with the weight source resolves them, and the reference is kept
    // so that serialization re-emits it.
    auto it = context.RegisteredExternalBufferIds().find(external_buffer_id);
    if (it != context.RegisteredExternalBufferIds().end()) {
      litert_tensor.Weights().SetBufferId(it->second);
    } else {
      auto external = context.GetExternalBuffer(external_buffer_id);
      if (!external) {
        return external.Error().Status();
      }
      BufferContext lrt_buf_ctx;
      lrt_buf_ctx.external = ExternalBufferRef{
          (*external)->id(), (*external)->group(), (*external)->offset(),
          (*external)->length(),
          (*external)->packing() ? (*external)->packing()->str()
                                 : std::string()};
      SetWeightsFromUnownedBuffer(litert_tensor.Weights(), BufferRef<uint8_t>(),
                                  lrt_buf_ctx);
      context.RegisteredExternalBufferIds()[external_buffer_id] =
          litert_tensor.Weights().GetBufferId();
    }
  }

  // TENSOR TYPE

  TflTensorType tfl_tensor_type(tfl_tensor.type(), TflShapeInfo(tfl_tensor));
  auto tensor_type = MapTensorType(tfl_tensor_type);
  if (!tensor_type) {
    return tensor_type.Error().Status();
  }

  litert_tensor.SetType(std::move(*tensor_type));

  // QUANTIZATION

  if (tfl_tensor.quantization()) {
    if (IsBlockWiseQuantized(tfl_tensor.quantization())) {
      const auto* details =
          tfl_tensor.quantization()->details_as_BlockwiseQuantization();
      if (!details) {
        LITERT_LOG(LITERT_ERROR, "Malformed blockwise quantization details");
        return kLiteRtStatusErrorInvalidFlatbuffer;
      }
      int scales_tensor_ind = details->scales();
      int zero_points_tensor_ind = details->zero_points();
      int block_size = details->block_size();

      // A non-empty `block_shape` supersedes `block_size`. It has one positive
      // entry per dimension of the tensor.
      absl::Span<const int32_t> block_shape;
      if (const auto* tfl_block_shape = details->block_shape();
          tfl_block_shape != nullptr && !tfl_block_shape->empty()) {
        block_shape = absl::MakeConstSpan(tfl_block_shape->data(),
                                          tfl_block_shape->size());
        const auto ranked = litert_tensor.Ranked();
        const bool matches_rank = !ranked || ranked->layout.rank == 0 ||
                                  ranked->layout.rank == block_shape.size();
        if (!matches_rank || std::any_of(block_shape.begin(), block_shape.end(),
                                         [](int32_t d) { return d <= 0; })) {
          LITERT_LOG(LITERT_ERROR,
                     "Invalid block_shape in blockwise quantization");
          return kLiteRtStatusErrorInvalidFlatbuffer;
        }
        // The block size along the last dimension if that is all the block
        // shape blocks, otherwise 0: a shape that blocks other dimensions must
        // not be mistaken for one that does not.
        block_size = BlockSizeFromBlockShape(block_shape);
      }

      if (scales_tensor_ind < 0 ||
          static_cast<size_t>(scales_tensor_ind) >= parent.Tensors().size()) {
        LITERT_LOG(LITERT_ERROR,
                   "Invalid scales tensor index in blockwise quantization");
        return kLiteRtStatusErrorInvalidFlatbuffer;
      }
      LiteRtTensor scales_tensor = &parent.Tensor(scales_tensor_ind);
      LiteRtTensor zero_points_tensor = nullptr;
      if (zero_points_tensor_ind != -1) {
        if (zero_points_tensor_ind < 0 ||
            static_cast<size_t>(zero_points_tensor_ind) >=
                parent.Tensors().size()) {
          LITERT_LOG(
              LITERT_ERROR,
              "Invalid zero_points tensor index in blockwise quantization");
          return kLiteRtStatusErrorInvalidFlatbuffer;
        }
        zero_points_tensor = &parent.Tensor(zero_points_tensor_ind);
      }

      litert_tensor.SetQarams(MakeBlockWiseQuantization(
          scales_tensor, zero_points_tensor, block_size));
      litert_tensor.SetBlockShape(block_shape);
    } else {
      auto quantization = MapQuantization(tfl_tensor.quantization());
      if (!quantization) {
        return quantization.Error().Status();
      }
      litert_tensor.SetQarams(std::move(*quantization));
    }
  }

  // MISC

  if (tfl_tensor.name()) {
    litert_tensor.SetName(tfl_tensor.name()->str());
  }

  if (tfl_tensor.is_variable()) {
    // TODO: b/365299994 - Support variable tensors.
    LITERT_LOG(LITERT_ERROR, "Variable tensors not yet supported.");
    return kLiteRtStatusErrorUnsupported;
  }

  if (tfl_tensor.variant_tensors() && !tfl_tensor.variant_tensors()->empty()) {
    // TODO: b/365299994 - Support variant tensors.
    LITERT_LOG(LITERT_ERROR, "Variant tensors not yet supported.");
    return kLiteRtStatusErrorUnsupported;
  }

  if (tfl_tensor.sparsity() != nullptr) {
    // TODO: b/365299994 - Support sparsity tensors.
    LITERT_LOG(LITERT_WARNING,
               "Sparsity tensors may not yet be fully supported.");
  }

  return kLiteRtStatusOk;
}

LiteRtStatus UnpackSubgraph(FlatbufferContext& context,
                            const TflPackedSubgraph& tfl_subgraph,
                            LiteRtSubgraphT& litert_subgraph) {
  if (tfl_subgraph.name() != nullptr) {
    litert_subgraph.SetName(tfl_subgraph.name()->str());
  }

  // Emplace all tensors first to resolve potential cross-referencing in
  // blockwise quantization.
  const auto num_tensors =
      tfl_subgraph.tensors() ? tfl_subgraph.tensors()->size() : 0;
  for (auto i = 0; i < num_tensors; ++i) {
    litert_subgraph.EmplaceTensor();
  }

  // Unpack tensors.
  for (auto i = 0; i < num_tensors; ++i) {
    const auto* tfl_tensor = tfl_subgraph.tensors()->Get(i);
    if (tfl_tensor == nullptr) {
      return kLiteRtStatusErrorInvalidFlatbuffer;
    }
    auto& litert_tensor = litert_subgraph.Tensor(i);
    LITERT_RETURN_IF_ERROR(
        UnpackTensor(context, litert_subgraph, *tfl_tensor, litert_tensor));
    litert_tensor.SetTensorIndex(i);
  }

#if !defined(LITERT_NO_BUILTIN_OPS)
  // Unpack ops, pass litert_subgraph so they can look up the new litert
  // tensors.
  const auto num_ops =
      tfl_subgraph.operators() ? tfl_subgraph.operators()->size() : 0;
  for (auto i = 0; i < num_ops; ++i) {
    const auto* tfl_op = tfl_subgraph.operators()->Get(i);
    if (tfl_op == nullptr) {
      return kLiteRtStatusErrorInvalidFlatbuffer;
    }
    LITERT_RETURN_IF_ERROR(UnpackOp(context, litert_subgraph, *tfl_op,
                                    litert_subgraph.EmplaceOp(), i));
  }
#endif  // !defined(LITERT_NO_BUILTIN_OPS)

  // Update subgraph I/O.
  const auto num_inputs =
      tfl_subgraph.inputs() ? tfl_subgraph.inputs()->size() : 0;
  for (auto i = 0; i < num_inputs; ++i) {
    const auto tfl_input_ind = tfl_subgraph.inputs()->Get(i);
    if (tfl_input_ind < 0 ||
        static_cast<size_t>(tfl_input_ind) >= num_tensors) {
      LITERT_LOG(LITERT_ERROR,
                 "flatbuffer model has invalid input index in subgraph: %d",
                 tfl_input_ind);
      return kLiteRtStatusErrorInvalidFlatbuffer;
    }
    litert_subgraph.Inputs().push_back(&litert_subgraph.Tensor(tfl_input_ind));
  }
  const auto num_outputs =
      tfl_subgraph.outputs() ? tfl_subgraph.outputs()->size() : 0;
  for (auto i = 0; i < num_outputs; ++i) {
    const auto tfl_output_ind = tfl_subgraph.outputs()->Get(i);
    if (tfl_output_ind < 0 ||
        static_cast<size_t>(tfl_output_ind) >= num_tensors) {
      LITERT_LOG(LITERT_ERROR,
                 "flatbuffer model has invalid output index in subgraph: %d",
                 tfl_output_ind);
      return kLiteRtStatusErrorInvalidFlatbuffer;
    }
    litert_subgraph.Outputs().push_back(
        &litert_subgraph.Tensor(tfl_output_ind));
  }

  return kLiteRtStatusOk;
}

LiteRtStatus UnpackSignatures(std::vector<TflSignaturePtr>& tfl_signatures,
                              LiteRtModelT& parent) {
  for (auto& tfl_signature : tfl_signatures) {
    if (tfl_signature == nullptr ||
        tfl_signature->subgraph_index >= parent.Subgraphs().size()) {
      LITERT_LOG(LITERT_ERROR,
                 "Signature does not refer to a valid subgraph index.");
      return kLiteRtStatusErrorInvalidArgument;
    }

    auto* litert_subgraph =
        parent.Subgraphs().at(tfl_signature->subgraph_index);

    auto& tfl_inputs = tfl_signature->inputs;
    auto& tfl_outputs = tfl_signature->outputs;

    // Tflite signatures map a tensor index to a name. The input & output
    // indexes of signatures and subgraph are not matched. Models may have extra
    // subgraph inputs not listed in the signature; the downstream alias-lookup
    // handles them via tensor->Name().
    if (tfl_inputs.size() > litert_subgraph->Inputs().size() ||
        tfl_outputs.size() > litert_subgraph->Outputs().size()) {
      LITERT_LOG(LITERT_ERROR,
                 "Signature declares more inputs/outputs than the subgraph");
      return kLiteRtStatusErrorInvalidFlatbuffer;
    }
    if (tfl_inputs.size() != litert_subgraph->Inputs().size() ||
        tfl_outputs.size() != litert_subgraph->Outputs().size()) {
      LITERT_LOG(LITERT_WARNING,
                 "Signature has fewer inputs/outputs than the subgraph "
                 "(extra subgraph tensors will use their tensor names)");
    }

    absl::flat_hash_map<LiteRtTensor, std::string> input_aliases;
    input_aliases.reserve(tfl_inputs.size());
    for (const auto& tfl_input : tfl_inputs) {
      if (tfl_input == nullptr ||
          tfl_input->tensor_index >= litert_subgraph->Tensors().size()) {
        LITERT_LOG(LITERT_ERROR,
                   "Signature input does not refer to a valid tensor index.");
        return kLiteRtStatusErrorInvalidFlatbuffer;
      }
      auto* tensor = litert_subgraph->Tensors().at(tfl_input->tensor_index);
      const std::string& name = tfl_input->name;
      input_aliases[tensor] =
          !name.empty() ? name : std::string(tensor->Name());
    }

    absl::flat_hash_map<LiteRtTensor, std::string> output_aliases;
    output_aliases.reserve(tfl_outputs.size());
    for (const auto& tfl_output : tfl_outputs) {
      if (tfl_output == nullptr ||
          tfl_output->tensor_index >= litert_subgraph->Tensors().size()) {
        LITERT_LOG(LITERT_ERROR,
                   "Signature output does not refer to a valid tensor index.");
        return kLiteRtStatusErrorInvalidFlatbuffer;
      }
      auto* tensor = litert_subgraph->Tensors().at(tfl_output->tensor_index);
      const std::string& name = tfl_output->name;
      output_aliases[tensor] =
          !name.empty() ? name : std::string(tensor->Name());
    }

    // Keep signature input/output names in the same order as the subgraph.
    std::vector<std::string> input_names;
    std::vector<LiteRtTensor> input_tensors;
    input_names.reserve(tfl_inputs.size());
    for (auto& tensor : litert_subgraph->Inputs()) {
      input_names.push_back(input_aliases.contains(tensor)
                                ? input_aliases.at(tensor)
                                : std::string(tensor->Name()));
      input_tensors.push_back(tensor);
    }
    std::vector<std::string> output_names;
    std::vector<LiteRtTensor> output_tensors;
    output_names.reserve(tfl_outputs.size());
    for (auto& tensor : litert_subgraph->Outputs()) {
      output_names.push_back(output_aliases.contains(tensor)
                                 ? output_aliases.at(tensor)
                                 : std::string(tensor->Name()));
      output_tensors.push_back(tensor);
    }

    parent.EmplaceSignature(litert_subgraph, std::move(input_names),
                            std::move(input_tensors), std::move(output_names),
                            std::move(output_tensors),
                            tfl_signature->signature_key);
  }

  if (tfl_signatures.empty() && !parent.Subgraphs().empty()) {
    parent.EmplaceSignature(MakeDefaultSignature(parent.MainSubgraph()));
  }

  return kLiteRtStatusOk;
}

Expected<LiteRtModelT::Ptr> UnpackModel(FlatbufferWrapper&& flatbuffer) {
  auto litert_model = std::make_unique<LiteRtModelT>(std::move(flatbuffer));

  FlatbufferContext context(litert::internal::GetTflFlatbuffer(*litert_model),
                            litert_model->Buffers());
  const auto* packed_model = context.PackedModel();

  if (packed_model->subgraphs()) {
    const auto num_subgraphs = packed_model->subgraphs()->size();
    for (auto i = 0; i < num_subgraphs; ++i) {
      const auto* tfl_subgraph = packed_model->subgraphs()->Get(i);
      if (tfl_subgraph == nullptr) {
        return Error(kLiteRtStatusErrorInvalidFlatbuffer);
      }
      LITERT_RETURN_IF_ERROR(UnpackSubgraph(context, *tfl_subgraph,
                                            litert_model->EmplaceSubgraph()));
    }
  }

  if (const auto* groups = packed_model->external_buffer_groups()) {
    std::vector<std::string> names;
    names.reserve(groups->size());
    for (const auto* group : *groups) {
      names.push_back(group != nullptr && group->name() ? group->name()->str()
                                                        : std::string());
    }
    litert_model->SetExternalBufferGroups(std::move(names));
  }

  // TODO Figure out how to load signatures in packed flatbuffer.
  if (packed_model->signature_defs()) {
    std::vector<TflSignaturePtr> tfl_signatures;
    for (auto i = 0; i < packed_model->signature_defs()->size(); ++i) {
      const auto* tfl_signature = packed_model->signature_defs()->Get(i);
      if (tfl_signature == nullptr) {
        return Error(kLiteRtStatusErrorInvalidFlatbuffer);
      }
      tfl_signatures.push_back(TflSignaturePtr(tfl_signature->UnPack()));
    }
    LITERT_RETURN_IF_ERROR(UnpackSignatures(tfl_signatures, *litert_model));
  } else if (!litert_model->Subgraphs().empty()) {
    litert_model->EmplaceSignature(
        MakeDefaultSignature(litert_model->MainSubgraph()));
  }

  if (packed_model->metadata()) {
    const auto num_metadata = packed_model->metadata()->size();
    for (auto i = 0; i < num_metadata; ++i) {
      const auto* tfl_metadata = packed_model->metadata()->Get(i);
      if (tfl_metadata == nullptr) {
        return Error(kLiteRtStatusErrorInvalidFlatbuffer);
      }
      auto name = tfl_metadata->name() ? tfl_metadata->name()->str() : "";
      const auto buf_id = tfl_metadata->buffer();
      auto buf = ReadBuffer(context, buf_id);
      if (!buf) {
        return buf.Error();
      }

      litert_model->PushMetadata(name, buf->buffer.Data(), buf->buffer.Size());
    }
  }

#if !defined(LITERT_NO_BUILTIN_OPS)
  if (packed_model->operator_codes()) {
    const auto num_operator_codes = packed_model->operator_codes()->size();
    std::vector<TflOpCodePtr> tfl_op_codes(num_operator_codes);
    for (auto i = 0; i < num_operator_codes; ++i) {
      const auto* tfl_op_code = packed_model->operator_codes()->Get(i);
      if (tfl_op_code == nullptr) {
        return Error(kLiteRtStatusErrorInvalidFlatbuffer);
      }
      TflOpCodePtr tfl_op_code_ptr(tfl_op_code->UnPack());
      tfl_op_codes[i] = std::move(tfl_op_code_ptr);
    }
    litert::internal::SetTflOpCodes(*litert_model, std::move(tfl_op_codes));
  }
#endif  // !defined(LITERT_NO_BUILTIN_OPS)

  return litert_model;
}

}  // namespace

Expected<LiteRtModelT::Ptr> LoadModelFromBuffer(
    OwningBufferRef<uint8_t>&& buffer) {
  auto flatbuffer = FlatbufferWrapper::CreateFromBuffer(std::move(buffer));
  if (!flatbuffer) {
    return flatbuffer.Error();
  }
  return UnpackModel(std::move(**flatbuffer));
}

Expected<LiteRtModelT::Ptr> LoadModelFromAllocation(
    tflite::Allocation::Ptr allocation) {
  auto flatbuffer =
      FlatbufferWrapper::CreateFromAllocation(std::move(allocation));
  if (!flatbuffer) {
    return flatbuffer.Error();
  }
  return UnpackModel(std::move(**flatbuffer));
}

Expected<LiteRtModelT::Ptr> LoadModelFromBuffer(BufferRef<uint8_t> buffer) {
  auto flatbuffer = FlatbufferWrapper::CreateFromBuffer(buffer);
  if (!flatbuffer) {
    return flatbuffer.Error();
  }
  return UnpackModel(std::move(**flatbuffer));
}

Expected<LiteRtModelT::Ptr> LoadModelFromFile(absl::string_view filename,
                                              bool allow_modifications) {
  auto flatbuffer =
      FlatbufferWrapper::CreateFromTflFile(filename, allow_modifications);
  if (!flatbuffer) {
    return flatbuffer.Error();
  }
  LITERT_ASSIGN_OR_RETURN(auto model, UnpackModel(std::move(**flatbuffer)));
  model->SetSourcePath(std::string(filename));

#if !defined(LITERT_NO_BUILTIN_OPS)
  // Load bytecode of each dispatch op and attach it to the model.
  absl::flat_hash_map<size_t, unsigned int> buffer_id_map;
  const auto& model_flatbuffer = GetTflFlatbuffer(*model);
  const auto allocation_size = model_flatbuffer.Buf().Size();
  for (const LiteRtSubgraph& subgraph : model->Subgraphs()) {
    for (LiteRtOp op : subgraph->Ops()) {
      if (auto custom_code = op->CustomCode();
          custom_code.HasValue() &&
          *custom_code == litert::internal::kLiteRtDispatchOpCustomName &&
          op->CustomOptions().Size() > 0) {
        DispatchOpOptions dispatch_opts =
            GetDispatchOpOptions(op->CustomOptions());
        if (!buffer_id_map.contains(dispatch_opts.bytecode_offset)) {
          if (!IsRangeInAllocation(dispatch_opts.bytecode_offset,
                                   dispatch_opts.bytecode_size,
                                   allocation_size)) {
            LITERT_LOG(LITERT_ERROR,
                       "dispatch op bytecode range is outside the model "
                       "allocation: offset %zu, size %zu, allocation size %zu",
                       dispatch_opts.bytecode_offset,
                       dispatch_opts.bytecode_size, allocation_size);
            return Error(kLiteRtStatusErrorInvalidFlatbuffer);
          }
          BufferRef<uint8_t> byte_code(
              model_flatbuffer.AllocBase() + dispatch_opts.bytecode_offset,
              dispatch_opts.bytecode_size);
          const BufferManager::BufferId buf_id =
              model->Buffers()->RegisterNonOwnedBuffer(byte_code);
          buffer_id_map.insert({dispatch_opts.bytecode_offset, buf_id});
        }

        model->AttachAssetToOp(op, buffer_id_map[dispatch_opts.bytecode_offset],
                               std::move(dispatch_opts.name));
      }
    }
  }
#endif  // !defined(LITERT_NO_BUILTIN_OPS)

  // Resolve external weight group files located alongside the model file, if
  // present on disk. If a group file is not on disk (e.g., it refers to a
  // ScopedWeightSource section or WeightInMemoryMap key supplied at runtime),
  // leave the buffer view empty to be resolved when runtime options are
  // available.
  const auto& ext_groups = model->ExternalBufferGroups();
  BufferManager* buffers = model->Buffers();
  if (!ext_groups.empty() && buffers->NumBuffers() > 1) {
    absl::string_view model_dir;
    const size_t last_sep = filename.find_last_of("/\\");
    if (last_sep != absl::string_view::npos) {
      model_dir = filename.substr(0, last_sep);
    }

    std::vector<tflite::Allocation::Ptr> group_allocs(ext_groups.size());
    std::vector<uint8_t> group_attempted(ext_groups.size(), 0);

    for (BufferManager::BufferId buf_id = 1; buf_id < buffers->NumBuffers();
         ++buf_id) {
      auto ctx = buffers->GetContext(buf_id);
      if (!ctx || !ctx->get().external.has_value()) {
        continue;
      }
      const ExternalBufferRef& ext_buf = *ctx->get().external;
      const uint32_t group_idx = ext_buf.group;
      if (group_idx >= ext_groups.size() || ext_groups[group_idx].empty()) {
        return Error(kLiteRtStatusErrorInvalidFlatbuffer);
      }

      if (!group_attempted[group_idx]) {
        group_attempted[group_idx] = 1;
        const absl::string_view group_name = ext_groups[group_idx];
        std::string resolved_path;
        if (model_dir.empty() || IsAbsolutePath(group_name)) {
          resolved_path = std::string(group_name);
        } else {
          resolved_path = absl::StrCat(model_dir, "/", group_name);
        }
        SilentErrorReporter silent_reporter;
        auto alloc = tflite::GetAllocationFromFile(
            resolved_path.c_str(), &silent_reporter, allow_modifications);
        if (alloc && alloc->valid()) {
          group_allocs[group_idx] = std::move(alloc);
        }
      }

      const tflite::Allocation* group_alloc = group_allocs[group_idx].get();
      if (group_alloc == nullptr) {
        continue;
      }

      if (!IsRangeInAllocation(ext_buf.offset, ext_buf.length,
                               group_alloc->bytes())) {
        return Error(kLiteRtStatusErrorInvalidFlatbuffer);
      }

      OwningBufferRef<uint8_t> weight_buf(
          static_cast<const uint8_t*>(group_alloc->base()) + ext_buf.offset,
          ext_buf.length);
      LITERT_RETURN_IF_ERROR(
          buffers->SetOwnedBuffer(buf_id, std::move(weight_buf)));
    }
  }

  return std::move(model);
}

}  // namespace litert::internal
