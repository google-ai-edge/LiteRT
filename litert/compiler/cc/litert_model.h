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

#ifndef ODML_LITERT_LITERT_COMPILER_CC_LITERT_MODEL_H_
#define ODML_LITERT_LITERT_COMPILER_CC_LITERT_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_detail.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_ranked_tensor_type.h"

namespace litert::compiler {

class Op;
class Subgraph;
class Tensor;

class Weights {
 public:
  Weights(const LiteRtCompilerContext* ctx, LiteRtWeights weights)
      : ctx_(ctx), weights_(weights) {}

  int32_t BufferId() const {
    int32_t buffer_id = -1;
    if (ctx_ && ctx_->get_weights_buffer_id) {
      internal::AssertOk(ctx_->get_weights_buffer_id, weights_, &buffer_id);
    }
    return buffer_id;
  }

  absl::Span<const uint8_t> Bytes() const {
    size_t size = 0;
    const void* addr = nullptr;
    if (ctx_ && ctx_->get_weights_bytes) {
      internal::AssertOk(ctx_->get_weights_bytes, weights_, &addr, &size);
    }
    return absl::MakeSpan(static_cast<const uint8_t*>(addr), size);
  }

  absl::string_view StrView() const {
    auto bytes = Bytes();
    return absl::string_view(reinterpret_cast<const char*>(bytes.data()),
                             bytes.size());
  }

  LiteRtWeights Get() const { return weights_; }
  const LiteRtCompilerContext* ctx() const { return ctx_; }
  const LiteRtCompilerContext* Context() const { return ctx_; }

 private:
  const LiteRtCompilerContext* ctx_;
  LiteRtWeights weights_;
};

class Tensor {
 public:
  Tensor() : ctx_(nullptr), tensor_(nullptr) {}
  Tensor(const LiteRtCompilerContext* ctx, LiteRtTensor tensor)
      : ctx_(ctx), tensor_(tensor) {}

  LiteRtTensor Get() const { return tensor_; }
  const LiteRtCompilerContext* ctx() const { return ctx_; }
  const LiteRtCompilerContext* Context() const { return ctx_; }

  absl::string_view Name() const {
    const char* name = "";
    if (ctx_ && ctx_->get_tensor_name) {
      internal::AssertOk(ctx_->get_tensor_name, tensor_, &name);
    }
    return absl::string_view(name);
  }

  LiteRtTensorTypeId TypeId() const {
    LiteRtTensorTypeId type_id = kLiteRtRankedTensorType;
    if (ctx_ && ctx_->get_tensor_type_id) {
      internal::AssertOk(ctx_->get_tensor_type_id, tensor_, &type_id);
    }
    return type_id;
  }

  Expected<litert::RankedTensorType> RankedTensorType() const {
    LiteRtRankedTensorType type;
    if (!ctx_ || !ctx_->get_ranked_tensor_type) {
      return Unexpected(kLiteRtStatusErrorNotFound);
    }
    LITERT_RETURN_IF_ERROR(ctx_->get_ranked_tensor_type(tensor_, &type));
    return litert::RankedTensorType(type);
  }

  litert::ElementType ElementType() const {
    auto ranked_type = RankedTensorType();
    if (ranked_type.HasValue()) {
      return ranked_type.Value().ElementType();
    }
    auto unranked_type = UnrankedTensorType();
    if (unranked_type.HasValue()) {
      return static_cast<enum ElementType>(unranked_type.Value().element_type);
    }
    return litert::ElementType::None;
  }

  Expected<LiteRtUnrankedTensorType> UnrankedTensorType() const {
    LiteRtUnrankedTensorType type;
    if (!ctx_ || !ctx_->get_unranked_tensor_type) {
      return Unexpected(kLiteRtStatusErrorNotFound);
    }
    LITERT_RETURN_IF_ERROR(ctx_->get_unranked_tensor_type(tensor_, &type));
    return type;
  }

  bool HasWeights() const {
    auto weights = Weights();
    auto bytes = weights.Bytes();
    return !bytes.empty();
  }

  Weights Weights() const {
    LiteRtWeights weights = nullptr;
    if (ctx_ && ctx_->get_tensor_weights) {
      internal::AssertOk(ctx_->get_tensor_weights, tensor_, &weights);
    }
    return litert::compiler::Weights(ctx_, weights);
  }

  template <typename T>
  Expected<absl::Span<const T>> WeightsData() const {
    auto ranked_tensor_type = RankedTensorType();
    if (!ranked_tensor_type) {
      return ranked_tensor_type.Error();
    }

    const enum ElementType ty = ranked_tensor_type->ElementType();
    if (ty != GetElementType<T>()) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument);
    }

    if (!HasWeights()) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument);
    }
    const absl::Span<const uint8_t> weights = Weights().Bytes();

    auto num_elements = ranked_tensor_type->Layout().NumElements();
    if (!num_elements) {
      return num_elements.Error();
    }
    auto byte_width = GetByteWidth(ty);
    if (!byte_width.has_value()) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument);
    }

    if (byte_width.value() * *num_elements != weights.size()) {
      return Unexpected(kLiteRtStatusErrorInvalidArgument);
    }

    return absl::MakeConstSpan(reinterpret_cast<const T*>(weights.data()),
                               *num_elements);
  }

  std::optional<LiteRtTensorDefiningOp> DefiningOp() const {
    bool has_defining_op = false;
    LiteRtTensorDefiningOp defining_op;
    if (ctx_ && ctx_->get_tensor_defining_op) {
      internal::AssertOk(ctx_->get_tensor_defining_op, tensor_,
                         &has_defining_op, &defining_op);
    }
    if (has_defining_op) {
      return defining_op;
    }
    return std::nullopt;
  }

  Expected<Op> GetDefiningOp() const;

  bool IsConstant() const { return HasWeights() && !DefiningOp().has_value(); }

  LiteRtQuantizationTypeId QTypeId() const {
    LiteRtQuantizationTypeId q_type_id = kLiteRtQuantizationNone;
    if (ctx_ && ctx_->get_quantization_type_id) {
      internal::AssertOk(ctx_->get_quantization_type_id, Get(), &q_type_id);
    }
    return q_type_id;
  }

  bool HasQuantization() const { return QTypeId() != kLiteRtQuantizationNone; }

  LiteRtQuantizationPerTensor PerTensorQuantization() const {
    LiteRtQuantizationPerTensor per_tensor_quantization;
    if (ctx_ && ctx_->get_per_tensor_quantization) {
      internal::AssertOk(ctx_->get_per_tensor_quantization, Get(),
                         &per_tensor_quantization);
    }
    return per_tensor_quantization;
  }

  LiteRtQuantizationPerChannel PerChannelQuantization() const {
    LiteRtQuantizationPerChannel per_channel_quantization;
    if (ctx_ && ctx_->get_per_channel_quantization) {
      internal::AssertOk(ctx_->get_per_channel_quantization, Get(),
                         &per_channel_quantization);
    }
    return per_channel_quantization;
  }

  LiteRtQuantizationBlockWise BlockWiseQuantization() const {
    LiteRtQuantizationBlockWise block_wise_quantization{};
    if (LITERT_ABI_HAS_API(ctx_, /*req_major=*/1,
                           get_block_wise_quantization)) {
      internal::AssertOk(ctx_->get_block_wise_quantization, Get(),
                         &block_wise_quantization);
    }
    return block_wise_quantization;
  }

  struct TensorUse;
  std::vector<TensorUse> Uses() const;

  Expected<Subgraph> GetSubgraph() const;

  bool IsSubgraphInput() const {
    auto def_op = DefiningOp();
    return !HasWeights() && !def_op.has_value();
  }

  /// @brief Returns true if this tensor is an output of the subgraph being
  /// rewritten by `builder`. Conservatively returns true if the query is
  /// unsupported or fails.
  bool IsSubgraphOutput(LiteRtBuilder builder) const {
    if (!ctx_ ||
        !LITERT_ABI_HAS_API(ctx_, /*req_major=*/1, is_subgraph_output)) {
      return true;
    }
    bool is_output = true;
    if (ctx_->is_subgraph_output(builder, tensor_, &is_output) !=
        kLiteRtStatusOk) {
      return true;
    }
    return is_output;
  }

  /// @brief Returns true if this tensor is an output of its owning subgraph.
  /// Returns false for null or unattached/staged tensors, and conservatively
  /// returns true if the runtime context predates `get_tensor_subgraph` or a
  /// query fails.
  bool IsSubgraphOutput() const {
    if (tensor_ == nullptr) {
      return false;
    }
    if (!LITERT_ABI_HAS_API(ctx_, /*req_major=*/1, get_tensor_subgraph)) {
      return true;
    }
    LiteRtSubgraph subgraph = nullptr;
    if (ctx_->get_tensor_subgraph(tensor_, &subgraph) != kLiteRtStatusOk) {
      return true;
    }
    if (subgraph == nullptr) {
      return false;
    }
    if (!ctx_->get_num_subgraph_outputs || !ctx_->get_subgraph_output) {
      return true;
    }
    LiteRtParamIndex num_outputs = 0;
    if (ctx_->get_num_subgraph_outputs(subgraph, &num_outputs) !=
        kLiteRtStatusOk) {
      return true;
    }
    for (LiteRtParamIndex i = 0; i < num_outputs; ++i) {
      LiteRtTensor output = nullptr;
      if (ctx_->get_subgraph_output(subgraph, i, &output) != kLiteRtStatusOk) {
        return true;
      }
      if (output == tensor_) {
        return true;
      }
    }
    return false;
  }

  uint32_t TensorIndex() const {
    uint32_t index = 0;
    if (ctx_ && ctx_->get_tensor_index) {
      internal::AssertOk(ctx_->get_tensor_index, Get(), &index);
    }
    return index;
  }

  bool operator==(const Tensor& other) const {
    return tensor_ == other.tensor_;
  }
  bool operator!=(const Tensor& other) const {
    return tensor_ != other.tensor_;
  }

 private:
  const LiteRtCompilerContext* ctx_;
  LiteRtTensor tensor_;
};

class Op {
 public:
  Op() : ctx_(nullptr), op_(nullptr) {}
  Op(const LiteRtCompilerContext* ctx, LiteRtOp op) : ctx_(ctx), op_(op) {}

  LiteRtOp Get() const { return op_; }

  const LiteRtCompilerContext* ctx() const { return ctx_; }
  const LiteRtCompilerContext* Context() const { return ctx_; }

  LiteRtOpCode Code() const {
    LiteRtOpCode opcode = kLiteRtOpCodeTflCustom;
    if (ctx_ && ctx_->get_op_code) {
      internal::AssertOk(ctx_->get_op_code, op_, &opcode);
    }
    return opcode;
  }

  std::optional<Tensor> Input(size_t index) const {
    LiteRtParamIndex num_inputs = 0;
    if (ctx_ && ctx_->get_num_op_inputs) {
      internal::AssertOk(ctx_->get_num_op_inputs, op_, &num_inputs);
    }
    if (index >= num_inputs) return std::nullopt;
    LiteRtTensor input = nullptr;
    if (ctx_ && ctx_->get_op_input) {
      internal::AssertOk(ctx_->get_op_input, op_, index, &input);
    }
    return Tensor(ctx_, input);
  }

  std::vector<Tensor> Inputs() const {
    LiteRtParamIndex num_inputs = 0;
    if (ctx_ && ctx_->get_num_op_inputs) {
      internal::AssertOk(ctx_->get_num_op_inputs, op_, &num_inputs);
    }
    std::vector<Tensor> inputs;
    inputs.reserve(num_inputs);
    for (LiteRtParamIndex i = 0; i < num_inputs; ++i) {
      LiteRtTensor input;
      if (ctx_ && ctx_->get_op_input) {
        internal::AssertOk(ctx_->get_op_input, op_, i, &input);
      }
      inputs.emplace_back(ctx_, input);
    }
    return inputs;
  }

  std::optional<Tensor> Output(size_t index) const {
    LiteRtParamIndex num_outputs = 0;
    if (ctx_ && ctx_->get_num_op_outputs) {
      internal::AssertOk(ctx_->get_num_op_outputs, op_, &num_outputs);
    }
    if (index >= num_outputs) return std::nullopt;
    LiteRtTensor output = nullptr;
    if (ctx_ && ctx_->get_op_output) {
      internal::AssertOk(ctx_->get_op_output, op_, index, &output);
    }
    return Tensor(ctx_, output);
  }

  std::vector<Tensor> Outputs() const {
    LiteRtParamIndex num_outputs = 0;
    if (ctx_ && ctx_->get_num_op_outputs) {
      internal::AssertOk(ctx_->get_num_op_outputs, op_, &num_outputs);
    }
    std::vector<Tensor> outputs;
    outputs.reserve(num_outputs);
    for (LiteRtParamIndex i = 0; i < num_outputs; ++i) {
      LiteRtTensor output;
      if (ctx_ && ctx_->get_op_output) {
        internal::AssertOk(ctx_->get_op_output, op_, i, &output);
      }
      outputs.emplace_back(ctx_, output);
    }
    return outputs;
  }

  Expected<absl::string_view> CustomCode() const {
    const char* custom_code;
    if (!ctx_ || !ctx_->get_custom_code) {
      return Unexpected(kLiteRtStatusErrorNotFound);
    }
    auto status = ctx_->get_custom_code(Get(), &custom_code);
    if (status != kLiteRtStatusOk) {
      return Error(status, "Failed to get custom code");
    }
    return absl::string_view(custom_code);
  }

  Expected<absl::Span<const uint8_t>> CustomOptions() const {
    const uint8_t* custom_options_data = nullptr;
    int32_t custom_options_size = 0;
    auto status = ctx_->get_custom_options(Get(), &custom_options_data,
                                           &custom_options_size);
    if (status != kLiteRtStatusOk) {
      return Error(status, "Failed to get custom options");
    }
    return absl::MakeConstSpan(custom_options_data, custom_options_size);
  }

  bool Is(LiteRtOpCode code) const { return Code() == code; }

  bool operator==(const Op& other) const { return op_ == other.op_; }
  bool operator!=(const Op& other) const { return op_ != other.op_; }

 private:
  const LiteRtCompilerContext* ctx_;
  LiteRtOp op_;
};

inline Expected<Op> Tensor::GetDefiningOp() const {
  auto def_op = DefiningOp();
  if (def_op.has_value()) {
    return Op(ctx_, def_op->op);
  }
  return Unexpected(kLiteRtStatusErrorNotFound);
}

struct Tensor::TensorUse {
  Op user;
  LiteRtParamIndex user_arg_ind;
};

inline std::vector<Tensor::TensorUse> Tensor::Uses() const {
  LiteRtParamIndex num_uses = 0;
  if (ctx_ && ctx_->get_num_tensor_uses) {
    internal::AssertOk(ctx_->get_num_tensor_uses, Get(), &num_uses);
  }
  std::vector<TensorUse> uses;
  uses.reserve(num_uses);
  for (LiteRtParamIndex i = 0; i < num_uses; ++i) {
    LiteRtOp user = nullptr;
    LiteRtParamIndex user_arg_index = 0;
    if (ctx_ && ctx_->get_tensor_use) {
      internal::AssertOk(ctx_->get_tensor_use, Get(), i, &user,
                         &user_arg_index);
    }
    uses.emplace_back(TensorUse{Op(ctx_, user), user_arg_index});
  }
  return uses;
}

class Subgraph {
 public:
  Subgraph(const LiteRtCompilerContext* ctx, LiteRtSubgraph subgraph)
      : ctx_(ctx), subgraph_(subgraph) {}

  LiteRtSubgraph Get() const { return subgraph_; }
  const LiteRtCompilerContext* ctx() const { return ctx_; }
  const LiteRtCompilerContext* Context() const { return ctx_; }

  /// @brief Returns the subgraph's name. Returns an empty string if the
  /// subgraph has no name or the compiler context cannot report it.
  absl::string_view Name() const {
    const char* name = "";
    if (LITERT_ABI_HAS_API(ctx_, /*req_major=*/1, get_subgraph_name)) {
      internal::AssertOk(ctx_->get_subgraph_name, subgraph_, &name);
    }
    return absl::string_view(name);
  }

  std::vector<Tensor> Inputs() const {
    LiteRtParamIndex num_inputs = 0;
    if (ctx_ && ctx_->get_num_subgraph_inputs) {
      internal::AssertOk(ctx_->get_num_subgraph_inputs, subgraph_, &num_inputs);
    }
    std::vector<Tensor> inputs;
    inputs.reserve(num_inputs);
    for (LiteRtParamIndex i = 0; i < num_inputs; ++i) {
      LiteRtTensor input;
      if (ctx_ && ctx_->get_subgraph_input) {
        internal::AssertOk(ctx_->get_subgraph_input, subgraph_, i, &input);
      }
      inputs.emplace_back(ctx_, input);
    }
    return inputs;
  }

  std::vector<Tensor> Outputs() const {
    LiteRtParamIndex num_outputs = 0;
    if (ctx_ && ctx_->get_num_subgraph_outputs) {
      internal::AssertOk(ctx_->get_num_subgraph_outputs, subgraph_,
                         &num_outputs);
    }
    std::vector<Tensor> outputs;
    outputs.reserve(num_outputs);
    for (LiteRtParamIndex i = 0; i < num_outputs; ++i) {
      LiteRtTensor output;
      if (ctx_ && ctx_->get_subgraph_output) {
        internal::AssertOk(ctx_->get_subgraph_output, subgraph_, i, &output);
      }
      outputs.emplace_back(ctx_, output);
    }
    return outputs;
  }

  std::vector<Op> Ops() const {
    LiteRtParamIndex num_ops = 0;
    if (ctx_ && ctx_->get_num_subgraph_ops) {
      internal::AssertOk(ctx_->get_num_subgraph_ops, subgraph_, &num_ops);
    }
    std::vector<Op> ops;
    ops.reserve(num_ops);
    for (LiteRtParamIndex i = 0; i < num_ops; ++i) {
      LiteRtOp op;
      if (ctx_ && ctx_->get_subgraph_op) {
        internal::AssertOk(ctx_->get_subgraph_op, subgraph_, i, &op);
      }
      ops.emplace_back(ctx_, op);
    }
    return ops;
  }

  bool operator==(const Subgraph& other) const {
    return subgraph_ == other.subgraph_;
  }
  bool operator!=(const Subgraph& other) const {
    return subgraph_ != other.subgraph_;
  }

 private:
  const LiteRtCompilerContext* ctx_;
  LiteRtSubgraph subgraph_;
};

inline Expected<Subgraph> Tensor::GetSubgraph() const {
  if (!LITERT_ABI_HAS_API(ctx_, /*req_major=*/1, get_tensor_subgraph)) {
    return Unexpected(kLiteRtStatusErrorWrongVersion);
  }
  LiteRtSubgraph subgraph = nullptr;
  LITERT_RETURN_IF_ERROR(ctx_->get_tensor_subgraph(tensor_, &subgraph));
  if (subgraph == nullptr) {
    return Unexpected(kLiteRtStatusErrorNotFound);
  }
  return Subgraph(ctx_, subgraph);
}

class Model {
 public:
  Model(const LiteRtCompilerContext* ctx, LiteRtModel model)
      : ctx_(ctx), model_(model) {}

  LiteRtModel Get() const { return model_; }

  size_t NumSubgraphs() const {
    LiteRtParamIndex num_subgraphs = 0;
    if (ctx_ && ctx_->get_num_model_subgraphs) {
      internal::AssertOk(ctx_->get_num_model_subgraphs, model_, &num_subgraphs);
    }
    return num_subgraphs;
  }

  Expected<class Subgraph> Subgraph(size_t index) const {
    LiteRtSubgraph subgraph;
    if (!ctx_ || !ctx_->get_model_subgraph) {
      return Unexpected(kLiteRtStatusErrorNotFound);
    }
    LITERT_RETURN_IF_ERROR(ctx_->get_model_subgraph(model_, index, &subgraph));
    return litert::compiler::Subgraph(ctx_, subgraph);
  }

  Expected<class Subgraph> MainSubgraph() const { return this->Subgraph(0); }

 private:
  const LiteRtCompilerContext* ctx_;
  LiteRtModel model_;
};

using OpInputs = std::vector<Tensor>;
using OpOutputs = std::vector<Tensor>;

}  // namespace litert::compiler

#endif  // ODML_LITERT_LITERT_COMPILER_CC_LITERT_MODEL_H_
