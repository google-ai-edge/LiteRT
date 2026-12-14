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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_GRAPH_HELPERS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_GRAPH_HELPERS_H_

// Helper functions for putting together small litert models.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/model/model_serialize.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/generators/common.h"
#include "tensor/backends/tflite/tflite_flatbuffer_conversion.h"
#include "tensor/tensor.h"
#include "tflite/converter/schema/schema_generated.h"

namespace litert::testing {

using ::litert::internal::AttachInput;
using ::litert::internal::AttachOutput;
using ::litert::internal::LoadModelFromBuffer;
using ::litert::internal::SerializeModel;
using ::litert::internal::SetTflOpCodeInd;
using ::litert::internal::SetTflOpCodes;
using ::litert::internal::SetTflOptions;
using ::litert::internal::TflOpCode;
using ::litert::internal::TflOpCodePtr;
using ::litert::internal::TflOptions;

struct TensorDetails {
  std::vector<int32_t> dims;
  LiteRtElementType element_type;
  std::string name;
  std::optional<OwningBufferRef<uint8_t>> data = std::nullopt;
  std::optional<Quantization> quantization = std::nullopt;
};

// Default per-tensor affine quantization parameters used by generator helpers.
inline constexpr AffineQuantSpec kDefaultTestQuantSpec = {0.02f, 0};

// Attaches per-tensor affine quantization parameters to `tensor` when `T` is a
// quantized integer type (`int8_t` or `int16_t`). No-op for all other types.
template <typename T>
inline void MaybeSetQuant(
    litert::tensor::TensorHandle& tensor,
    float scale = kDefaultTestQuantSpec.scale,
    int64_t zero_point = kDefaultTestQuantSpec.zero_point) {
  if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t>) {
    tensor.SetQuantization(
        std::make_shared<litert::tensor::PerChannelAffineQuantization>(
            std::vector<float>{scale}, std::vector<int64_t>{zero_point}, 0));
  }
}

// Overload of `MaybeSetQuant` taking an `AffineQuantSpec`.
template <typename T>
inline void MaybeSetQuant(litert::tensor::TensorHandle& tensor,
                          const AffineQuantSpec& spec) {
  MaybeSetQuant<T>(tensor, spec.scale, spec.zero_point);
}

// Populates `tensor_details.quantization` with per-tensor affine quantization
// parameters when `T` is a quantized integer type (`int8_t` or `int16_t`).
// No-op for all other types.
template <typename T>
inline void MaybeSetTensorDetailsQuant(
    TensorDetails& tensor_details,
    const AffineQuantSpec& spec = kDefaultTestQuantSpec) {
  if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t>) {
    tensor_details.quantization =
        MakePerTensorQuantization(spec.scale, spec.zero_point);
  }
}

// Explicit operator version tag so version selection never collides with
// variadic FlatBuffer option arguments in SingleOpModel<OpCode>.
struct OpVersion {
  int32_t value = 1;
};

template <LiteRtOpCode OpCode>
struct OpDetails {
 private:
  using FbTypes = FbOpTypes<OpCode>;

 public:
  using OptionsT = typename FbTypes::OptionsT;

  template <typename First, typename... Rest,
            typename = std::enable_if_t<
                !std::is_same_v<std::decay_t<First>, OpDetails>>>
  explicit OpDetails(First&& first, Rest&&... rest)
      : options(OptionsT{
            {}, std::forward<First>(first), std::forward<Rest>(rest)...}) {}

  static OpDetails FromOptions(OptionsT opts) {
    OpDetails details;
    details.options = std::move(opts);
    return details;
  }

  OpDetails() = default;

  TflOptions MakeTflOptions() const {
    TflOptions res;
    res.type = FbTypes::kBuiltinOptions;
    if constexpr (FbTypes::kHasOptions) {
      res.Set(OptionsT(options));
    }
    return res;
  }

  TflOpCodePtr MakeTflCode() const {
    auto code = std::make_unique<TflOpCode>();
    code->builtin_code = FbTypes::kBuiltinOperator;
    code->version = 1;
    return code;
  }

 private:
  OptionsT options;
};

namespace detail {

inline Expected<LiteRtModelT::Ptr> BuildSingleOpModelImpl(
    LiteRtOpCode op_code, TflOpCodePtr tfl_code, TflOptions opts,
    const std::vector<TensorDetails>& inputs,
    const std::vector<TensorDetails>& outputs) {
  if (tfl_code == nullptr || tfl_code->version < 1) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Op version must be at least 1.");
  }
  LiteRtModelT model;
  std::vector<TflOpCodePtr> tfl_codes;

  auto& sg = model.EmplaceSubgraph();

  auto& op = sg.EmplaceOp();
  op.SetOpCode(op_code);
  internal::SetTflOptions(op, std::move(opts));
  internal::SetTflOpCodeInd(op, tfl_codes.size());
  tfl_codes.push_back(std::move(tfl_code));

  std::vector<std::string> input_names;
  std::vector<LiteRtTensor> input_tensors;
  for (const auto& input : inputs) {
    auto& tensor = sg.EmplaceTensor();
    tensor.SetType(::MakeRankedTensorType(input.element_type, input.dims));
    tensor.SetName(input.name);
    if (input.quantization) {
      tensor.SetQarams(*input.quantization);
    }

    if (input.data) {
      ::SetWeightsFromUnownedBuffer(tensor.Weights(), *input.data);
    } else {
      sg.Inputs().push_back(&tensor);
      input_names.push_back(input.name);
      input_tensors.push_back(&tensor);
    }

    AttachInput(&tensor, op);
  }

  std::vector<std::string> output_names;
  std::vector<LiteRtTensor> output_tensors;
  for (const auto& output : outputs) {
    auto& tensor = sg.EmplaceTensor();
    tensor.SetType(::MakeRankedTensorType(output.element_type, output.dims));
    tensor.SetName(output.name);
    if (output.quantization) {
      tensor.SetQarams(*output.quantization);
    }
    output_names.push_back(output.name);
    sg.Outputs().push_back(&tensor);
    output_tensors.push_back(&tensor);
    AttachOutput(&tensor, op);
  }

  model.EmplaceSignature(&sg, std::move(input_names), std::move(input_tensors),
                         std::move(output_names), std::move(output_tensors),
                         "default");
  SetTflOpCodes(model, std::move(tfl_codes));
  LITERT_ASSIGN_OR_RETURN(auto serialized, SerializeModel(std::move(model)));
  return LoadModelFromBuffer(std::move(serialized));
}

}  // namespace detail

// Returns the FlatBuffer operator version for `op` in `model`.
inline Expected<int32_t> GetOpVersion(const LiteRtModelT& model,
                                      const LiteRtOpT& op) {
  const std::vector<TflOpCodePtr>& codes =
      litert::internal::GetTflOpCodes(model);
  const int32_t code_idx = litert::internal::GetTflOpCodeInd(op);
  if (code_idx < 0 || static_cast<size_t>(code_idx) >= codes.size()) {
    return Unexpected(kLiteRtStatusErrorInvalidArgument,
                      "Op code index out of range.");
  }
  return codes[code_idx]->version;
}

// Build a single op model with the given specification.
// NOTE: `inputs` are op inputs. Only non constant inputs will be added
// as subgraph inputs.
template <LiteRtOpCode OpCode, typename... Args>
Expected<LiteRtModelT::Ptr> SingleOpModel(
    const std::vector<TensorDetails>& inputs,
    const std::vector<TensorDetails>& outputs, OpVersion version,
    Args&&... args) {
  using Op = OpDetails<OpCode>;
  Op op_details(std::forward<Args>(args)...);
  TflOpCodePtr tfl_code = op_details.MakeTflCode();
  tfl_code->version = version.value;
  return detail::BuildSingleOpModelImpl(OpCode, std::move(tfl_code),
                                        op_details.MakeTflOptions(), inputs,
                                        outputs);
}

template <LiteRtOpCode OpCode, typename... Args,
          typename = std::enable_if_t<std::negation_v<std::disjunction<
              std::is_same<std::decay_t<Args>, OpVersion>...>>>>
Expected<LiteRtModelT::Ptr> SingleOpModel(
    const std::vector<TensorDetails>& inputs,
    const std::vector<TensorDetails>& outputs, Args&&... args) {
  return SingleOpModel<OpCode>(inputs, outputs, OpVersion{},
                               std::forward<Args>(args)...);
}

// Builds a single op model from a strongly typed FlatBuffer OptionsT derived
// from `OpCode` via `FbOpTypes<OpCode>`, preventing opcode/option mismatches.
template <LiteRtOpCode OpCode>
Expected<LiteRtModelT::Ptr> SingleOpModelWithOptions(
    const std::vector<TensorDetails>& inputs,
    const std::vector<TensorDetails>& outputs,
    typename FbOpTypes<OpCode>::OptionsT opts, OpVersion version = {}) {
  using Op = OpDetails<OpCode>;
  Op op_details = Op::FromOptions(std::move(opts));
  TflOpCodePtr tfl_code = op_details.MakeTflCode();
  tfl_code->version = version.value;
  return detail::BuildSingleOpModelImpl(OpCode, std::move(tfl_code),
                                        op_details.MakeTflOptions(), inputs,
                                        outputs);
}

// Saves a litert::tensor tracing graph into an expected LiteRtModelT pointer,
// ensuring it is safely backed by heap memory.
inline Expected<LiteRtModelT::Ptr> SaveTensorGraph(
    std::vector<litert::tensor::TensorHandle> outputs) {
  std::vector<char> fb_buffer;
  LITERT_RETURN_IF_ERROR(litert::tensor::Save(std::move(outputs), fb_buffer));
  return LoadModelFromBuffer(::litert::OwningBufferRef<uint8_t>(
      reinterpret_cast<const uint8_t*>(fb_buffer.data()), fb_buffer.size()));
}

// Saves a litert::tensor tracing graph with explicitly ordered subgraph inputs
// into an expected LiteRtModelT pointer, ensuring it is safely backed by heap
// memory.
inline Expected<LiteRtModelT::Ptr> SaveTensorGraph(
    std::vector<litert::tensor::TensorHandle> inputs,
    std::vector<litert::tensor::TensorHandle> outputs) {
  litert::tensor::ModelFactory factory;
  LITERT_RETURN_IF_ERROR(
      factory.AddSubgraph(std::move(inputs), std::move(outputs)));
  LITERT_ASSIGN_OR_RETURN(auto fb_buffer, factory.CreateFlatbuffer());
  return LoadModelFromBuffer(::litert::OwningBufferRef<uint8_t>(
      reinterpret_cast<const uint8_t*>(fb_buffer.data()), fb_buffer.size()));
}

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_GRAPH_HELPERS_H_
