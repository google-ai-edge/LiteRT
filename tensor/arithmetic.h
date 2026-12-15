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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_ARITHMETIC_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_ARITHMETIC_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/types/optional.h"  // from @com_google_absl
#include "absl/types/source_location.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic_graph.h"  // IWYU pragma: export
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor {

struct StableHLOCompositeOptions {
  std::string name;
  std::vector<uint8_t> composite_attributes;
  int32_t version = 1;
};

namespace internal {

template <typename T>
struct IsTuple : std::false_type {};

template <typename... Ts>
struct IsTuple<std::tuple<Ts...>> : std::true_type {};

template <class... Mixins>
Tensor<Mixins...> CloneStableHLOCompositeInput(Tensor<Mixins...> input) {
  Tensor<Mixins...> clone({.name = std::string(input.GetName()),
                           .type = input.GetType(),
                           .shape = input.GetShape()});
  clone.SetQuantization(input.GetQuantization());
  return clone;
}

template <typename TensorLike>
void FlattenStableHLOCompositeTensors(const TensorLike& tensor,
                                      std::vector<TensorHandle>& flat_outputs) {
  flat_outputs.push_back(TensorHandle(tensor));
}

template <typename... Ts>
void FlattenStableHLOCompositeTensors(const std::tuple<Ts...>& tensors,
                                      std::vector<TensorHandle>& flat_outputs) {
  std::apply(
      [&flat_outputs](const auto&... tensor) {
        (FlattenStableHLOCompositeTensors(tensor, flat_outputs), ...);
      },
      tensors);
}

template <class... Mixins, typename TensorLike>
Tensor<Mixins...> CreateStableHLOCompositeOutputLike(
    const TensorLike& traced_output,
    std::shared_ptr<graph::StableHLOCompositeOperation>& op,
    absl::SourceLocation loc) {
  TensorHandle traced_handle(traced_output);
  Tensor<Mixins...> output = AddOutput(op, loc);
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.name = std::string(traced_handle.GetName());
  output_info.type = traced_handle.GetType();
  output_info.shape = traced_handle.GetShape();
  output_info.quantization = traced_handle.GetQuantization();
  return output;
}

template <class... Mixins, typename Tuple, size_t... Is>
auto CreateStableHLOCompositeOutputTupleLike(
    const Tuple& traced_outputs,
    std::shared_ptr<graph::StableHLOCompositeOperation>& op,
    absl::SourceLocation loc, std::index_sequence<Is...>) {
  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(sizeof...(Is));
  (outputs.push_back(CreateStableHLOCompositeOutputLike<Mixins...>(
       std::get<Is>(traced_outputs), op, loc)),
   ...);
  return std::make_tuple(std::move(outputs[Is])...);
}

template <class... Mixins, typename Outputs>
auto CreateStableHLOCompositeOutputsLike(
    const Outputs& traced_outputs,
    std::shared_ptr<graph::StableHLOCompositeOperation>& op,
    absl::SourceLocation loc) {
  if constexpr (IsTuple<std::decay_t<Outputs>>::value) {
    return CreateStableHLOCompositeOutputTupleLike<Mixins...>(
        traced_outputs, op, loc,
        std::make_index_sequence<std::tuple_size_v<std::decay_t<Outputs>>>());
  } else {
    return CreateStableHLOCompositeOutputLike<Mixins...>(traced_outputs, op,
                                                         loc);
  }
}

}  // namespace internal

template <class... Mixins>
absl::Status CheckUnaryElementwiseOp(const graph::Tensor& a) {
  LRT_TENSOR_RETURN_IF_ERROR(graph::GetStatus(a));
  LRT_TENSOR_ASSIGN_OR_RETURN(const auto& a_info, graph::GetInfo(a));
  if (a_info.shape.empty()) {
    return absl::InvalidArgumentError("Input tensor must not be a scalar.");
  }
  return absl::OkStatus();
}

template <class... Mixins>
Tensor<Mixins...> Add(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    FusedActivation fused_activation = FusedActivation::kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::AddOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Add(
    Tensor<Mixins...> a, float b,
    FusedActivation fused_activation = FusedActivation::kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> b_tensor(
      {.type = Type::kFP32,
       .shape = {},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>({b})});
  return Add(a, b_tensor, fused_activation, loc);
}

template <class... Mixins>
Tensor<Mixins...> Mul(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    FusedActivation fused_activation = FusedActivation::kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::MulOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Mul(
    Tensor<Mixins...> a, float b,
    FusedActivation fused_activation = FusedActivation::kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> b_tensor(
      {.type = Type::kFP32,
       .shape = {},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>({b})});
  return Mul(a, b_tensor, fused_activation, loc);
}

template <class... Mixins>
Tensor<Mixins...> Sub(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    FusedActivation fused_activation = FusedActivation::kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  return ElementwiseOp<graph::SubOperation, Mixins...>(loc, a, b);
}

template <class... Mixins>
Tensor<Mixins...> Sub(
    float a, Tensor<Mixins...> b,
    FusedActivation fused_activation = FusedActivation::kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> a_tensor(
      {.type = Type::kFP32,
       .shape = {},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>({a})});
  return Sub(a_tensor, b, fused_activation, loc);
}

template <class... Mixins>
Tensor<Mixins...> Div(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    FusedActivation fused_activation = FusedActivation::kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::DivOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Div(
    Tensor<Mixins...> a, float b,
    FusedActivation fused_activation = FusedActivation::kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> b_tensor(
      {.type = Type::kFP32,
       .shape = {1},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>({b})});
  return Div(a, b_tensor, fused_activation, loc);
}

template <class... Mixins>
Tensor<Mixins...> Abs(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::AbsOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Relu(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::ReluOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Relu6(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::Relu6Operation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ReluN1To1(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::ReluN1To1Operation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ZerosLike(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::ZerosLikeOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Relu0To1(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::Relu0To1Operation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> LeakyRelu(
    Tensor<Mixins...> a, float alpha = 0.2f,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::LeakyReluOperation>();
  RegisterMixins<Mixins...>(op);
  op->alpha = alpha;
  AddInputs(op, a);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.shape = a_info.shape;
  o_info.type = a_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

// Clamps each element of `a` to `[min, max]`. Backends lower it to a single
// elementwise clamp that can be fused into the producing op.
template <class... Mixins>
Tensor<Mixins...> Clamp(
    Tensor<Mixins...> a, float min, float max,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  if (absl::Status status = graph::GetStatus(a.GetRaw()); !status.ok()) {
    return {status, loc};
  }
  if (!(min <= max)) {
    return {absl::InvalidArgumentError(absl::StrCat(
                "Clamp requires min <= max, got [", min, ", ", max, "].")),
            loc};
  }
  auto op = std::make_shared<graph::ClampOperation>();
  RegisterMixins<Mixins...>(op);
  op->min = min;
  op->max = max;
  AddInputs(op, a);
  Tensor<Mixins...> output = AddOutput(op, loc);
  absl::StatusOr<const graph::TensorInformation&> a_info =
      graph::GetInfo(a.GetRaw());
  absl::StatusOr<graph::TensorInformation&> o_info =
      graph::GetInfo(output.GetRaw());
  if (!a_info.ok()) return {a_info.status(), loc};
  if (!o_info.ok()) return {o_info.status(), loc};
  o_info->shape = a_info->shape;
  o_info->type = a_info->type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Elu(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::EluOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> HardSwish(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::HardSwishOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> PRelu(
    Tensor<Mixins...> a, Tensor<Mixins...> alpha,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::PReluOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, a, alpha);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.shape = a_info.shape;
  o_info.type = a_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> L2Normalization(
    Tensor<Mixins...> input,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::L2NormalizationOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Square(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::SquareOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Rsqrt(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::RsqrtOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Pow(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::PowOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Neg(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::NegOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Sqrt(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::SqrtOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Less(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::LessOperation, Mixins...>(loc, a, b);
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = Type::kBOOL;
  return output;
}

template <class... Mixins>
Tensor<Mixins...> LessEqual(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::LessEqualOperation, Mixins...>(loc, a, b);
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = Type::kBOOL;
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Greater(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::GreaterOperation, Mixins...>(loc, a, b);
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = Type::kBOOL;
  return output;
}

template <class... Mixins>
Tensor<Mixins...> GreaterEqual(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::GreaterEqualOperation, Mixins...>(loc, a, b);
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = Type::kBOOL;
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Equal(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::EqualOperation, Mixins...>(loc, a, b);
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = Type::kBOOL;
  return output;
}

template <class... Mixins>
Tensor<Mixins...> NotEqual(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::NotEqualOperation, Mixins...>(loc, a, b);
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = Type::kBOOL;
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Minimum(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::MinimumOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Maximum(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::MaximumOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> LogicalAnd(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::LogicalAndOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> LogicalOr(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::LogicalOrOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> LogicalNot(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::LogicalNotOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> BitwiseXor(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::BitwiseXorOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> RightShift(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::RightShiftOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Cos(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::CosOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Sin(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::SinOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Exp(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::ExpOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Log(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::LogOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Ceil(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::CeilOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Floor(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::FloorOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> FloorDiv(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::FloorDivOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> FloorMod(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::FloorModOperation, Mixins...>(loc, a, b);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Sign(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::SignOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Round(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::RoundOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Logistic(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::LogisticOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Tanh(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::TanhOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Pad(
    Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::PadOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, a, b);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  const graph::TensorInformation& b_info = *GetInfo(b.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = a_info.type;
  o_info.shape = a_info.shape;
  if (b_info.buffer) {
    const LockedBufferSpan<const int32_t> b_lock =
        b_info.buffer->Lock().As<const int32_t>();
    if (b_lock.size() < 2 * o_info.shape.size()) {
      return absl::InvalidArgumentError(
          "Padding buffer size must be at least 2 * input rank.");
    }
    const int32_t* b_data = b_lock.data();
    for (int i = 0; i < o_info.shape.size(); ++i) {
      o_info.shape[i] += b_data[i * 2] + b_data[i * 2 + 1];
    }
  } else {
    return absl::InvalidArgumentError("The padding tensor must have a buffer.");
  }
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> PadV2(
    Tensor<Mixins...> a, Tensor<Mixins...> b, Tensor<Mixins...> c,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::PadV2Operation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, a, b, c);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  const graph::TensorInformation& b_info = *GetInfo(b.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = a_info.type;
  o_info.shape = a_info.shape;
  if (b_info.buffer) {
    const LockedBufferSpan<const int32_t> b_lock =
        b_info.buffer->Lock().As<const int32_t>();
    if (b_lock.size() < 2 * o_info.shape.size()) {
      return absl::InvalidArgumentError(
          "Padding buffer size must be at least 2 * input rank.");
    }
    const int32_t* b_data = b_lock.data();
    for (int i = 0; i < o_info.shape.size(); ++i) {
      o_info.shape[i] += b_data[i * 2] + b_data[i * 2 + 1];
    }
  } else {
    return absl::InvalidArgumentError("The padding tensor must have a buffer.");
  }
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> MirrorPad(
    Tensor<Mixins...> a, Tensor<Mixins...> paddings,
    MirrorPadMode mode = MirrorPadMode::kReflect,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(a, paddings));
  if (mode != MirrorPadMode::kReflect && mode != MirrorPadMode::kSymmetric) {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError("Unsupported MirrorPad mode."), loc);
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& a_info,
                              GetInfo(a.GetRaw()));
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& p_info,
                              GetInfo(paddings.GetRaw()));
  const size_t rank = a_info.shape.size();
  if (p_info.shape.size() != 2 ||
      p_info.shape[0] != static_cast<int>(rank) || p_info.shape[1] != 2) {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError(absl::StrCat(
            "MirrorPad paddings tensor must have shape [", rank, ", 2].")),
        loc);
  }
  if (p_info.buffer == nullptr) {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError("The padding tensor must have a buffer."),
        loc);
  }
  std::vector<int64_t> pad_values;
  pad_values.reserve(2 * rank);
  if (p_info.type == Type::kI32) {
    const LockedBufferSpan<const int32_t> p_lock =
        p_info.buffer->Lock().As<const int32_t>();
    if (p_lock.size() != 2 * rank) {
      return Tensor<Mixins...>(
          absl::InvalidArgumentError(
              "MirrorPad padding buffer size must equal 2 * input rank."),
          loc);
    }
    for (int32_t v : p_lock) {
      pad_values.push_back(v);
    }
  } else if (p_info.type == Type::kI64) {
    const LockedBufferSpan<const int64_t> p_lock =
        p_info.buffer->Lock().As<const int64_t>();
    if (p_lock.size() != 2 * rank) {
      return Tensor<Mixins...>(
          absl::InvalidArgumentError(
              "MirrorPad padding buffer size must equal 2 * input rank."),
          loc);
    }
    for (int64_t v : p_lock) {
      pad_values.push_back(v);
    }
  } else {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError(
            "MirrorPad paddings tensor must have type kI32 or kI64."),
        loc);
  }

  const int64_t offset = mode == MirrorPadMode::kReflect ? 1 : 0;
  std::vector<int> out_shape(rank);
  for (size_t i = 0; i < rank; ++i) {
    const int64_t before = pad_values[2 * i];
    const int64_t after = pad_values[2 * i + 1];
    if (before < 0 || after < 0) {
      return Tensor<Mixins...>(
          absl::InvalidArgumentError(absl::StrCat(
              "MirrorPad paddings must be non-negative on axis ", i, ".")),
          loc);
    }
    const int64_t dim = a_info.shape[i];
    if (dim < 0) {
      // Unknown/dynamic dimension: pass through without static bounds check.
      out_shape[i] = static_cast<int>(dim);
      continue;
    }
    const int64_t max_pad = std::max<int64_t>(0, dim - offset);
    if (before > max_pad || after > max_pad) {
      return Tensor<Mixins...>(
          absl::InvalidArgumentError(absl::StrCat(
              "MirrorPad padding [", before, ", ", after, "] on axis ", i,
              " exceeds maximum allowed ", max_pad, " for dimension size ", dim,
              ".")),
          loc);
    }
    if (before > std::numeric_limits<int>::max() - dim ||
        after > std::numeric_limits<int>::max() - (dim + before)) {
      return Tensor<Mixins...>(
          absl::InvalidArgumentError(absl::StrCat(
              "MirrorPad output dimension on axis ", i,
              " exceeds INT32_MAX.")),
          loc);
    }
    out_shape[i] = static_cast<int>(dim + before + after);
  }

  auto op = std::make_shared<graph::MirrorPadOperation>();
  RegisterMixins<Mixins...>(op);
  op->mode = mode;
  AddInputs(op, a, paddings);
  Tensor<Mixins...> output = AddOutput(op, loc);
  LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & o_info,
                              GetInfo(output.GetRaw()));
  o_info.type = a_info.type;
  o_info.shape = std::move(out_shape);
  o_info.quantization = a_info.quantization;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> MirrorPad(
    Tensor<Mixins...> a, const std::vector<int32_t>& paddings,
    MirrorPadMode mode = MirrorPadMode::kReflect,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  if (paddings.size() % 2 != 0) {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError(
            "MirrorPad paddings vector must have an even number of elements."),
        loc);
  }
  const int num_axes = static_cast<int>(paddings.size() / 2);
  Tensor<Mixins...> paddings_tensor(
      {.type = Type::kI32,
       .shape = {num_axes, 2},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(paddings)});
  return MirrorPad(a, paddings_tensor, mode, loc);
}

template <class... Mixins>
Tensor<Mixins...> ExpandDims(
    Tensor<Mixins...> input, Tensor<Mixins...> axis,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::ExpandDimsOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input, axis);
  Tensor<Mixins...> output = AddOutput(op, loc);

  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& axis_info = *GetInfo(axis.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  output_info.shape = input_info.shape;
  output_info.type = input_info.type;

  if (axis_info.buffer) {
    LockedBufferSpan<const int32_t> axis_lock =
        axis_info.buffer->Lock().template As<const int32_t>();
    int real_axis = axis_lock.data()[0];
    if (real_axis < 0) {
      real_axis += input_info.shape.size() + 1;
    }
    if (real_axis < 0 ||
        real_axis > static_cast<int>(input_info.shape.size())) {
      return absl::InvalidArgumentError("The ExpandDims axis is out of range.");
    }
    output_info.shape.insert(output_info.shape.begin() + real_axis, 1);
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ExpandDims(
    Tensor<Mixins...> input, int axis,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> axis_tensor(
      {.type = Type::kI32,
       .shape = {1},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({axis})});
  return ExpandDims(input, axis_tensor, loc);
}

template <class... Mixins>
Tensor<Mixins...> Squeeze(
    Tensor<Mixins...> input, std::vector<int> squeeze_dims = {},
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::SqueezeOperation>();
  RegisterMixins<Mixins...>(op);
  op->squeeze_dims = squeeze_dims;
  AddInputs(op, input);
  Tensor<Mixins...> output = AddOutput(op, loc);

  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  output_info.type = input_info.type;

  int rank = input_info.shape.size();
  std::vector<int> actual_squeeze_dims = squeeze_dims;
  for (int& dim : actual_squeeze_dims) {
    if (dim < 0) {
      dim += rank;
    }
  }

  if (actual_squeeze_dims.empty()) {
    for (int i = 0; i < rank; ++i) {
      if (input_info.shape[i] != 1) {
        output_info.shape.push_back(input_info.shape[i]);
      }
    }
  } else {
    for (int i = 0; i < rank; ++i) {
      if (absl::c_find(actual_squeeze_dims, i) == actual_squeeze_dims.end()) {
        output_info.shape.push_back(input_info.shape[i]);
      }
    }
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

// Reshapes `input` to `new_shape`.
//
// - `new_shape` may have exactly one of its dimensions set as `kInferredDim`.
template <class... Mixins>
Tensor<Mixins...> Reshape(
    Tensor<Mixins...> input, std::vector<int> new_shape,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::ReshapeOperation>();
  RegisterMixins<Mixins...>(op);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());

  size_t known_size = 1;
  for (size_t i = 0; i < new_shape.size(); ++i) {
    if (new_shape[i] == kInferredDim) {
      if (op->inferred_axis >= 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("At most one dimension may be inferred. Found ",
                         op->inferred_axis, " and ", i, "."));
      }
      op->inferred_axis = static_cast<int>(i);
      continue;
    }
    if (new_shape[i] < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Negative dimensions in the new shape are unsupported. Got ",
          new_shape[i], " for dimension ", i, "."));
    }
    known_size *= new_shape[i];
  }
  if (op->inferred_axis >= 0) {
    if (known_size == 0 || input_info.GetSize() % known_size != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "The inferred dimension must divide the input size. "
          "input_size: ",
          input_info.GetSize(), " size of the other dimensions: ", known_size,
          " input_name: ", input.GetName()));
    }
    new_shape[op->inferred_axis] =
        static_cast<int>(input_info.GetSize() / known_size);
  }

  op->new_shape = new_shape;
  // Keep the runtime inference marker in the shape operand. Output metadata
  // still records the concrete shape at graph construction time.
  if (op->inferred_axis >= 0) {
    new_shape[op->inferred_axis] = kInferredDim;
  }
  Tensor<Mixins...> shape_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(new_shape.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(new_shape)});
  AddInputs(op, input, shape_tensor);
  Tensor<Mixins...> output = AddOutput(op, loc);
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = op->new_shape;
  output_info.type = input_info.type;
  if (input_info.GetSize() != output_info.GetSize()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "The output size must be the same as the input size. "
        "input_size: ",
        input_info.GetSize(), " output_size: ", output_info.GetSize(),
        " input_name: ", input.GetName(), " output_name: ", output.GetName()));
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Softmax(
    Tensor<Mixins...> a, float beta = 1,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto operation = std::make_shared<graph::SoftmaxOperation>();
  RegisterMixins<Mixins...>(operation);
  operation->beta = beta;
  AddInputs(operation, a);
  Tensor<Mixins...> output = AddOutput(operation, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.shape = a_info.shape;
  o_info.type = a_info.type;
  graph::OpDebugger::DebugOp(*operation);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> LogSoftmax(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::LogSoftmaxOperation, Mixins...>(loc, a);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Sum(
    Tensor<Mixins...> a, std::vector<int> axes, bool keep_dims,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> axes_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(axes.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(axes)});
  return Sum(a, axes_tensor, keep_dims, loc);
}

template <class... Mixins>
Tensor<Mixins...> Sum(
    Tensor<Mixins...> a, Tensor<Mixins...> b, bool keep_dims,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::SumOperation>();
  RegisterMixins<Mixins...>(op);
  op->keep_dims = keep_dims;
  AddInputs(op, a, b);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  const graph::TensorInformation& b_info = *GetInfo(b.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = a_info.type;
  if (b_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        "The reduction tensor must have a buffer.");
  }
  const LockedBufferSpan<const int32_t> b_lock =
      b_info.buffer->Lock().As<const int32_t>();
  const int32_t* b_data = b_lock.data();
  int rank = static_cast<int>(a_info.shape.size());
  if (op->keep_dims) {
    o_info.shape = a_info.shape;
    if (b_info.shape.empty()) {
      int axis = b_data[0] < 0 ? b_data[0] + rank : b_data[0];
      if (axis < 0 || axis >= rank) {
        return absl::InvalidArgumentError(
            "The reduction axis is out of range.");
      }
      o_info.shape.push_back(o_info.shape[axis]);
    } else {
      for (int i = 0; i < b_info.shape[0]; ++i) {
        int axis = b_data[i] < 0 ? b_data[i] + rank : b_data[i];
        if (axis < 0 || axis >= rank) {
          return Tensor<Mixins...>(
              graph::ErrorTensor(absl::InvalidArgumentError(
                  "The reduction axis is out of range.")));
        }
        o_info.shape[axis] = 1;
      }
    }
  } else {
    o_info.shape = {};
    for (int i = 0; i < rank; ++i) {
      bool found = false;
      for (int j = 0; j < b_info.shape[0]; ++j) {
        int axis = b_data[j] < 0 ? b_data[j] + rank : b_data[j];
        if (axis < 0 || axis >= rank) {
          return Tensor<Mixins...>(
              graph::ErrorTensor(absl::InvalidArgumentError(
                  "The reduction axis is out of range.")));
        }
        if (i == axis) {
          found = true;
          break;
        }
      }
      if (!found) {
        o_info.shape.push_back(a_info.shape[i]);
      }
    }
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ReduceMax(
    Tensor<Mixins...> a, std::vector<int> axes, bool keep_dims,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> axes_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(axes.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(axes)});
  return ReduceMax(a, axes_tensor, keep_dims, loc);
}

template <class... Mixins>
Tensor<Mixins...> ReduceMax(
    Tensor<Mixins...> a, Tensor<Mixins...> b, bool keep_dims,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::ReduceMaxOperation>();
  RegisterMixins<Mixins...>(op);
  op->keep_dims = keep_dims;
  AddInputs(op, a, b);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  const graph::TensorInformation& b_info = *GetInfo(b.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = a_info.type;
  if (b_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        "The reduction tensor must have a buffer.");
  }
  const LockedBufferSpan<const int32_t> b_lock =
      b_info.buffer->Lock().As<const int32_t>();
  const int32_t* b_data = b_lock.data();
  int rank = static_cast<int>(a_info.shape.size());
  if (op->keep_dims) {
    o_info.shape = a_info.shape;
    if (b_info.shape.empty()) {
      int axis = b_data[0] < 0 ? b_data[0] + rank : b_data[0];
      if (axis < 0 || axis >= rank) {
        return absl::InvalidArgumentError(
            "The reduction axis is out of range.");
      }
      o_info.shape.push_back(o_info.shape[axis]);
    } else {
      for (int i = 0; i < b_info.shape[0]; ++i) {
        int axis = b_data[i] < 0 ? b_data[i] + rank : b_data[i];
        if (axis < 0 || axis >= rank) {
          return Tensor<Mixins...>(
              graph::ErrorTensor(absl::InvalidArgumentError(
                  "The reduction axis is out of range.")));
        }
        o_info.shape[axis] = 1;
      }
    }
  } else {
    o_info.shape = {};
    for (int i = 0; i < rank; ++i) {
      bool found = false;
      for (int j = 0; j < b_info.shape[0]; ++j) {
        int axis = b_data[j] < 0 ? b_data[j] + rank : b_data[j];
        if (axis < 0 || axis >= rank) {
          return Tensor<Mixins...>(
              graph::ErrorTensor(absl::InvalidArgumentError(
                  "The reduction axis is out of range.")));
        }
        if (i == axis) {
          found = true;
          break;
        }
      }
      if (!found) {
        o_info.shape.push_back(a_info.shape[i]);
      }
    }
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Mean(
    Tensor<Mixins...> a, std::vector<int> axes, bool keep_dims,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> axes_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(axes.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(axes)});
  return Mean(a, axes_tensor, keep_dims, loc);
}

template <class... Mixins>
Tensor<Mixins...> Mean(
    Tensor<Mixins...> a, Tensor<Mixins...> b, bool keep_dims,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::MeanOperation>();
  RegisterMixins<Mixins...>(op);
  op->keep_dims = keep_dims;
  AddInputs(op, a, b);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  const graph::TensorInformation& b_info = *GetInfo(b.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = a_info.type;
  if (b_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        "The reduction tensor must have a buffer.");
  }
  const LockedBufferSpan<const int32_t> b_lock =
      b_info.buffer->Lock().As<const int32_t>();
  const int32_t* b_data = b_lock.data();
  int rank = static_cast<int>(a_info.shape.size());
  if (op->keep_dims) {
    o_info.shape = a_info.shape;
    if (b_info.shape.empty()) {
      int axis = b_data[0] < 0 ? b_data[0] + rank : b_data[0];
      if (axis < 0 || axis >= rank) {
        return absl::InvalidArgumentError(
            "The reduction axis is out of range.");
      }
      o_info.shape.push_back(o_info.shape[axis]);
    } else {
      for (int i = 0; i < b_info.shape[0]; ++i) {
        int axis = b_data[i] < 0 ? b_data[i] + rank : b_data[i];
        if (axis < 0 || axis >= rank) {
          return Tensor<Mixins...>(
              graph::ErrorTensor(absl::InvalidArgumentError(
                  "The reduction axis is out of range.")));
        }
        o_info.shape[axis] = 1;
      }
    }
  } else {
    o_info.shape = {};
    for (int i = 0; i < rank; ++i) {
      bool found = false;
      for (int j = 0; j < b_info.shape[0]; ++j) {
        int axis = b_data[j] < 0 ? b_data[j] + rank : b_data[j];
        if (axis < 0 || axis >= rank) {
          return Tensor<Mixins...>(
              graph::ErrorTensor(absl::InvalidArgumentError(
                  "The reduction axis is out of range.")));
        }
        if (i == axis) {
          found = true;
          break;
        }
      }
      if (!found) {
        o_info.shape.push_back(a_info.shape[i]);
      }
    }
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ArgMax(
    Tensor<Mixins...> a, int axis, Type output_type = Type::kI64,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> axis_tensor(
      {.type = Type::kI32,
       .shape = {1},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({axis})});
  return ArgMax(a, axis_tensor, output_type, loc);
}

template <class... Mixins>
Tensor<Mixins...> ArgMax(
    Tensor<Mixins...> a, Tensor<Mixins...> b, Type output_type = Type::kI64,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::ArgMaxOperation>();
  RegisterMixins<Mixins...>(op);
  op->output_type = output_type;
  AddInputs(op, a, b);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  const graph::TensorInformation& b_info = *GetInfo(b.GetRaw());
  graph::TensorInformation& o_info = *GetInfo(output.GetRaw());
  o_info.type = output_type;
  if (b_info.buffer == nullptr) {
    return absl::InvalidArgumentError(
        "The reduction tensor must have a buffer.");
  }
  const LockedBufferSpan<const int32_t> b_lock =
      b_info.buffer->Lock().As<const int32_t>();
  const int32_t* b_data = b_lock.data();
  int axis = b_data[0];
  if (axis < 0) {
    axis += a_info.shape.size();
  }
  o_info.shape = {};
  for (int i = 0; i < a_info.shape.size(); ++i) {
    if (i != axis) {
      o_info.shape.push_back(a_info.shape[i]);
    }
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ArgMin(
    Tensor<Mixins...> a, int axis, Type output_type = Type::kI64,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> axis_tensor(
      {.type = Type::kI32,
       .shape = {1},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({axis})});
  return ArgMin(a, axis_tensor, output_type, loc);
}

template <class... Mixins>
Tensor<Mixins...> ArgMin(
    Tensor<Mixins...> a, Tensor<Mixins...> b, Type output_type = Type::kI64,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckTensors(a, b));
  if (output_type != Type::kI32 && output_type != Type::kI64) {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError(
            "Unsupported output type for ArgMin. Only kI32 and kI64 are "
            "supported."),
        loc);
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& a_info,
                              GetInfo(a.GetRaw()));
  LRT_TENSOR_ASSIGN_OR_RETURN(const graph::TensorInformation& b_info,
                              GetInfo(b.GetRaw()));
  if (b_info.buffer == nullptr) {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError("The reduction tensor must have a buffer."),
        loc);
  }
  int64_t raw_axis = 0;
  if (b_info.type == Type::kI32) {
    const LockedBufferSpan<const int32_t> b_lock =
        b_info.buffer->Lock().As<const int32_t>();
    if (b_lock.size() != 1) {
      return Tensor<Mixins...>(
          absl::InvalidArgumentError(
              "The reduction axis tensor must contain exactly 1 element."),
          loc);
    }
    raw_axis = b_lock.data()[0];
  } else if (b_info.type == Type::kI64) {
    const LockedBufferSpan<const int64_t> b_lock =
        b_info.buffer->Lock().As<const int64_t>();
    if (b_lock.size() != 1) {
      return Tensor<Mixins...>(
          absl::InvalidArgumentError(
              "The reduction axis tensor must contain exactly 1 element."),
          loc);
    }
    raw_axis = b_lock.data()[0];
  } else {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError(
            "The reduction axis tensor must have type kI32 or kI64."),
        loc);
  }
  const int64_t rank = static_cast<int64_t>(a_info.shape.size());
  int64_t axis = raw_axis;
  if (axis < 0) {
    axis += rank;
  }
  if (axis < 0 || axis >= rank) {
    return Tensor<Mixins...>(
        absl::InvalidArgumentError(
            absl::StrCat("ArgMin axis ", raw_axis,
                         " is out of bounds for tensor of rank ", rank, ".")),
        loc);
  }

  auto op = std::make_shared<graph::ArgMinOperation>();
  RegisterMixins<Mixins...>(op);
  op->output_type = output_type;
  AddInputs(op, a, b);
  Tensor<Mixins...> output = AddOutput(op, loc);
  LRT_TENSOR_ASSIGN_OR_RETURN(graph::TensorInformation & o_info,
                              GetInfo(output.GetRaw()));
  o_info.type = output_type;
  o_info.shape = {};
  for (int64_t i = 0; i < rank; ++i) {
    if (i != axis) {
      o_info.shape.push_back(a_info.shape[i]);
    }
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> BatchMatMul(
    Tensor<Mixins...> x, Tensor<Mixins...> y, bool adj_x = false,
    bool adj_y = false,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::BatchMatMulOperation>();
  RegisterMixins<Mixins...>(op);
  op->adj_x = adj_x;
  op->adj_y = adj_y;
  AddInputs(op, x, y);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& x_info = *GetInfo(x.GetRaw());
  const graph::TensorInformation& y_info = *GetInfo(y.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  std::vector<int> x_shape = x_info.shape;
  std::vector<int> y_shape = y_info.shape;
  if (x_shape.size() < 2 || y_shape.size() < 2) {
    std::string x_shape_str = absl::StrJoin(x_shape, ",");
    std::string y_shape_str = absl::StrJoin(y_shape, ",");
    return Tensor<Mixins...>(
        graph::ErrorTensor(absl::InvalidArgumentError(absl::StrCat(
            "Input tensors for BatchMatMul must have rank >= 2. x_name: ",
            x.GetName(), " y_name: ", y.GetName(), " x_shape: ", x_shape_str,
            " y_shape: ", y_shape_str))));
  }
  if (adj_x) {
    std::swap(x_shape[x_shape.size() - 2], x_shape[x_shape.size() - 1]);
  }
  if (adj_y) {
    std::swap(y_shape[y_shape.size() - 2], y_shape[y_shape.size() - 1]);
  }

  if (x_shape.back() != y_shape[y_shape.size() - 2]) {
    std::string x_shape_str = absl::StrJoin(x_shape, ",");
    std::string y_shape_str = absl::StrJoin(y_shape, ",");
    return Tensor<Mixins...>(
        graph::ErrorTensor(absl::InvalidArgumentError(absl::StrCat(
            "The inner dimensions of the input tensors must match. x_name: ",
            x.GetName(), " y_name: ", y.GetName(), " x_shape: ", x_shape_str,
            " y_shape: ", y_shape_str, " adj_x: ", adj_x, " adj_y: ", adj_y))));
  }

  // Compute multi-rank batch broadcasting for the outer dimensions, aligning
  // dimensions right-to-left and treating missing outer dims as 1.
  size_t x_rank = x_shape.size();
  size_t y_rank = y_shape.size();
  size_t max_rank = std::max(x_rank, y_rank);

  output_info.shape.resize(max_rank);
  output_info.shape[max_rank - 2] = x_shape[x_rank - 2];
  output_info.shape[max_rank - 1] = y_shape[y_rank - 1];

  for (size_t i = 1; i <= max_rank - 2; ++i) {
    int out_idx = max_rank - 2 - i;
    int x_idx = static_cast<int>(x_rank - 2) - static_cast<int>(i);
    int y_idx = static_cast<int>(y_rank - 2) - static_cast<int>(i);

    int x_dim = (x_idx >= 0) ? x_shape[x_idx] : 1;
    int y_dim = (y_idx >= 0) ? y_shape[y_idx] : 1;

    if (x_dim != y_dim && x_dim != 1 && y_dim != 1) {
      return absl::InvalidArgumentError(
          absl::StrCat("The batch dimensions of the input tensors must be "
                       "broadcastable. x_shape: ",
                       absl::StrJoin(x_info.shape, ","),
                       " y_shape: ", absl::StrJoin(y_info.shape, ",")));
    }
    output_info.shape[out_idx] = std::max(x_dim, y_dim);
  }

  output_info.type = x_info.type;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> FullyConnected(
    Tensor<Mixins...> input, Tensor<Mixins...> weights,
    std::optional<Tensor<Mixins...>> bias,
    FusedActivation activation = kActNone, bool keep_num_dims = true,
    bool asymmetric_quantize_inputs = false,
    FullyConnectedWeightsFormat weights_format = kWeightsFormatDefault,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::FullyConnectedOperation>();
  RegisterMixins<Mixins...>(op);
  op->activation = activation;
  op->keep_num_dims = keep_num_dims;
  op->asymmetric_quantize_inputs = asymmetric_quantize_inputs;
  op->weights_format = weights_format;
  AddInputs(op, input, weights);
  if (bias.has_value()) {
    AddInputs(op, bias.value());
  }
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& weights_info = *GetInfo(weights.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  if (input_info.shape.empty()) {
    return absl::InvalidArgumentError(
        "FullyConnected input must have rank >= 1.");
  }
  if (weights_info.shape.empty()) {
    return absl::InvalidArgumentError(
        "FullyConnected weights must have rank >= 1.");
  }
  if (keep_num_dims) {
    output_info.shape = input_info.shape;
    output_info.shape.back() = weights_info.shape[0];
  } else {
    int batch = 1;
    for (size_t i = 0; i < input_info.shape.size() - 1; ++i) {
      batch *= input_info.shape[i];
    }
    output_info.shape = {batch, weights_info.shape[0]};
  }
  output_info.type = input_info.type;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> FullyConnected(
    Tensor<Mixins...> input, Tensor<Mixins...> weights, Tensor<Mixins...> bias,
    FusedActivation activation = kActNone, bool keep_num_dims = true,
    bool asymmetric_quantize_inputs = false,
    FullyConnectedWeightsFormat weights_format = kWeightsFormatDefault,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  return FullyConnected(input, weights, std::optional(std::move(bias)),
                        activation, keep_num_dims, asymmetric_quantize_inputs,
                        weights_format, loc);
}

template <class... Mixins>
Tensor<Mixins...> FullyConnected(
    Tensor<Mixins...> input, Tensor<Mixins...> weights,
    FusedActivation activation = kActNone, bool keep_num_dims = true,
    bool asymmetric_quantize_inputs = false,
    FullyConnectedWeightsFormat weights_format = kWeightsFormatDefault,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  return FullyConnected(input, weights,
                        /*bias=*/std::optional<Tensor<Mixins...>>(std::nullopt),
                        activation, keep_num_dims, asymmetric_quantize_inputs,
                        weights_format, loc);
}

template <class... Mixins>
Tensor<Mixins...> AveragePool2D(
    Tensor<Mixins...> input, int filter_height, int filter_width, int stride_h,
    int stride_w, Padding padding, FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::AveragePool2DOperation>();
  RegisterMixins<Mixins...>(op);
  op->filter_height = filter_height;
  op->filter_width = filter_width;
  op->stride_h = stride_h;
  op->stride_w = stride_w;
  op->padding = padding;
  op->activation = activation;
  AddInputs(op, input);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;

  if (input_info.shape.size() < 4) {
    return absl::InvalidArgumentError(
        "AveragePool2D input must be rank 4 (NHWC).");
  }
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];

  int output_h = 0;
  int output_w = 0;
  if (padding == kPaddingSame) {
    output_h = (input_h + stride_h - 1) / stride_h;
    output_w = (input_w + stride_w - 1) / stride_w;
  } else if (padding == kPaddingValid) {
    output_h = (input_h - filter_height) / stride_h + 1;
    output_w = (input_w - filter_width) / stride_w + 1;
  }

  output_info.shape = {input_info.shape[0], output_h, output_w,
                       input_info.shape[3]};

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> MaxPool2D(
    Tensor<Mixins...> input, int filter_height, int filter_width, int stride_h,
    int stride_w, Padding padding, FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::MaxPool2DOperation>();
  RegisterMixins<Mixins...>(op);
  op->filter_height = filter_height;
  op->filter_width = filter_width;
  op->stride_h = stride_h;
  op->stride_w = stride_w;
  op->padding = padding;
  op->activation = activation;
  AddInputs(op, input);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;

  if (input_info.shape.size() < 4) {
    return absl::InvalidArgumentError("MaxPool2D input must be rank 4 (NHWC).");
  }
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];

  int output_h = 0;
  int output_w = 0;
  if (padding == kPaddingSame) {
    output_h = (input_h + stride_h - 1) / stride_h;
    output_w = (input_w + stride_w - 1) / stride_w;
  } else if (padding == kPaddingValid) {
    output_h = (input_h - filter_height) / stride_h + 1;
    output_w = (input_w - filter_width) / stride_w + 1;
  }

  output_info.shape = {input_info.shape[0], output_h, output_w,
                       input_info.shape[3]};

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
TensorHandle Conv2DImpl(
    Tensor<Mixins...> input, Tensor<Mixins...> filter,
    absl::optional<Tensor<Mixins...>> bias, int stride_h, int stride_w,
    Padding padding, int dilation_h_factor, int dilation_w_factor,
    FusedActivation activation,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::Conv2DOperation>();
  RegisterMixins<Mixins...>(op);
  op->stride_h = stride_h;
  op->stride_w = stride_w;
  op->padding = padding;
  op->dilation_h_factor = dilation_h_factor;
  op->dilation_w_factor = dilation_w_factor;
  op->activation = activation;
  if (bias.has_value()) {
    AddInputs(op, input, filter, *bias);
  } else {
    AddInputs(op, input, filter);
  }
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& filter_info = *GetInfo(filter.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;

  if (input_info.shape.size() < 4 || filter_info.shape.size() < 4) {
    return TensorHandle(graph::ErrorTensor(absl::InvalidArgumentError(
        "Conv2D input and filter must be rank 4 (NHWC).")));
  }
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];
  const int filter_h = filter_info.shape[1];
  const int filter_w = filter_info.shape[2];
  const int output_channels = filter_info.shape[0];

  int output_h = 0;
  int output_w = 0;
  if (padding == kPaddingSame) {
    output_h = (input_h + stride_h - 1) / stride_h;
    output_w = (input_w + stride_w - 1) / stride_w;
  } else if (padding == kPaddingValid) {
    output_h =
        (input_h - (filter_h - 1) * dilation_h_factor - 1) / stride_h + 1;
    output_w =
        (input_w - (filter_w - 1) * dilation_w_factor - 1) / stride_w + 1;
  }

  output_info.shape = {input_info.shape[0], output_h, output_w,
                       output_channels};

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Conv2D(
    Tensor<Mixins...> input, Tensor<Mixins...> filter, Tensor<Mixins...> bias,
    int stride_h, int stride_w, Padding padding, int dilation_h_factor = 1,
    int dilation_w_factor = 1, FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  return Conv2DImpl(input, filter, absl::optional(bias), stride_h, stride_w,
                    padding, dilation_h_factor, dilation_w_factor, activation,
                    loc);
}

template <class... Mixins>
Tensor<Mixins...> Conv2D(
    Tensor<Mixins...> input, Tensor<Mixins...> filter, int stride_h,
    int stride_w, Padding padding, int dilation_h_factor = 1,
    int dilation_w_factor = 1, FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  return Conv2DImpl(input, filter, absl::optional<Tensor<Mixins...>>(),
                    stride_h, stride_w, padding, dilation_h_factor,
                    dilation_w_factor, activation, loc);
}

template <class... Mixins>
Tensor<Mixins...> DepthwiseConv2DImpl(
    Tensor<Mixins...> input, Tensor<Mixins...> filter,
    absl::optional<Tensor<Mixins...>> bias, int stride_h, int stride_w,
    Padding padding, int dilation_h_factor, int dilation_w_factor,
    int depth_multiplier, FusedActivation activation,
    absl::SourceLocation loc) {
  auto op = std::make_shared<graph::DepthwiseConv2DOperation>();
  RegisterMixins<Mixins...>(op);
  op->stride_h = stride_h;
  op->stride_w = stride_w;
  op->padding = padding;
  op->dilation_h_factor = dilation_h_factor;
  op->dilation_w_factor = dilation_w_factor;
  op->depth_multiplier = depth_multiplier;
  op->activation = activation;
  if (bias.has_value()) {
    AddInputs(op, input, filter, *bias);
  } else {
    AddInputs(op, input, filter);
  }
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& filter_info = *GetInfo(filter.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;

  if (input_info.shape.size() < 4 || filter_info.shape.size() < 4) {
    return absl::InvalidArgumentError(
        "DepthwiseConv2D input and filter must be rank 4 (NHWC).");
  }
  const int input_h = input_info.shape[1];
  const int input_w = input_info.shape[2];
  const int filter_h = filter_info.shape[1];
  const int filter_w = filter_info.shape[2];
  const int output_channels = filter_info.shape[3];

  int output_h = 0;
  int output_w = 0;
  if (padding == kPaddingSame) {
    output_h = (input_h + stride_h - 1) / stride_h;
    output_w = (input_w + stride_w - 1) / stride_w;
  } else if (padding == kPaddingValid) {
    output_h =
        (input_h - (filter_h - 1) * dilation_h_factor - 1) / stride_h + 1;
    output_w =
        (input_w - (filter_w - 1) * dilation_w_factor - 1) / stride_w + 1;
  }

  output_info.shape = {input_info.shape[0], output_h, output_w,
                       output_channels};

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> DepthwiseConv2D(
    Tensor<Mixins...> input, Tensor<Mixins...> filter, Tensor<Mixins...> bias,
    int stride_h, int stride_w, Padding padding, int dilation_h_factor = 1,
    int dilation_w_factor = 1, int depth_multiplier = 1,
    FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  return DepthwiseConv2DImpl(
      input, filter, absl::optional(bias), stride_h, stride_w, padding,
      dilation_h_factor, dilation_w_factor, depth_multiplier, activation, loc);
}

template <class... Mixins>
Tensor<Mixins...> DepthwiseConv2D(
    Tensor<Mixins...> input, Tensor<Mixins...> filter, int stride_h,
    int stride_w, Padding padding, int dilation_h_factor = 1,
    int dilation_w_factor = 1, int depth_multiplier = 1,
    FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  return DepthwiseConv2DImpl(input, filter, absl::optional<Tensor<Mixins...>>(),
                             stride_h, stride_w, padding, dilation_h_factor,
                             dilation_w_factor, depth_multiplier, activation,
                             loc);
}

template <class... Mixins>
Tensor<Mixins...> Concatenation(
    absl::Span<Tensor<Mixins...>> inputs, int axis,
    FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::ConcatenationOperation>();
  RegisterMixins<Mixins...>(op);
  op->axis = axis;
  op->activation = activation;
  AddInputs(op, inputs);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& first_input_info =
      *GetInfo(inputs[0].GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = first_input_info.type;
  output_info.shape = first_input_info.shape;
  if (axis < 0 || axis >= static_cast<int>(first_input_info.shape.size())) {
    return absl::InvalidArgumentError(
        "The Concatenation axis is out of range.");
  }
  for (size_t i = 1; i < inputs.size(); ++i) {
    const graph::TensorInformation& input_info = *GetInfo(inputs[i].GetRaw());
    output_info.shape[axis] += input_info.shape[axis];
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Concatenation(
    std::initializer_list<Tensor<Mixins...>> inputs, int axis,
    FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  std::vector input_storage(inputs);
  return Concatenation(absl::MakeSpan(input_storage), axis, activation, loc);
}

template <class... Mixins>
Tensor<Mixins...> Pack(
    absl::Span<Tensor<Mixins...>> inputs, int axis,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::PackOperation>();
  RegisterMixins<Mixins...>(op);
  op->axis = axis;
  AddInputs(op, inputs);
  Tensor<Mixins...> output = AddOutput(op, loc);
  if (inputs.empty()) {
    return absl::InvalidArgumentError("Pack requires at least one input.");
  }
  const graph::TensorInformation& first_input_info =
      *GetInfo(inputs[0].GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = first_input_info.type;
  output_info.shape = first_input_info.shape;
  if (axis < 0 || axis > static_cast<int>(first_input_info.shape.size())) {
    return absl::InvalidArgumentError("The Pack axis is out of range.");
  }
  output_info.shape.insert(output_info.shape.begin() + axis, inputs.size());

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Pack(
    std::initializer_list<Tensor<Mixins...>> inputs, int axis,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  std::vector input_storage(inputs);
  return Pack(absl::MakeSpan(input_storage), axis, loc);
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> Unpack(
    Tensor<Mixins...> input, int num, int axis,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::UnpackOperation>();
  RegisterMixins<Mixins...>(op);
  op->num = num;
  op->axis = axis;
  AddInputs(op, input);
  auto out_group = graph::NewTensorGroup(num, loc);
  op->outputs_group = out_group;
  out_group->producer = op;
  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(num);
  const graph::TensorInformation& input_info = GetInfo(input.GetRaw()).value();
  if (axis < 0 || axis >= static_cast<int>(input_info.shape.size())) {
    return {Tensor<Mixins...>(graph::ErrorTensor(
        absl::InvalidArgumentError("The Unpack axis is out of range.")))};
  }
  std::vector<int> output_shape = input_info.shape;
  output_shape.erase(output_shape.begin() + axis);
  for (int i = 0; i < num; ++i) {
    auto& output_info = out_group->tensor_infos[i];
    output_info.type = input_info.type;
    output_info.shape = output_shape;
    outputs.emplace_back(graph::GetTensor(i, out_group));
  }

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> Split(
    Tensor<Mixins...> input, Tensor<Mixins...> axis, int num_splits,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::SplitOperation>();
  RegisterMixins<Mixins...>(op);
  op->num_splits = num_splits;
  AddInputs(op, input, axis);

  auto out_group = graph::NewTensorGroup(num_splits, loc);
  op->outputs_group = out_group;
  out_group->producer = op;
  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(num_splits);
  const graph::TensorInformation& input_info = GetInfo(input.GetRaw()).value();
  const graph::TensorInformation& axis_info = GetInfo(axis.GetRaw()).value();
  int axis_val = 0;
  if (axis_info.buffer) {
    LockedBufferSpan<const int32_t> axis_lock =
        axis_info.buffer->Lock().As<const int32_t>();
    axis_val = axis_lock.data()[0];
  } else {
    // TODO(b/269489748): Support dynamic axis for shape inference.
    return {Tensor<Mixins...>(graph::ErrorTensor(absl::InvalidArgumentError(
        "Axis must be a constant tensor for Split.")))};
  }

  if (axis_val < 0) {
    axis_val += input_info.shape.size();
  }

  if (axis_val < 0 ||
      static_cast<size_t>(axis_val) >= input_info.shape.size()) {
    return {Tensor<Mixins...>(graph::ErrorTensor(
        absl::InvalidArgumentError("The Split axis is out of range.")))};
  }

  if (input_info.shape[axis_val] % num_splits != 0) {
    return {Tensor<Mixins...>(graph::ErrorTensor(absl::InvalidArgumentError(
        "Number of splits must evenly divide the dimension.")))};
  }

  std::vector<int> output_shape = input_info.shape;
  output_shape[axis_val] /= num_splits;

  for (int i = 0; i < num_splits; ++i) {
    auto& output_info = out_group->tensor_infos[i];
    output_info.type = input_info.type;
    output_info.shape = output_shape;
    outputs.emplace_back(graph::GetTensor(i, out_group));
  }

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> Split(
    Tensor<Mixins...> input, int axis, int num_splits,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> axis_tensor(
      {.type = Type::kI32,
       .shape = {},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({axis})});
  return Split(input, axis_tensor, num_splits, loc);
}

template <class... Mixins>
Tensor<Mixins...> SpaceToDepth(
    Tensor<Mixins...> input, int block_size,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::SpaceToDepthOperation>();
  RegisterMixins<Mixins...>(op);
  op->block_size = block_size;
  AddInputs(op, input);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;

  // TFLite space_to_depth supports 4D input [batch, height, width, depth]
  if (input_info.shape.size() == 4) {
    output_info.shape = {input_info.shape[0], input_info.shape[1] / block_size,
                         input_info.shape[2] / block_size,
                         input_info.shape[3] * block_size * block_size};
  } else {
    // Basic fallback to same shape if it doesn't match 4D
    output_info.shape = input_info.shape;
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> DepthToSpace(
    Tensor<Mixins...> input, int block_size,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::DepthToSpaceOperation>();
  RegisterMixins<Mixins...>(op);
  op->block_size = block_size;
  AddInputs(op, input);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;

  if (input_info.shape.size() == 4) {
    output_info.shape = {input_info.shape[0], input_info.shape[1] * block_size,
                         input_info.shape[2] * block_size,
                         input_info.shape[3] / (block_size * block_size)};
  } else {
    output_info.shape = input_info.shape;
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Transpose(
    Tensor<Mixins...> input, Tensor<Mixins...> perm,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& perm_info = *GetInfo(perm.GetRaw());
  ABSL_CHECK_EQ(perm_info.type, Type::kI32)
      << "Transpose only supports I32 permutation types.";
  auto op = std::make_shared<graph::TransposeOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input, perm);
  Tensor<Mixins...> output = AddOutput(op, loc);
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  if (perm_info.buffer) {
    const auto perm_data = perm_info.buffer->Lock().As<const int32_t>();
    const auto& input_shape = input_info.shape;
    if (perm_data.size() != input_shape.size()) {
      return absl::InvalidArgumentError(
          "Transpose permutation length must equal input rank.");
    }
    output_info.shape.resize(input_shape.size());
    for (size_t i = 0; i < perm_data.size(); ++i) {
      if (perm_data.data()[i] < 0 ||
          static_cast<size_t>(perm_data.data()[i]) >= input_shape.size()) {
        return absl::InvalidArgumentError(
            "Transpose permutation value is out of range.");
      }
      output_info.shape[i] = input_shape[perm_data.data()[i]];
    }
  } else {
    // If perm is not a constant, we cannot infer the shape at this time.
    // TODO(piyu): Support dynamic shape inference.
    output_info.shape = input_info.shape;
  }
  output_info.type = input_info.type;
  if (input_info.quantization) {
    if (auto quantization =
            input_info.quantization->As<const PerChannelAffineQuantization>();
        quantization.ok()) {
      auto output_quantization =
          std::make_shared<PerChannelAffineQuantization>(*quantization);
      if (perm_info.buffer) {
        const auto perm_data = perm_info.buffer->Lock().As<const int32_t>();
        for (size_t i = 0; i < perm_data.size(); ++i) {
          if (perm_data.data()[i] == quantization->quantized_dimension) {
            output_quantization->quantized_dimension = i;
            break;
          }
        }
      }
      output_info.quantization = std::move(output_quantization);
    } else if (auto quantization =
                   input_info.quantization->As<const BlockwiseQuantization>();
               quantization.ok()) {
      auto output_quantization =
          std::make_shared<BlockwiseQuantization>(*quantization);
      if (perm_info.buffer) {
        const auto perm_data = perm_info.buffer->Lock().As<const int32_t>();
        for (size_t i = 0; i < perm_data.size(); ++i) {
          if (perm_data.data()[i] == quantization->quantized_dimension) {
            output_quantization->quantized_dimension = i;
            break;
          }
        }
      }
      output_info.quantization = std::move(output_quantization);
    } else {
      output_info.quantization = input_info.quantization;
    }
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Transpose(
    Tensor<Mixins...> input, const std::vector<int>& perm,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> perm_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(perm.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(perm)});
  return Transpose(input, perm_tensor, loc);
}

template <class... Mixins>
Tensor<Mixins...> Tile(
    Tensor<Mixins...> input, Tensor<Mixins...> multiples,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& multiples_info = *GetInfo(multiples.GetRaw());
  ABSL_CHECK_EQ(multiples_info.type, Type::kI32)
      << "Tile only supports I32 multiples types.";
  auto op = std::make_shared<graph::TileOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input, multiples);
  Tensor<Mixins...> output = AddOutput(op, loc);
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  if (multiples_info.buffer) {
    const auto multiples_data =
        multiples_info.buffer->Lock().As<const int32_t>();
    const auto& input_shape = input_info.shape;
    if (multiples_data.size() != input_shape.size()) {
      return absl::InvalidArgumentError(
          "Tile multiples length must equal input rank.");
    }
    output_info.shape.resize(input_shape.size());
    for (size_t i = 0; i < multiples_data.size(); ++i) {
      output_info.shape[i] = input_shape[i] * multiples_data.data()[i];
    }
  } else {
    // If multiples is not a constant, we cannot infer the shape at this time.
    // TODO(piyu): Support dynamic shape inference.
    output_info.shape = input_info.shape;
  }
  output_info.type = input_info.type;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Tile(
    Tensor<Mixins...> input, const std::vector<int>& multiples,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> multiples_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(multiples.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(multiples)});
  return Tile(input, multiples_tensor, loc);
}

template <class... Mixins>
Tensor<Mixins...> Gelu(
    Tensor<Mixins...> input, bool approximate = false,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::GeluOperation>();
  RegisterMixins<Mixins...>(op);
  op->approximate = approximate;
  AddInputs(op, input);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Cast(
    Tensor<Mixins...> input, Type to,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  if (input.GetType() == to) {
    return input;
  }
  auto op = std::make_shared<graph::CastOperation>();
  RegisterMixins<Mixins...>(op);
  op->to = to;
  AddInputs(op, input);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = to;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

inline absl::StatusOr<std::vector<int>> BroadcastShapes(
    const std::vector<int>& shape1, const std::vector<int>& shape2) {
  if (shape1.empty()) return shape2;
  if (shape2.empty()) return shape1;

  const auto& s1 = shape1.size() > shape2.size() ? shape1 : shape2;
  const auto& s2 = shape1.size() > shape2.size() ? shape2 : shape1;
  std::vector<int> result_shape(s1.size());
  const int rank_diff = s1.size() - s2.size();

  for (int i = s1.size() - 1; i >= 0; --i) {
    const int dim1 = s1[i];
    const int dim2 = (i >= rank_diff) ? s2[i - rank_diff] : 1;

    if (dim1 != dim2 && dim1 != 1 && dim2 != 1) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Shapes are not broadcast-compatible: ", absl::StrJoin(shape1, ","),
          " vs ", absl::StrJoin(shape2, ",")));
    }
    result_shape[i] = std::max(dim1, dim2);
  }
  return result_shape;
}

template <class... Mixins>
Tensor<Mixins...> Select(
    Tensor<Mixins...> condition, Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::SelectOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, condition, a, b);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& condition_info = *GetInfo(condition.GetRaw());
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  const graph::TensorInformation& b_info = *GetInfo(b.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  if (a_info.shape != b_info.shape) {
    return absl::InvalidArgumentError(
        absl::StrCat("Shapes of a and b must match for Select. a: ",
                     absl::StrJoin(a_info.shape, ","),
                     " b: ", absl::StrJoin(b_info.shape, ",")));
  }
  // In TFLite, Select condition can be a 1D tensor with length matching the
  // first dimension of the inputs, or match the inputs completely.
  if (condition_info.shape != a_info.shape) {
    if (condition_info.shape.size() != 1 || a_info.shape.empty() ||
        condition_info.shape[0] != a_info.shape[0]) {
      return absl::InvalidArgumentError(
          absl::StrCat("Shape of condition must match a and b or be 1D with "
                       "length matching the first dimension. condition: ",
                       absl::StrJoin(condition_info.shape, ","),
                       " a: ", absl::StrJoin(a_info.shape, ",")));
    }
  }

  output_info.shape = a_info.shape;
  output_info.type = a_info.type;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> SelectV2(
    Tensor<Mixins...> condition, Tensor<Mixins...> a, Tensor<Mixins...> b,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::SelectV2Operation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, condition, a, b);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& condition_info = *GetInfo(condition.GetRaw());
  const graph::TensorInformation& a_info = *GetInfo(a.GetRaw());
  const graph::TensorInformation& b_info = *GetInfo(b.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  auto broadcast_ab = BroadcastShapes(a_info.shape, b_info.shape);
  if (!broadcast_ab.ok()) {
    return broadcast_ab.status();
  }
  auto final_shape = BroadcastShapes(condition_info.shape, *broadcast_ab);
  if (!final_shape.ok()) {
    return final_shape.status();
  }

  output_info.shape = *final_shape;
  output_info.type = a_info.type;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Slice(
    Tensor<Mixins...> input, Tensor<Mixins...> begin, Tensor<Mixins...> size,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::SliceOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input, begin, size);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& size_info = *GetInfo(size.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;
  if (size_info.buffer) {
    const auto size_data = size_info.buffer->Lock().As<const int32_t>();
    if (size_data.size() != input_info.shape.size()) {
      return absl::InvalidArgumentError(
          "Slice size tensor length must equal input rank.");
    }
    output_info.shape.assign(size_data.begin(), size_data.end());
    absl::Span<const int32_t> begin_data;
    std::optional<LockedBufferSpan<const std::byte>> begin_lock;
    if (auto begin_info = GetInfo(begin.GetRaw());
        begin_info.ok() && begin_info->buffer != nullptr) {
      begin_lock.emplace(begin_info->buffer->Lock());
      begin_data = begin_lock->As<const int32_t>();
    }
    for (size_t i = 0; i < output_info.shape.size(); ++i) {
      if (input_info.shape[i] < 0) {
        if (output_info.shape[i] <= -1) {
          output_info.shape[i] = -1;
        }
        continue;
      }
      const int32_t raw_begin =
          i < begin_data.size() ? begin_data[i] : int32_t{0};
      const int32_t eff_begin =
          raw_begin < 0 ? (input_info.shape[i] + raw_begin) : raw_begin;
      if (output_info.shape[i] <= -1) {
        const int32_t tail_trim = -1 - output_info.shape[i];
        output_info.shape[i] = input_info.shape[i] - eff_begin - tail_trim;
      }
    }
  } else {
    // If size is not a constant, we cannot infer the shape at this time.
    // TODO(b/269489748): Support dynamic shape inference.
    output_info.shape = input_info.shape;
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Slice(
    Tensor<Mixins...> input, const std::vector<int>& begin,
    const std::vector<int>& size,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> begin_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(begin.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(begin)});
  Tensor<Mixins...> size_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(size.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(size)});
  return Slice(input, begin_tensor, size_tensor, loc);
}

template <class... Mixins>
Tensor<Mixins...> EmbeddingLookup(
    Tensor<Mixins...> ids, Tensor<Mixins...> value,
    Type output_type = Type::kFP32,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::EmbeddingLookupOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, ids, value);
  Tensor<Mixins...> output = AddOutput(op, loc);

  const graph::TensorInformation& value_info = *GetInfo(value.GetRaw());
  const graph::TensorInformation& ids_info = *GetInfo(ids.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  output_info.type = output_type;

  if (value_info.shape.empty()) {
    return absl::InvalidArgumentError(
        "EmbeddingLookup value must have rank >= 1.");
  }
  output_info.shape = ids_info.shape;
  output_info.shape.push_back(value_info.shape.back());

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> EmbeddingLookup(
    const std::vector<int>& ids, Tensor<Mixins...> value,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> ids_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(ids.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(ids)});
  return EmbeddingLookup(ids_tensor, value, Type::kFP32, loc);
}

template <class... Mixins>
Tensor<Mixins...> DynamicUpdateSlice(
    Tensor<Mixins...> operand, Tensor<Mixins...> update,
    Tensor<Mixins...> start_indices,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::DynamicUpdateSliceOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, operand, update, start_indices);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& operand_info = *GetInfo(operand.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = operand_info.shape;
  output_info.type = operand_info.type;
  output_info.quantization = operand_info.quantization;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> DynamicUpdateSlice(
    Tensor<Mixins...> operand, Tensor<Mixins...> update,
    const std::vector<int>& start_indices,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> start_indices_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(start_indices.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(start_indices)});
  return DynamicUpdateSlice(operand, update, start_indices_tensor, loc);
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> Custom(
    absl::Span<Tensor<Mixins...>> inputs, std::string custom_code,
    std::vector<uint8_t> custom_options,
    const std::vector<std::vector<int>>& output_shapes,
    const std::vector<Type>& output_types,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::CustomOperation>();
  RegisterMixins<Mixins...>(op);
  op->custom_code = std::move(custom_code);
  op->custom_options = std::move(custom_options);
  for (auto& input : inputs) {
    AddInputs(op, input);
  }

  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(output_shapes.size());
  for (size_t i = 0; i < output_shapes.size(); ++i) {
    Tensor<Mixins...> output = AddOutput(op, loc);
    graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
    output_info.shape = output_shapes[i];
    output_info.type = output_types[i];
    outputs.push_back(output);
  }
  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> Custom(
    std::initializer_list<Tensor<Mixins...>> inputs, std::string custom_code,
    std::vector<uint8_t> custom_options,
    const std::vector<std::vector<int>>& output_shapes,
    const std::vector<Type>& output_types,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  std::vector input_storage(inputs);
  return Custom(absl::MakeSpan(input_storage), std::move(custom_code),
                std::move(custom_options), output_shapes, output_types, loc);
}

template <class... Mixins, typename Lambda, typename... Inputs>
auto StableHLOComposite(StableHLOCompositeOptions options,
                        Lambda&& decomposition, Tensor<Mixins...> first_input,
                        Inputs... remaining_inputs) {
  auto op = std::make_shared<graph::StableHLOCompositeOperation>();
  RegisterMixins<Mixins...>(op);
  op->name = std::move(options.name);
  op->composite_attributes = std::move(options.composite_attributes);
  op->version = options.version;

  auto decomposition_inputs = std::make_tuple(
      internal::CloneStableHLOCompositeInput(first_input),
      internal::CloneStableHLOCompositeInput(remaining_inputs)...);
  std::vector<TensorHandle> flat_decomposition_inputs;
  internal::FlattenStableHLOCompositeTensors(decomposition_inputs,
                                             flat_decomposition_inputs);
  op->decomposition_inputs.reserve(flat_decomposition_inputs.size());
  for (size_t i = 0; i < flat_decomposition_inputs.size(); ++i) {
    TensorHandle& input = flat_decomposition_inputs[i];
    GetInfo(input.GetRaw())->name =
        absl::StrCat(op->name, "/decomposition_input_", i);
    op->decomposition_inputs.push_back(input.GetRaw());
  }
  auto decomposition_outputs =
      std::apply(std::forward<Lambda>(decomposition), decomposition_inputs);

  std::vector<TensorHandle> flat_decomposition_outputs;
  internal::FlattenStableHLOCompositeTensors(decomposition_outputs,
                                             flat_decomposition_outputs);
  op->decomposition_outputs.reserve(flat_decomposition_outputs.size());
  for (const TensorHandle& output : flat_decomposition_outputs) {
    op->decomposition_outputs.push_back(output.GetRaw());
  }

  AddInputs(op, first_input, remaining_inputs...);
  auto outputs = internal::CreateStableHLOCompositeOutputsLike<Mixins...>(
      decomposition_outputs, op, absl::SourceLocation::current());
  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins, typename Lambda, typename... Inputs>
auto StableHLOComposite(std::string name, Lambda&& decomposition,
                        Tensor<Mixins...> first_input,
                        Inputs... remaining_inputs) {
  return StableHLOComposite(StableHLOCompositeOptions{.name = std::move(name)},
                            std::forward<Lambda>(decomposition), first_input,
                            remaining_inputs...);
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> TopK(
    Tensor<Mixins...> input, Tensor<Mixins...> k,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::TopKOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input, k);

  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(2);

  Tensor<Mixins...> values = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& values_info = *GetInfo(values.GetRaw());
  values_info.type = input_info.type;
  values_info.shape = input_info.shape;
  if (values_info.shape.empty()) {
    auto error = absl::InvalidArgumentError("TopK input must have rank >= 1.");
    return {Tensor<Mixins...>(graph::ErrorTensor(error)),
            Tensor<Mixins...>(graph::ErrorTensor(error))};
  }
  if (GetInfo(k.GetRaw())->buffer == nullptr) {
    auto error =
        absl::InvalidArgumentError("TopK k tensor must have a buffer.");
    return {Tensor<Mixins...>(graph::ErrorTensor(error)),
            Tensor<Mixins...>(graph::ErrorTensor(error))};
  }
  LockedBufferSpan<const int32_t> k_lock =
      GetInfo(k.GetRaw())->buffer->Lock().template As<const int32_t>();
  if (k_lock.size() < 1) {
    auto error = absl::InvalidArgumentError(
        "TopK k tensor buffer must contain at least one element.");
    return {Tensor<Mixins...>(graph::ErrorTensor(error)),
            Tensor<Mixins...>(graph::ErrorTensor(error))};
  }
  const int k_val = k_lock.data()[0];
  values_info.shape.back() = k_val;
  outputs.push_back(values);

  Tensor<Mixins...> indices = AddOutput(op, loc);
  graph::TensorInformation& indices_info = *GetInfo(indices.GetRaw());
  indices_info.type = Type::kI32;
  indices_info.shape = input_info.shape;
  indices_info.shape.back() = k_val;
  outputs.push_back(indices);

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> TopK(
    Tensor<Mixins...> input, int k,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> k_tensor(
      {.type = Type::kI32,
       .shape = {},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({k})});
  return TopK(input, k_tensor, loc);
}

template <class... Mixins>
Tensor<Mixins...> Cumsum(
    Tensor<Mixins...> input, Tensor<Mixins...> axis, bool exclusive = false,
    bool reverse = false,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::CumsumOperation>();
  RegisterMixins<Mixins...>(op);
  op->exclusive = exclusive;
  op->reverse = reverse;
  AddInputs(op, input, axis);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Cumsum(
    Tensor<Mixins...> input, int axis, bool exclusive = false,
    bool reverse = false,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> axis_tensor(
      {.type = Type::kI32,
       .shape = {},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({axis})});
  return Cumsum(input, axis_tensor, exclusive, reverse, loc);
}

template <class... Mixins>
Tensor<Mixins...> Reverse(
    Tensor<Mixins...> input, Tensor<Mixins...> axes,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::ReverseOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input, axes);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.shape = input_info.shape;
  output_info.type = input_info.type;

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Gather(
    Tensor<Mixins...> input, Tensor<Mixins...> indices, int axis,
    int batch_dims = 0,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::GatherOperation>();
  RegisterMixins<Mixins...>(op);
  op->axis = axis;
  op->batch_dims = batch_dims;
  AddInputs(op, input, indices);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& indices_info = *GetInfo(indices.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;
  output_info.shape.clear();
  int resolved_axis = axis;
  if (resolved_axis < 0) {
    resolved_axis += static_cast<int>(input_info.shape.size());
  }
  if (resolved_axis < 0 ||
      resolved_axis >= static_cast<int>(input_info.shape.size())) {
    return absl::InvalidArgumentError("The Gather axis is out of range.");
  }
  op->axis = resolved_axis;
  if (batch_dims < 0 ||
      batch_dims > static_cast<int>(indices_info.shape.size())) {
    return absl::InvalidArgumentError("The Gather batch_dims is out of range.");
  }
  int i = 0;
  for (; i < resolved_axis; ++i) {
    output_info.shape.push_back(input_info.shape[i]);
  }
  output_info.shape.insert(output_info.shape.end(),
                           indices_info.shape.begin() + batch_dims,
                           indices_info.shape.end());
  for (i = resolved_axis + 1; i < static_cast<int>(input_info.shape.size());
       ++i) {
    output_info.shape.push_back(input_info.shape[i]);
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> OneHot(
    Tensor<Mixins...> indices, Tensor<Mixins...> depth,
    Tensor<Mixins...> on_value, Tensor<Mixins...> off_value, int axis = -1,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::OneHotOperation>();
  RegisterMixins<Mixins...>(op);
  op->axis = axis;
  AddInputs(op, indices, depth, on_value, off_value);
  Tensor<Mixins...> output = AddOutput(op, loc);

  const graph::TensorInformation& indices_info = *GetInfo(indices.GetRaw());
  const graph::TensorInformation& depth_info = *GetInfo(depth.GetRaw());
  const graph::TensorInformation& on_value_info = *GetInfo(on_value.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  output_info.type = on_value_info.type;

  int resolved_axis = axis;
  if (resolved_axis < 0) {
    resolved_axis += indices_info.shape.size() + 1;
  }

  output_info.shape = indices_info.shape;
  int depth_val = -1;
  if (depth_info.buffer) {
    LockedBufferSpan<const int32_t> depth_lock =
        depth_info.buffer->Lock().template As<const int32_t>();
    depth_val = depth_lock.data()[0];
  }
  if (resolved_axis < 0 ||
      resolved_axis > static_cast<int>(indices_info.shape.size())) {
    return absl::InvalidArgumentError("The OneHot axis is out of range.");
  }
  output_info.shape.insert(output_info.shape.begin() + resolved_axis,
                           depth_val);

  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> GatherNd(
    Tensor<Mixins...> input, Tensor<Mixins...> indices,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::GatherNdOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input, indices);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& indices_info = *GetInfo(indices.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());

  output_info.type = input_info.type;
  output_info.shape.clear();

  int indices_ndims = indices_info.shape.size();
  int input_ndims = input_info.shape.size();
  if (indices_info.shape.empty()) {
    return absl::InvalidArgumentError("GatherNd indices must have rank >= 1.");
  }
  int index_depth = indices_info.shape.back();
  if (index_depth < 0 || index_depth > input_ndims) {
    return absl::InvalidArgumentError("GatherNd index depth is out of range.");
  }
  int outer_dims = indices_ndims - 1;

  for (int i = 0; i < outer_dims; ++i) {
    output_info.shape.push_back(indices_info.shape[i]);
  }
  for (int i = index_depth; i < input_ndims; ++i) {
    output_info.shape.push_back(input_info.shape[i]);
  }

  graph::OpDebugger::DebugOp(*op);
  return output;
}

// Performs an element-wise `Quantize` operation.
template <class... Mixins>
Tensor<Mixins...> Quantize(
    Tensor<Mixins...> a, Type type, std::vector<float> scale,
    std::vector<int64_t> zero_point,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::QuantizeOperation>();
  RegisterMixins<Mixins...>(op);
  auto status = CheckUnaryElementwiseOp(a.GetRaw());
  if (!status.ok()) {
    return {status, loc};
  }
  op->inputs = {a.GetRaw()};
  auto out_group = graph::NewTensorGroup(1, loc);
  op->outputs_group = out_group;
  out_group->producer = std::move(op);
  auto& out_info = out_group->tensor_infos[0];
  auto& a_info = graph::GetInfo(a.GetRaw()).value();
  out_info.shape = a_info.shape;
  out_info.type = type;
  auto quantization = std::make_shared<graph::PerChannelAffineQuantization>();
  quantization->scales = scale;
  quantization->zero_points = zero_point;
  quantization->quantized_dimension = 0;
  out_info.quantization = quantization;

  graph::OpDebugger::DebugOp(*out_group->producer);
  a_info.consumers.push_back(out_group->producer);
  Tensor<Mixins...> output(graph::GetTensor(0, out_group));
  return output;
}

// Performs an element-wise `Dequantize` operation.
template <class... Mixins>
Tensor<Mixins...> Dequantize(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::DequantizeOperation>();
  RegisterMixins<Mixins...>(op);
  auto status = CheckUnaryElementwiseOp(a.GetRaw());
  if (!status.ok()) {
    return {status, loc};
  }
  op->inputs = {a.GetRaw()};
  auto out_group = graph::NewTensorGroup(1, loc);
  op->outputs_group = out_group;
  out_group->producer = std::move(op);
  auto& out_info = out_group->tensor_infos[0];
  auto& a_info = graph::GetInfo(a.GetRaw()).value();
  out_info.shape = a_info.shape;
  out_info.type = Type::kFP32;
  out_info.quantization = nullptr;

  graph::OpDebugger::DebugOp(*out_group->producer);
  a_info.consumers.push_back(out_group->producer);
  Tensor<Mixins...> output(graph::GetTensor(0, out_group));
  return output;
}

template <class... Mixins>
Tensor<Mixins...> Probe(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::ProbeOperation, Mixins...>(loc, a);
  if (auto producer = graph::GetProducer(output.GetRaw());
      producer.ok() && *producer) {
    graph::OpDebugger::DebugOp(**producer);
  }
  return output;
}

// Inserts an IdentityOperation node and returns a distinct Tensor with the same
// shape, dtype, quantization, and values as `a` (rather than aliasing `a`
// directly).
template <class... Mixins>
Tensor<Mixins...> Identity(
    Tensor<Mixins...> a,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output =
      ElementwiseOp<graph::IdentityOperation, Mixins...>(loc, a);
  if (output.GetStatus().ok()) {
    output.SetQuantization(a.GetQuantization());
  }
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ResizeBilinear(
    Tensor<Mixins...> input, Tensor<Mixins...> size, bool align_corners = false,
    bool half_pixel_centers = false,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::ResizeBilinearOperation>();
  RegisterMixins<Mixins...>(op);
  op->align_corners = align_corners;
  op->half_pixel_centers = half_pixel_centers;
  AddInputs(op, input, size);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& size_info = *GetInfo(size.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;
  output_info.shape = input_info.shape;
  if (size_info.buffer) {
    const auto size_data = size_info.buffer->Lock().As<const int32_t>();
    if (output_info.shape.size() == 4 && size_data.size() == 2) {
      output_info.shape[1] = size_data.data()[0];
      output_info.shape[2] = size_data.data()[1];
    } else {
      output_info.shape = std::vector<int>(size_data.begin(), size_data.end());
    }
  }
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ResizeBilinear(
    Tensor<Mixins...> input, const std::vector<int>& size,
    bool align_corners = false, bool half_pixel_centers = false,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> size_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(size.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(size)});
  return ResizeBilinear(input, size_tensor, align_corners, half_pixel_centers,
                        loc);
}

template <class... Mixins>
Tensor<Mixins...> ResizeNearestNeighbor(
    Tensor<Mixins...> input, Tensor<Mixins...> size, bool align_corners = false,
    bool half_pixel_centers = false,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::ResizeNearestNeighborOperation>();
  RegisterMixins<Mixins...>(op);
  op->align_corners = align_corners;
  op->half_pixel_centers = half_pixel_centers;
  AddInputs(op, input, size);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  const graph::TensorInformation& size_info = *GetInfo(size.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;
  output_info.shape = input_info.shape;
  if (size_info.buffer) {
    const auto size_data = size_info.buffer->Lock().As<const int32_t>();
    if (output_info.shape.size() == 4 && size_data.size() == 2) {
      output_info.shape[1] = size_data.data()[0];
      output_info.shape[2] = size_data.data()[1];
    }
  }
  graph::OpDebugger::DebugOp(*op);
  return output;
}

template <class... Mixins>
Tensor<Mixins...> ResizeNearestNeighbor(
    Tensor<Mixins...> input, const std::vector<int>& size,
    bool align_corners = false, bool half_pixel_centers = false,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> size_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(size.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(size)});
  return ResizeNearestNeighbor(input, size_tensor, align_corners,
                               half_pixel_centers, loc);
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> NonMaxSuppressionV5(
    Tensor<Mixins...> boxes, Tensor<Mixins...> scores,
    Tensor<Mixins...> max_output_size, Tensor<Mixins...> iou_threshold,
    Tensor<Mixins...> score_threshold, Tensor<Mixins...> soft_nms_sigma,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  // max_output_size must be a constant tensor to ensure static output shapes.
  if (graph::GetInfo(max_output_size.GetRaw())->buffer == nullptr) {
    auto error = absl::InvalidArgumentError(
        "max_output_size must be a constant tensor.");
    return {Tensor<Mixins...>(graph::ErrorTensor(error)),
            Tensor<Mixins...>(graph::ErrorTensor(error)),
            Tensor<Mixins...>(graph::ErrorTensor(error))};
  }

  auto op = std::make_shared<graph::NonMaxSuppressionV5Operation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, boxes, scores, max_output_size, iou_threshold, score_threshold,
            soft_nms_sigma);

  auto out_group = graph::NewTensorGroup(3, loc);
  op->outputs_group = out_group;
  out_group->producer = op;

  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(3);

  // Output 0: selected_indices (Int32)
  auto& indices_info = out_group->tensor_infos[0];
  indices_info.type = Type::kI32;

  // Output 1: selected_scores (Float32)
  auto& scores_info = out_group->tensor_infos[1];
  scores_info.type = Type::kFP32;

  // Infer shape from max_output_size.
  if (auto* max_output_size_buffer =
          graph::GetInfo(max_output_size.GetRaw())->buffer.get()) {
    LockedBufferSpan<const int32_t> max_output_size_lock =
        max_output_size_buffer->Lock().template As<const int32_t>();
    const int max_output_size_val = *max_output_size_lock.data();
    indices_info.shape = {max_output_size_val};
    scores_info.shape = {max_output_size_val};
  }

  // Output 2: valid_outputs (Int32)
  auto& valid_outputs_info = out_group->tensor_infos[2];
  valid_outputs_info.type = Type::kI32;
  valid_outputs_info.shape = {};

  for (int i = 0; i < 3; ++i) {
    outputs.emplace_back(graph::GetTensor(i, out_group));
  }

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> NonMaxSuppressionV5(
    Tensor<Mixins...> boxes, Tensor<Mixins...> scores, int max_output_size,
    Tensor<Mixins...> iou_threshold, Tensor<Mixins...> score_threshold,
    Tensor<Mixins...> soft_nms_sigma,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> max_output_size_tensor(
      {.type = Type::kI32,
       .shape = {},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>({max_output_size})});
  return NonMaxSuppressionV5(boxes, scores, max_output_size_tensor,
                             iou_threshold, score_threshold, soft_nms_sigma,
                             loc);
}

template <class... Mixins>
std::vector<Tensor<Mixins...>> Lstm(
    Tensor<Mixins...> intermediate, Tensor<Mixins...> prev_state,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::LstmOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, intermediate, prev_state);

  auto out_group = graph::NewTensorGroup(2, loc);
  op->outputs_group = out_group;
  out_group->producer = op;

  std::vector<Tensor<Mixins...>> outputs;
  outputs.reserve(2);

  const graph::TensorInformation& prev_state_info =
      *GetInfo(prev_state.GetRaw());

  // Output 0: new_state
  auto& new_state_info = out_group->tensor_infos[0];
  new_state_info.type = prev_state_info.type;
  new_state_info.shape = prev_state_info.shape;
  outputs.emplace_back(graph::GetTensor(0, out_group));

  // Output 1: activation
  auto& activation_info = out_group->tensor_infos[1];
  activation_info.type = prev_state_info.type;
  activation_info.shape = prev_state_info.shape;
  outputs.emplace_back(graph::GetTensor(1, out_group));

  graph::OpDebugger::DebugOp(*op);
  return outputs;
}

template <class... Mixins>
Tensor<Mixins...> TransposeConv(
    Tensor<Mixins...> filter, Tensor<Mixins...> input, Tensor<Mixins...> bias,
    const std::vector<int>& output_shape, Padding padding, int stride_h,
    int stride_w, FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output_shape_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(output_shape.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(output_shape)});

  auto op = std::make_shared<graph::TransposeConvOperation>();
  RegisterMixins<Mixins...>(op);
  op->padding = padding;
  op->stride_h = stride_h;
  op->stride_w = stride_w;

  // TFLite TransposeConv inputs: output_shape, weights, input
  AddInputs(op, output_shape_tensor, filter, input);

  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;
  output_info.shape = output_shape;

  graph::OpDebugger::DebugOp(*op);
  // Handle Bias (Add)
  output = Add(output, bias, activation, loc);

  return output;
}

template <class... Mixins>
Tensor<Mixins...> TransposeConv2D(
    Tensor<Mixins...> filter, Tensor<Mixins...> input, Tensor<Mixins...> bias,
    const std::vector<int>& output_shape, Padding padding, int stride_h,
    int stride_w, FusedActivation activation = kActNone,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  Tensor<Mixins...> output_shape_tensor(
      {.type = Type::kI32,
       .shape = {static_cast<int>(output_shape.size())},
       .buffer = OwningCpuBuffer::Copy<Type::kI32>(output_shape)});

  auto op = std::make_shared<graph::TransposeConv2DOperation>();
  RegisterMixins<Mixins...>(op);
  op->padding = padding;
  op->stride_h = stride_h;
  op->stride_w = stride_w;

  AddInputs(op, output_shape_tensor, filter, input);

  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;
  output_info.shape = output_shape;

  graph::OpDebugger::DebugOp(*op);
  // Handle Bias (Add)
  output = Add(output, bias, activation, loc);

  return output;
}

template <class... Mixins>
Tensor<Mixins...> Rope(
    Tensor<Mixins...> input, Tensor<Mixins...> weights,
    absl::SourceLocation loc = absl::SourceLocation::current()) {
  auto op = std::make_shared<graph::RopeOperation>();
  RegisterMixins<Mixins...>(op);
  AddInputs(op, input, weights);
  Tensor<Mixins...> output = AddOutput(op, loc);
  const graph::TensorInformation& input_info = *GetInfo(input.GetRaw());
  graph::TensorInformation& output_info = *GetInfo(output.GetRaw());
  output_info.type = input_info.type;
  output_info.shape = input_info.shape;
  graph::OpDebugger::DebugOp(*op);
  return output;
}

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_ARITHMETIC_H_
