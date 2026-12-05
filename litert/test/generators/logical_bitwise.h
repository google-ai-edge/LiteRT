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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_LOGICAL_BITWISE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_LOGICAL_BITWISE_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_detail.h"
#include "litert/cc/internal/litert_rng.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/simple_binary.h"
#include "litert/core/model/ops/simple_unary.h"
#include "litert/core/util/tensor_layout_util.h"
#include "litert/test/generators/common.h"
#include "litert/test/generators/graph_helpers.h"
#include "tensor/arithmetic.h"
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace litert::testing {

// Generator for LOGICAL_NOT (bool -> bool).
template <typename Rank, typename MaxTensorSize = SizeC<1024>>
class LogicalNot : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> shape;
  };

  using Traits = TestLogicTraits<TypeList<bool>, TypeList<bool>, Params>;
  using Ptr = std::unique_ptr<LogicalNot>;

  static constexpr absl::string_view Name() { return "LogicalNot"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    RandomTensorType<kRank, kMaxTensorSize, LiteRtElementType(kElementType)>
        type;
    LITERT_ASSIGN_OR_RETURN(const auto tensor_type, type(rng));
    Params p;
    std::copy_n(std::cbegin(tensor_type.layout.dimensions), kRank,
                p.shape.begin());
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.shape));
    LITERT_ASSIGN_OR_RETURN(auto model, BuildGraph(params));
    return std::make_unique<LogicalNot>(std::move(params), std::move(model));
  }

  LogicalNot(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<bool>(params_.shape, device, data_builder);
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [input] = ref_in;
    auto [output] = ref_out;
    if (input.data.size() != output.data.size()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "LogicalNot input and output buffer sizes must match.");
    }
    LITERT_RETURN_IF_ERROR(litert::internal::ReferenceLogicalNot(
        input.data.data(), output.data.data(), input.data.size()));
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static constexpr size_t kRank = Rank::value;
  static constexpr size_t kMaxTensorSize = MaxTensorSize::value;
  static constexpr ElementType kElementType = GetElementType<bool>();

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> dims(params.shape.begin(), params.shape.end());
    TensorTf input = litert::tensor::Create(
        "input", litert::tensor::ApiType<bool>::value, dims);
    TensorTf output = litert::tensor::LogicalNot(input);
    output.SetName("output");
    return SaveTensorGraph({input}, {output});
  }

  Params params_;
};

// Shared TensorAPI broadcast binary generator for LOGICAL_AND, LOGICAL_OR, and
// BITWISE_XOR. Authoritatively validates and derives `output_shape` once so
// graph construction and reference evaluation always agree.
template <typename Rank1, typename Rank2, typename T, typename OpCode>
class BroadcastTensorApiBinaryOp : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank1::value> input1_shape{};
    std::array<Layout::Dim, Rank2::value> input2_shape{};
    std::array<Layout::Dim, std::max(Rank1::value, Rank2::value)>
        output_shape{};
  };

  using Traits = TestLogicTraits<TypeList<T, T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<BroadcastTensorApiBinaryOp>;

  static constexpr absl::string_view Name() {
    if constexpr (kOpCode == kLiteRtOpCodeTflBitwiseXor) {
      return "BitwiseXor";
    } else {
      return "LogicalBinary";
    }
  }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    BroadcastShapeOptions options;
    options.min_dim = 1;
    options.max_dim = 6;
    BroadcastShapes<kRank1, kRank2> shapes =
        SampleBroadcastShapes<kRank1, kRank2>(rng, options);
    Params p{shapes.lhs, shapes.rhs, shapes.output};
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidateAndNormalizeParams(params));
    LITERT_ASSIGN_OR_RETURN(auto model, BuildGraph(params));
    return std::make_unique<BroadcastTensorApiBinaryOp>(std::move(params),
                                                        std::move(model));
  }

  BroadcastTensorApiBinaryOp(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    VarBuffers inputs;
    inputs.reserve(2);
    LITERT_ASSIGN_OR_RETURN(
        auto lhs,
        MakeRandomBuffer<T>(params_.input1_shape, device, data_builder));
    LITERT_ASSIGN_OR_RETURN(
        auto rhs,
        MakeRandomBuffer<T>(params_.input2_shape, device, data_builder));
    inputs.push_back(std::move(lhs));
    inputs.push_back(std::move(rhs));
    return inputs;
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [lhs, rhs] = ref_in;
    auto [output] = ref_out;
    if constexpr (kOpCode == kLiteRtOpCodeTflLogicalAnd) {
      LITERT_RETURN_IF_ERROR(litert::internal::ReferenceLogicalAnd(
          ToConstTensorView(lhs), ToConstTensorView(rhs),
          ToTensorView(output)));
    } else if constexpr (kOpCode == kLiteRtOpCodeTflLogicalOr) {
      LITERT_RETURN_IF_ERROR(litert::internal::ReferenceLogicalOr(
          ToConstTensorView(lhs), ToConstTensorView(rhs),
          ToTensorView(output)));
    } else {
      LITERT_RETURN_IF_ERROR(litert::internal::ReferenceBitwiseXor<T>(
          ToConstTensorView(lhs), ToConstTensorView(rhs),
          ToTensorView(output)));
    }
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank1::value_type, size_t>);
  static_assert(std::is_same_v<typename Rank2::value_type, size_t>);
  static_assert(std::is_same_v<typename OpCode::value_type, LiteRtOpCode>);
  static constexpr size_t kRank1 = Rank1::value;
  static constexpr size_t kRank2 = Rank2::value;
  static constexpr size_t kMaxRank = std::max(kRank1, kRank2);
  static constexpr LiteRtOpCode kOpCode = OpCode::value;
  static_assert(kOpCode == kLiteRtOpCodeTflLogicalAnd ||
                kOpCode == kLiteRtOpCodeTflLogicalOr ||
                kOpCode == kLiteRtOpCodeTflBitwiseXor);
  static_assert(((kOpCode == kLiteRtOpCodeTflLogicalAnd ||
                  kOpCode == kLiteRtOpCodeTflLogicalOr) &&
                 std::is_same_v<T, bool>) ||
                    (kOpCode == kLiteRtOpCodeTflBitwiseXor &&
                     std::is_integral_v<T> && !std::is_same_v<T, bool>),
                "BroadcastTensorApiBinaryOp element type does not match op.");

  static Expected<void> ValidateAndNormalizeParams(Params& params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input1_shape));
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input2_shape));
    LITERT_ASSIGN_OR_RETURN(auto computed_out,
                            litert::internal::ComputeConcreteBroadcastShape(
                                params.input1_shape, params.input2_shape));
    const bool has_explicit_out =
        std::any_of(params.output_shape.begin(), params.output_shape.end(),
                    [](Layout::Dim d) { return d != 0; });
    for (size_t i = 0; i < kMaxRank; ++i) {
      if (has_explicit_out && params.output_shape[i] != computed_out[i]) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Supplied output_shape disagrees with broadcast shape.");
      }
      params.output_shape[i] = computed_out[i];
    }
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.output_shape));
    return {};
  }

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> dims1(params.input1_shape.begin(),
                               params.input1_shape.end());
    std::vector<int32_t> dims2(params.input2_shape.begin(),
                               params.input2_shape.end());
    TensorTf lhs =
        litert::tensor::Create("lhs", litert::tensor::ApiType<T>::value, dims1);
    TensorTf rhs =
        litert::tensor::Create("rhs", litert::tensor::ApiType<T>::value, dims2);
    TensorTf output = [&]() {
      if constexpr (kOpCode == kLiteRtOpCodeTflLogicalAnd) {
        return litert::tensor::LogicalAnd(lhs, rhs);
      } else if constexpr (kOpCode == kLiteRtOpCodeTflLogicalOr) {
        return litert::tensor::LogicalOr(lhs, rhs);
      } else {
        return litert::tensor::BitwiseXor(lhs, rhs);
      }
    }();
    output.SetName("output");
    return SaveTensorGraph({lhs, rhs}, {output});
  }

  Params params_;
};

// Generator for LOGICAL_AND and LOGICAL_OR with broadcasting.
template <typename Rank1, typename Rank2, typename OpCode>
using LogicalBinary = BroadcastTensorApiBinaryOp<Rank1, Rank2, bool, OpCode>;

// Generator for INT32 BITWISE_XOR with broadcasting.
template <typename Rank1, typename Rank2>
using BitwiseXor =
    BroadcastTensorApiBinaryOp<Rank1, Rank2, int32_t,
                               OpCodeC<kLiteRtOpCodeTflBitwiseXor>>;

// Generator for UINT32 RIGHT_SHIFT with constant shift in [0, 31].
template <typename Rank, typename MaxTensorSize = SizeC<1024>>
class RightShift : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> shape;
    uint32_t shift = 1;
  };

  using Traits =
      TestLogicTraits<TypeList<uint32_t>, TypeList<uint32_t>, Params>;
  using Ptr = std::unique_ptr<RightShift>;

  static constexpr absl::string_view Name() { return "RightShift"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    RandomTensorType<kRank, kMaxTensorSize, LiteRtElementType(kElementType)>
        type;
    LITERT_ASSIGN_OR_RETURN(const auto tensor_type, type(rng));
    Params p;
    std::copy_n(std::cbegin(tensor_type.layout.dimensions), kRank,
                p.shape.begin());
    std::uniform_int_distribution<uint32_t> shift_dist(0, 31);
    p.shift = shift_dist(rng);
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.shape));
    if (params.shift >= 32) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "RightShift shift must be in [0, 31].");
    }
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<RightShift>(std::move(params), std::move(model));
  }

  RightShift(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<uint32_t>(params_.shape, device, data_builder);
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [input] = ref_in;
    auto [output] = ref_out;
    static constexpr std::array<int32_t, 1> kShiftDims = {1};
    const ConstTensorView<uint32_t> shift_view{
        absl::MakeConstSpan(&params_.shift, 1), kShiftDims};
    LITERT_RETURN_IF_ERROR(litert::internal::ReferenceRightShift<uint32_t>(
        ToConstTensorView(input), shift_view, ToTensorView(output)));
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static constexpr size_t kRank = Rank::value;
  static constexpr size_t kMaxTensorSize = MaxTensorSize::value;
  static constexpr ElementType kElementType = GetElementType<uint32_t>();

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> dims(params.shape.begin(), params.shape.end());
    TensorTf lhs = litert::tensor::Create(
        "lhs", litert::tensor::ApiType<uint32_t>::value, dims);
    TensorTf shift(
        {.type = litert::tensor::Type::kU32,
         .shape = {1},
         .buffer =
             litert::tensor::OwningCpuBuffer::Copy<litert::tensor::Type::kU32>(
                 {params.shift})});
    shift.SetName("shift");
    TensorTf output = litert::tensor::RightShift(lhs, shift);
    output.SetName("output");
    return SaveTensorGraph({lhs}, {output});
  }

  Params params_;
};

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_LOGICAL_BITWISE_H_
