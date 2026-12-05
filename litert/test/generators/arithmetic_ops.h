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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_ARITHMETIC_OPS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_ARITHMETIC_OPS_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"  // from @com_google_absl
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
#include "litert/test/generators/common.h"
#include "litert/test/generators/graph_helpers.h"
#include "tensor/arithmetic.h"
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace litert::testing {

// Generator for ADD_N with N inputs (fp32, int32).
template <typename Rank, typename T, typename NumInputsC,
          typename MaxTensorSize = SizeC<1024>>
class AddN : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> shape;
  };

  using Traits =
      TestLogicTraits<typename RepeatTypeList<T, NumInputsC::value>::Type,
                      TypeList<T>, Params>;
  using Ptr = std::unique_ptr<AddN>;

  static constexpr absl::string_view Name() { return "AddN"; }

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
    return std::make_unique<AddN>(std::move(params), std::move(model));
  }

  AddN(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override {
    if constexpr (std::is_integral_v<T>) {
      return ExactSpec();
    }
    return TestGraph::GetConformanceSpec();
  }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    RandomTensorDataBuilder b = data_builder;
    if constexpr (std::is_integral_v<T>) {
      if (!b.IsIntDummy()) {
        b.SetIntRange(-1000, 1000);
      }
    }
    VarBuffers inputs;
    inputs.reserve(kNumInputs);
    for (size_t i = 0; i < kNumInputs; ++i) {
      LITERT_ASSIGN_OR_RETURN(
          auto buf, MakeRandomBuffer<T>(params_.shape, device, b, -2.0f, 2.0f));
      inputs.push_back(std::move(buf));
    }
    return inputs;
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [output] = ref_out;
    const size_t expected_size = output.data.size();
    bool sizes_ok = true;
    const std::array<const T*, kNumInputs> ptrs = std::apply(
        [&](const auto&... views) {
          sizes_ok = ((views.data.size() == expected_size) && ...);
          return std::array<const T*, kNumInputs>{views.data.data()...};
        },
        ref_in);
    if (!sizes_ok) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "AddN input and output buffer sizes must match.");
    }
    LITERT_RETURN_IF_ERROR(litert::internal::ReferenceAddN<T>(
        ptrs, output.data.data(), expected_size));
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static_assert(std::is_same_v<typename NumInputsC::value_type, size_t>);
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, int32_t>,
                "AddN generator supports float and int32_t.");
  static constexpr size_t kRank = Rank::value;
  static constexpr size_t kNumInputs = NumInputsC::value;
  static_assert(kNumInputs >= 2);
  static constexpr size_t kMaxTensorSize = MaxTensorSize::value;
  static constexpr ElementType kElementType = GetElementType<T>();

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    std::vector<int32_t> dims(params.shape.begin(), params.shape.end());
    std::vector<TensorDetails> op_inputs(kNumInputs);
    for (size_t i = 0; i < kNumInputs; ++i) {
      op_inputs[i] = TensorDetails{dims, LiteRtElementType(kElementType),
                                   absl::StrCat("input_", i)};
    }
    std::vector<TensorDetails> op_outputs(1);
    op_outputs[0] =
        TensorDetails{dims, LiteRtElementType(kElementType), "output"};
    return SingleOpModel<kLiteRtOpCodeTflAddN>(op_inputs, op_outputs);
  }

  Params params_;
};

// Generator for INT32 FLOOR_DIV and FLOOR_MOD with a non-zero constant divisor
// (randomly sampled from `[2, 16]`).
template <typename Rank, typename T, typename OpCode,
          typename MaxTensorSize = SizeC<1024>>
class FloorConstDiv : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> shape;
    int32_t divisor = 2;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<FloorConstDiv>;

  static constexpr absl::string_view Name() { return "FloorConstDiv"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    RandomTensorType<kRank, kMaxTensorSize, LiteRtElementType(kElementType)>
        type;
    LITERT_ASSIGN_OR_RETURN(const auto tensor_type, type(rng));
    Params p;
    std::copy_n(std::cbegin(tensor_type.layout.dimensions), kRank,
                p.shape.begin());
    std::uniform_int_distribution<int32_t> div_dist(2, 16);
    p.divisor = div_dist(rng);
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.shape));
    if (params.divisor == 0) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "FloorConstDiv divisor must be non-zero.");
    }
    LITERT_ASSIGN_OR_RETURN(auto model, BuildGraph(params));
    return std::make_unique<FloorConstDiv>(std::move(params), std::move(model));
  }

  FloorConstDiv(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    RandomTensorDataBuilder b = data_builder;
    if (!b.IsIntDummy()) {
      b.SetIntRange(-1000, 1000);
    }
    return MakeSingleRandomInput<T>(params_.shape, device, b);
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [input] = ref_in;
    auto [output] = ref_out;
    static constexpr std::array<int32_t, 1> kDivDims = {1};
    const ConstTensorView<T> div_view{absl::MakeConstSpan(&params_.divisor, 1),
                                      kDivDims};
    if constexpr (kOpCode == kLiteRtOpCodeTflFloorDiv) {
      LITERT_RETURN_IF_ERROR(litert::internal::ReferenceFloorDiv<T>(
          ToConstTensorView(input), div_view, ToTensorView(output)));
    } else {
      LITERT_RETURN_IF_ERROR(litert::internal::ReferenceFloorMod<T>(
          ToConstTensorView(input), div_view, ToTensorView(output)));
    }
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static_assert(std::is_same_v<typename OpCode::value_type, LiteRtOpCode>);
  static constexpr size_t kRank = Rank::value;
  static constexpr LiteRtOpCode kOpCode = OpCode::value;
  static_assert(kOpCode == kLiteRtOpCodeTflFloorDiv ||
                kOpCode == kLiteRtOpCodeTflFloorMod);
  static_assert(std::is_same_v<T, int32_t>);
  static constexpr size_t kMaxTensorSize = MaxTensorSize::value;
  static constexpr ElementType kElementType = GetElementType<T>();

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> dims(params.shape.begin(), params.shape.end());
    TensorTf lhs =
        litert::tensor::Create("lhs", litert::tensor::ApiType<T>::value, dims);
    TensorTf rhs(
        {.type = litert::tensor::Type::kI32,
         .shape = {1},
         .buffer =
             litert::tensor::OwningCpuBuffer::Copy<litert::tensor::Type::kI32>(
                 {params.divisor})});
    rhs.SetName("rhs");
    TensorTf output = (kOpCode == kLiteRtOpCodeTflFloorDiv)
                          ? litert::tensor::FloorDiv(lhs, rhs)
                          : litert::tensor::FloorMod(lhs, rhs);
    output.SetName("output");
    return SaveTensorGraph({lhs}, {output});
  }

  Params params_;
};

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_ARITHMETIC_OPS_H_
