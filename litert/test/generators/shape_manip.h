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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_SHAPE_MANIP_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_SHAPE_MANIP_H_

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

#include "SafeInt.hpp"  // from @SafeInt
#include "absl/strings/string_view.h"  // from @com_google_absl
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
#include "litert/core/model/ops/broadcast_to.h"
#include "litert/core/model/ops/expand_dims.h"
#include "litert/core/model/ops/simple_unary.h"
#include "litert/core/model/ops/squeeze.h"
#include "litert/core/model/ops/tile.h"
#include "litert/core/util/tensor_layout_util.h"
#include "litert/test/generators/common.h"
#include "litert/test/generators/graph_helpers.h"
#include "tensor/arithmetic.h"
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace litert::testing {

// Generates single-op `TFL_EXPAND_DIMS` test graphs of rank `Rank` and element
// type `T` with an inline reference implementation.
template <typename Rank, typename T, typename MaxTensorSize = SizeC<1024>>
class ExpandDims : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> input_shape;
    int32_t axis;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<ExpandDims>;

  static constexpr absl::string_view Name() { return "ExpandDims"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    RandomTensorType<kRank, kMaxTensorSize, LiteRtElementType(kElementType)>
        type;
    LITERT_ASSIGN_OR_RETURN(const auto tensor_type, type(rng));
    Params p;
    std::copy_n(std::cbegin(tensor_type.layout.dimensions), kRank,
                p.input_shape.begin());
    std::uniform_int_distribution<int32_t> axis_dist(
        0, static_cast<int32_t>(kRank));
    p.axis = axis_dist(rng);
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input_shape));
    if (params.axis < -static_cast<int32_t>(kRank) - 1 ||
        params.axis > static_cast<int32_t>(kRank)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "ExpandDims axis out of bounds.");
    }
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<ExpandDims>(std::move(params), std::move(model));
  }

  ExpandDims(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<T>(params_.input_shape, device, data_builder);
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
                   "ExpandDims input/output buffer size mismatch.");
    }
    litert::internal::ReferenceExpandDims(input.data.data(), input.data.size(),
                                          output.data.data());
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static constexpr size_t kRank = Rank::value;
  static constexpr size_t kMaxTensorSize = MaxTensorSize::value;
  static constexpr ElementType kElementType = GetElementType<T>();

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> dims(params.input_shape.begin(),
                              params.input_shape.end());
    TensorTf input = litert::tensor::Create(
        "input", litert::tensor::ApiType<T>::value, dims);
    MaybeSetQuant<T>(input);
    TensorTf output = litert::tensor::ExpandDims(input, params.axis);
    MaybeSetQuant<T>(output);
    output.SetName("output");
    return SaveTensorGraph({input}, {output});
  }

  Params params_;
};

// Generates single-op `TFL_SQUEEZE` test graphs of rank `Rank` (>= 2) and
// element type `T` removing a single size-1 axis.
template <typename Rank, typename T>
class Squeeze : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> input_shape;
    int32_t axis;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<Squeeze>;

  static constexpr absl::string_view Name() { return "Squeeze"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    Params p;
    std::uniform_int_distribution<int> dim_dist(2, 5);
    for (size_t i = 0; i < kRank; ++i) {
      p.input_shape[i] = dim_dist(rng);
    }
    std::uniform_int_distribution<int32_t> axis_dist(
        0, static_cast<int32_t>(kRank) - 1);
    p.axis = axis_dist(rng);
    p.input_shape[p.axis] = 1;
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input_shape));
    int32_t norm_axis = params.axis;
    if (norm_axis < 0) {
      norm_axis += static_cast<int32_t>(kRank);
    }
    if (norm_axis < 0 || norm_axis >= static_cast<int32_t>(kRank) ||
        params.input_shape[norm_axis] != 1) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Squeeze axis must refer to a size-1 dimension.");
    }
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<Squeeze>(std::move(params), std::move(model));
  }

  Squeeze(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<T>(params_.input_shape, device, data_builder);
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
                   "Squeeze input/output buffer size mismatch.");
    }
    litert::internal::ReferenceSqueeze(input.data.data(), input.data.size(),
                                       output.data.data());
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static constexpr size_t kRank = Rank::value;
  static_assert(kRank >= 2);

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> dims(params.input_shape.begin(),
                              params.input_shape.end());
    TensorTf input = litert::tensor::Create(
        "input", litert::tensor::ApiType<T>::value, dims);
    MaybeSetQuant<T>(input);
    TensorTf output = litert::tensor::Squeeze(input, {params.axis});
    MaybeSetQuant<T>(output);
    output.SetName("output");
    return SaveTensorGraph({input}, {output});
  }

  Params params_;
};

// Generates single-op `TFL_TILE` test graphs of rank `Rank` (`1 <= Rank <= 8`)
// and element type `T`.
template <typename Rank, typename T>
class Tile : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> input_shape;
    std::array<int32_t, Rank::value> multiples;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<Tile>;

  static constexpr absl::string_view Name() { return "Tile"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    Params p;
    std::uniform_int_distribution<int> dim_dist(1, 3);
    std::uniform_int_distribution<int> mult_dist(1, 3);
    for (size_t i = 0; i < kRank; ++i) {
      p.input_shape[i] = dim_dist(rng);
      p.multiples[i] = mult_dist(rng);
    }
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input_shape));
    std::array<Layout::Dim, kRank> out_shape;
    for (size_t i = 0; i < kRank; ++i) {
      int32_t out_dim = 0;
      if (params.multiples[i] <= 0 ||
          !SafeMultiply(static_cast<int32_t>(params.input_shape[i]),
                        params.multiples[i], out_dim)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Tile multiples must be positive without overflow.");
      }
      out_shape[i] = out_dim;
    }
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(out_shape));
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<Tile>(std::move(params), std::move(model));
  }

  Tile(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<T>(params_.input_shape, device, data_builder);
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [input] = ref_in;
    auto [output] = ref_out;
    LITERT_ASSIGN_OR_RETURN(const size_t expected_in_elems,
                            ValidatePositiveShape(params_.input_shape));
    std::array<Layout::Dim, kRank> out_shape;
    std::array<int32_t, kRank> in_dims;
    for (size_t i = 0; i < kRank; ++i) {
      in_dims[i] = static_cast<int32_t>(params_.input_shape[i]);
      out_shape[i] = params_.input_shape[i] * params_.multiples[i];
    }
    LITERT_ASSIGN_OR_RETURN(const size_t expected_out_elems,
                            ValidatePositiveShape(out_shape));
    if (input.data.size() != expected_in_elems ||
        output.data.size() != expected_out_elems) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Tile input/output buffer size mismatch.");
    }
    litert::internal::ReferenceTile(
        input.data.data(), in_dims.data(), params_.multiples.data(),
        static_cast<int>(kRank), output.data.data());
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static constexpr size_t kRank = Rank::value;
  static_assert(kRank >= 1 && kRank <= 8);

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> dims(params.input_shape.begin(),
                              params.input_shape.end());
    std::vector<int> multiples(params.multiples.begin(),
                               params.multiples.end());
    TensorTf input = litert::tensor::Create(
        "input", litert::tensor::ApiType<T>::value, dims);
    MaybeSetQuant<T>(input);
    TensorTf output = litert::tensor::Tile(input, multiples);
    MaybeSetQuant<T>(output);
    output.SetName("output");
    return SaveTensorGraph({input}, {output});
  }

  Params params_;
};

// Generates single-op `TFL_REVERSE_V2` test graphs of rank `Rank` (>= 1) and
// element type `T` reversing along a single axis.
template <typename Rank, typename T, typename MaxTensorSize = SizeC<1024>>
class ReverseV2 : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> input_shape;
    int32_t axis;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<ReverseV2>;

  static constexpr absl::string_view Name() { return "ReverseV2"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    RandomTensorType<kRank, kMaxTensorSize, LiteRtElementType(kElementType)>
        type;
    LITERT_ASSIGN_OR_RETURN(const auto tensor_type, type(rng));
    Params p;
    std::copy_n(std::cbegin(tensor_type.layout.dimensions), kRank,
                p.input_shape.begin());
    std::uniform_int_distribution<int32_t> axis_dist(
        0, static_cast<int32_t>(kRank) - 1);
    p.axis = axis_dist(rng);
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input_shape));
    int32_t norm_axis = params.axis;
    if (norm_axis < 0) {
      norm_axis += static_cast<int32_t>(kRank);
    }
    if (norm_axis < 0 || norm_axis >= static_cast<int32_t>(kRank)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "ReverseV2 axis out of bounds.");
    }
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<ReverseV2>(std::move(params), std::move(model));
  }

  ReverseV2(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<T>(params_.input_shape, device, data_builder);
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [input] = ref_in;
    auto [output] = ref_out;
    const std::array<int32_t, 1> axes = {params_.axis};
    LITERT_RETURN_IF_ERROR(litert::internal::ReferenceReverseV2<T>(
        ToConstTensorView(input), axes, ToTensorView(output)));
    return {};
  }

 private:
  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static constexpr size_t kRank = Rank::value;
  static_assert(kRank >= 1);
  static constexpr size_t kMaxTensorSize = MaxTensorSize::value;
  static constexpr ElementType kElementType = GetElementType<T>();

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> dims(params.input_shape.begin(),
                              params.input_shape.end());
    TensorTf input = litert::tensor::Create(
        "input", litert::tensor::ApiType<T>::value, dims);
    MaybeSetQuant<T>(input);
    TensorTf axes(
        {.type = litert::tensor::Type::kI32,
         .shape = {1},
         .buffer =
             litert::tensor::OwningCpuBuffer::Copy<litert::tensor::Type::kI32>(
                 {params.axis})});
    TensorTf output = litert::tensor::Reverse(input, axes);
    MaybeSetQuant<T>(output);
    output.SetName("output");
    return SaveTensorGraph({input}, {output});
  }

  Params params_;
};

// Generates single-op `TFL_BROADCAST_TO` test graphs broadcasting an input of
// rank `InputRank` to rank `OutputRank` (`OutputRank >= InputRank`) with
// element type `T`.
template <typename InputRank, typename OutputRank, typename T>
class BroadcastTo : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, InputRank::value> input_shape;
    std::array<Layout::Dim, OutputRank::value> output_shape;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<BroadcastTo>;

  static constexpr absl::string_view Name() { return "BroadcastTo"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    BroadcastShapeOptions options;
    options.min_dim = 2;
    options.max_dim = 4;
    options.broadcast_prob = 0.5;
    options.force_broadcast = false;
    options.direction = BroadcastDirection::kRhsToLhs;
    BroadcastShapes<kOutputRank, kInputRank> shapes =
        SampleBroadcastShapes<kOutputRank, kInputRank>(rng, options);
    Params p{shapes.rhs, shapes.output};
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input_shape));
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.output_shape));
    LITERT_RETURN_IF_ERROR(litert::internal::PrepareBroadcastLayout(
        params.input_shape, params.output_shape, sizeof(T)));
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<BroadcastTo>(std::move(params), std::move(model));
  }

  BroadcastTo(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<T>(params_.input_shape, device, data_builder);
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [input] = ref_in;
    auto [output] = ref_out;
    LITERT_RETURN_IF_ERROR(litert::internal::ReferenceBroadcastTo<T>(
        ToConstTensorView(input), ToTensorView(output)));
    return {};
  }

 private:
  static_assert(std::is_same_v<typename InputRank::value_type, size_t>);
  static_assert(std::is_same_v<typename OutputRank::value_type, size_t>);
  static constexpr size_t kInputRank = InputRank::value;
  static constexpr size_t kOutputRank = OutputRank::value;
  static_assert(kOutputRank >= kInputRank);
  static constexpr ElementType kElementType = GetElementType<T>();

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    std::vector<int32_t> in_dims(params.input_shape.begin(),
                                 params.input_shape.end());
    std::vector<int32_t> out_dims(params.output_shape.begin(),
                                  params.output_shape.end());
    std::vector<TensorDetails> op_inputs(2);
    op_inputs[0] =
        TensorDetails{in_dims, LiteRtElementType(kElementType), "input"};
    op_inputs[1] = TensorDetails{{static_cast<int32_t>(kOutputRank)},
                                 kLiteRtElementTypeInt32,
                                 "shape",
                                 MakeOwningBufferRef(out_dims)};
    std::vector<TensorDetails> op_outputs(1);
    op_outputs[0] =
        TensorDetails{out_dims, LiteRtElementType(kElementType), "output"};
    MaybeSetTensorDetailsQuant<T>(op_inputs[0]);
    MaybeSetTensorDetailsQuant<T>(op_outputs[0]);
    // Matches
    // third_party/tensorflow/compiler/mlir/lite/tools/versioning/op_version.cc:
    // INT8/INT16 -> v3; float/INT32 -> v2.
    constexpr int32_t kOpVersion =
        std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> ? 3 : 2;
    return SingleOpModel<kLiteRtOpCodeTflBroadcastTo>(op_inputs, op_outputs,
                                                      OpVersion{kOpVersion});
  }

  Params params_;
};

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_SHAPE_MANIP_H_
