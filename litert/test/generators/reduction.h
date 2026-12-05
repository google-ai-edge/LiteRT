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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_REDUCTION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_REDUCTION_H_

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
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
#include "litert/core/model/ops/reductions.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/test/generators/common.h"
#include "litert/test/generators/graph_helpers.h"
#include "litert/test/simple_buffer.h"
#include "tflite/converter/schema/schema_generated.h"

namespace litert::testing {

// Specialize OpDetails for Reduction to handle options.
template <LiteRtOpCode OpCode>
struct ReductionOpDetails {
  using FbTypes = FbOpTypes<OpCode>;
  using OptionsT = typename FbTypes::OptionsT;

  explicit ReductionOpDetails(bool keep_dims) { options.keep_dims = keep_dims; }

  TflOptions MakeTflOptions() const {
    TflOptions res;
    res.type = FbTypes::kBuiltinOptions;
    res.Set(tflite::ReducerOptionsT(options));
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

template <>
struct OpDetails<kLiteRtOpCodeTflReduceMax>
    : public ReductionOpDetails<kLiteRtOpCodeTflReduceMax> {
  using ReductionOpDetails::ReductionOpDetails;
};
template <>
struct OpDetails<kLiteRtOpCodeTflReduceMin>
    : public ReductionOpDetails<kLiteRtOpCodeTflReduceMin> {
  using ReductionOpDetails::ReductionOpDetails;
};
template <>
struct OpDetails<kLiteRtOpCodeTflReduceProd>
    : public ReductionOpDetails<kLiteRtOpCodeTflReduceProd> {
  using ReductionOpDetails::ReductionOpDetails;
};
template <>
struct OpDetails<kLiteRtOpCodeTflReduceAny>
    : public ReductionOpDetails<kLiteRtOpCodeTflReduceAny> {
  using ReductionOpDetails::ReductionOpDetails;
};
template <>
struct OpDetails<kLiteRtOpCodeTflReduceAll>
    : public ReductionOpDetails<kLiteRtOpCodeTflReduceAll> {
  using ReductionOpDetails::ReductionOpDetails;
};
template <>
struct OpDetails<kLiteRtOpCodeTflSum>
    : public ReductionOpDetails<kLiteRtOpCodeTflSum> {
  using ReductionOpDetails::ReductionOpDetails;
};

template <typename Rank, typename T, typename OpCode,
          typename KeepDims = std::false_type,
          typename AllowScalarOutput = std::true_type>
class Reduction : public TestGraph {
 private:
  static_assert(std::is_same_v<typename OpCode::value_type, LiteRtOpCode>);
  static constexpr LiteRtOpCode kOpCode = OpCode::value;

  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static constexpr size_t kRank = Rank::value;

  static constexpr bool kKeepDims = KeepDims::value;
  static constexpr bool kAllowScalarOutput = AllowScalarOutput::value;
  static_assert(kAllowScalarOutput || kKeepDims || kRank >= 2,
                "Disallowing scalar reduction output with KeepDims=false "
                "requires Rank >= 2.");

  static constexpr TensorNames<1> kInputNames = {"input"};
  static constexpr TensorNames<1> kOutputNames = {"output"};

  static constexpr ElementType kElementType = GetElementType<T>();

 public:
  struct Params {
    std::array<Layout::Dim, kRank> input_shape;
    std::vector<int32_t> axes;
    std::vector<Layout::Dim> output_shape;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<Reduction>;

  static constexpr absl::string_view Name() { return "Reduction"; }

  template <typename Rng>
  static Expected<Reduction::Ptr> Create(Rng& rng) {
    Params params;
    params.input_shape.fill(1);
    std::uniform_int_distribution<int> dim_dist(
        2, std::is_same_v<T, bool> ? 6 : 10);
    for (size_t i = 0; i < kRank; ++i) {
      params.input_shape[i] = dim_dist(rng);
    }

    const size_t max_axes =
        (kAllowScalarOutput || kKeepDims) ? kRank : (kRank - 1);
    std::uniform_int_distribution<size_t> num_axes_dist(1, max_axes);
    size_t num_axes = num_axes_dist(rng);

    // Select random axes to reduce.
    std::vector<int32_t> reduce_axes(kRank);
    std::iota(reduce_axes.begin(), reduce_axes.end(), 0);
    std::shuffle(reduce_axes.begin(), reduce_axes.end(), rng);
    reduce_axes.resize(num_axes);

    // Randomly convert some axes to negative equivalents
    std::uniform_int_distribution<int> coin_flip(0, 1);
    for (auto& axis : reduce_axes) {
      if (coin_flip(rng)) {
        axis -= kRank;
      }
    }
    params.axes = std::move(reduce_axes);
    return Create(std::move(params));
  }

  static Expected<Reduction::Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input_shape));
    // Leverage shape inference to validate axes and compute output shape.
    LiteRtOpT op;
    op.SetOpCode(kOpCode);
    auto options = std::make_unique<tflite::ReducerOptionsT>();
    options->keep_dims = kKeepDims;

    TflOptions tfl_opts;
    tfl_opts.type = tflite::BuiltinOptions_ReducerOptions;
    tfl_opts.value = options.release();
    litert::internal::SetTflOptions(op, std::move(tfl_opts));

    LiteRtTensorT axis_tensor;
    SetWeightsFromOwnedBuffer(axis_tensor.Weights(),
                              MakeOwningBufferRef(params.axes));
    LiteRtTensorT dummy_input;
    op.Inputs().push_back(&dummy_input);
    op.Inputs().push_back(&axis_tensor);

    std::vector<litert::internal::Dims> input_shapes = {
        {params.input_shape.begin(), params.input_shape.begin() + kRank},
        {static_cast<int32_t>(params.axes.size())}};
    std::vector<litert::internal::Dims> output_shapes(1);

    LITERT_RETURN_IF_ERROR(litert::internal::InferReduce(
        op, absl::MakeSpan(input_shapes), output_shapes));

    std::vector<Layout::Dim> inferred_output_shape(output_shapes[0].begin(),
                                                   output_shapes[0].end());
    if (!params.output_shape.empty() &&
        params.output_shape != inferred_output_shape) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Reduction output_shape disagrees with inferred shape.");
    }
    params.output_shape = std::move(inferred_output_shape);
    if (!kAllowScalarOutput && params.output_shape.empty()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Scalar output is disallowed for this Reduction generator.");
    }

    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<Reduction>(std::move(params), std::move(model));
  }

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override {
    if constexpr (std::is_same_v<T, bool>) {
      return ExactSpec();
    }
    return TestGraph::GetConformanceSpec();
  }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    VarBuffers inputs;
    LITERT_ASSIGN_OR_RETURN(auto input,
                            SimpleBuffer::Create<T>(params_.input_shape));
    LITERT_RETURN_IF_ERROR(
        (input.template WriteRandom<T>(data_builder, device)));
    inputs.push_back(std::move(input));
    return inputs;
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_inputs,
                            Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_outputs,
                            Traits::MakeReferenceOutputs(outputs));

    auto [input] = ref_inputs;
    auto [output] = ref_outputs;

    T init_value = 0;

    // Function pointer type for the reducer.
    using ReducerFn = T (*)(const T, const T);
    ReducerFn reducer = nullptr;

    if constexpr (kOpCode == kLiteRtOpCodeTflReduceMax) {
      init_value = std::numeric_limits<T>::lowest();
      reducer = [](const T a, const T b) { return std::max(a, b); };
    } else if constexpr (kOpCode == kLiteRtOpCodeTflReduceMin) {
      init_value = std::numeric_limits<T>::max();
      reducer = [](const T a, const T b) { return std::min(a, b); };
    } else if constexpr (kOpCode == kLiteRtOpCodeTflReduceProd) {
      init_value = 1;
      reducer = [](const T a, const T b) { return a * b; };
    } else if constexpr (kOpCode == kLiteRtOpCodeTflReduceAny) {
      init_value = 0;
      reducer = [](const T a, const T b) { return (a || b) ? T(1) : T(0); };
    } else if constexpr (kOpCode == kLiteRtOpCodeTflReduceAll) {
      init_value = 1;
      reducer = [](const T a, const T b) { return (a && b) ? T(1) : T(0); };
    } else if constexpr (kOpCode == kLiteRtOpCodeTflSum) {
      init_value = 0;
      reducer = [](const T a, const T b) { return a + b; };
    }

    std::vector<int> input_dims_int(params_.input_shape.begin(),
                                    params_.input_shape.end());
    std::vector<int> output_dims_int(params_.output_shape.begin(),
                                     params_.output_shape.end());
    std::vector<int> axes_int;
    for (auto a : params_.axes) {
      axes_int.push_back(a < 0 ? a + kRank : a);
    }

    // Sort axes as ReduceGeneric may assume sorted axes.
    std::sort(axes_int.begin(), axes_int.end());

    if (!litert::internal::ReferenceReduction<T>(
            input.data.data(), input_dims_int.data(), kRank, output.data.data(),
            output_dims_int.data(), output_dims_int.size(), axes_int.data(),
            axes_int.size(), kKeepDims, init_value, reducer)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "ReferenceReduction failed.");
    }

    return {};
  }

  Reduction(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

 private:
  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    std::vector<TensorDetails> op_inputs(2);
    std::vector<TensorDetails> op_outputs(1);

    op_inputs[0] = TensorDetails{
        std::vector<int32_t>(params.input_shape.begin(),
                             params.input_shape.begin() + kRank),
        LiteRtElementType(kElementType), std::string(kInputNames[0])};

    op_inputs[1] = TensorDetails{{static_cast<int32_t>(params.axes.size())},
                                 kLiteRtElementTypeInt32,
                                 "axes",
                                 MakeOwningBufferRef(params.axes)};

    op_outputs[0] = TensorDetails{
        std::vector<int32_t>(params.output_shape.begin(),
                             params.output_shape.end()),
        LiteRtElementType(kElementType), std::string(kOutputNames[0])};

    return SingleOpModel<kOpCode>(op_inputs, op_outputs, kKeepDims);
  }

  Params params_;
};

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_REDUCTION_H_
