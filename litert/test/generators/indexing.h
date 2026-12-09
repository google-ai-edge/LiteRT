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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_INDEXING_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_INDEXING_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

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
#include "litert/core/model/ops/gather.h"
#include "litert/core/model/ops/slice.h"
#include "litert/test/generators/common.h"
#include "litert/test/generators/graph_helpers.h"
#include "tensor/arithmetic.h"
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"
#include "tflite/converter/schema/schema_generated.h"

namespace litert::testing {

// Generator for GATHER along a runtime-sampled axis with constant `int32_t`
// indices.
template <typename ParamsRank, typename IndicesRank, typename T>
class Gather : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, ParamsRank::value> params_shape;
    std::array<Layout::Dim, IndicesRank::value> indices_shape;
    std::vector<int32_t> indices_data;
    int32_t axis;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<Gather>;

  static constexpr absl::string_view Name() { return "Gather"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    Params p;
    std::uniform_int_distribution<int> dim_dist(2, 5);
    for (size_t i = 0; i < kParamsRank; ++i) {
      p.params_shape[i] = dim_dist(rng);
    }
    size_t num_indices = 1;
    std::uniform_int_distribution<int> idx_dim_dist(1, 3);
    for (size_t i = 0; i < kIndicesRank; ++i) {
      p.indices_shape[i] = idx_dim_dist(rng);
      num_indices *= static_cast<size_t>(p.indices_shape[i]);
    }
    std::uniform_int_distribution<int32_t> axis_dist(
        0, static_cast<int32_t>(kParamsRank) - 1);
    p.axis = axis_dist(rng);
    std::uniform_int_distribution<int32_t> val_dist(
        0, static_cast<int32_t>(p.params_shape[p.axis]) - 1);
    p.indices_data.resize(num_indices);
    for (size_t i = 0; i < num_indices; ++i) {
      p.indices_data[i] = val_dist(rng);
    }
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidateParams(params));
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<Gather>(std::move(params), std::move(model));
  }

  Gather(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<T>(params_.params_shape, device, data_builder);
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [params_buf] = ref_in;
    auto [output] = ref_out;
    LITERT_ASSIGN_OR_RETURN(const size_t expected_in_elems,
                            ValidatePositiveShape(params_.params_shape));
    const int32_t norm_axis =
        params_.axis < 0 ? params_.axis + static_cast<int32_t>(kParamsRank)
                         : params_.axis;
    const size_t expected_out_elems =
        (expected_in_elems /
         static_cast<size_t>(params_.params_shape[norm_axis])) *
        params_.indices_data.size();
    if (params_buf.data.size() != expected_in_elems ||
        output.data.size() != expected_out_elems) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Gather buffer sizes do not match shapes.");
    }
    litert::internal::ReferenceGather(
        params_buf.data.data(), params_.params_shape.data(),
        static_cast<int>(kParamsRank), params_.indices_data.data(),
        params_.indices_shape.data(), static_cast<int>(kIndicesRank),
        params_.axis, /*batch_dims=*/0, output.data.data());
    return {};
  }

 private:
  static constexpr size_t kParamsRank = ParamsRank::value;
  static constexpr size_t kIndicesRank = IndicesRank::value;
  static_assert(kParamsRank >= 1 && kIndicesRank >= 1);

  static Expected<void> ValidateParams(const Params& params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.params_shape));
    LITERT_ASSIGN_OR_RETURN(const size_t num_indices,
                            ValidatePositiveShape(params.indices_shape));
    int32_t norm_axis = params.axis;
    if (norm_axis < 0) {
      norm_axis += static_cast<int32_t>(kParamsRank);
    }
    if (norm_axis < 0 || norm_axis >= static_cast<int32_t>(kParamsRank)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Gather axis out of bounds.");
    }
    if (params.indices_data.size() != num_indices) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Gather indices_data size does not match indices_shape.");
    }
    const int32_t axis_dim =
        static_cast<int32_t>(params.params_shape[norm_axis]);
    for (int32_t idx : params.indices_data) {
      if (idx < 0 || idx >= axis_dim) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "Gather index out of bounds.");
      }
    }
    std::vector<Layout::Dim> out_shape;
    out_shape.reserve(kParamsRank + kIndicesRank - 1);
    for (size_t i = 0; i < static_cast<size_t>(norm_axis); ++i) {
      out_shape.push_back(params.params_shape[i]);
    }
    for (size_t i = 0; i < kIndicesRank; ++i) {
      out_shape.push_back(params.indices_shape[i]);
    }
    for (size_t i = static_cast<size_t>(norm_axis) + 1; i < kParamsRank; ++i) {
      out_shape.push_back(params.params_shape[i]);
    }
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(out_shape));
    return {};
  }

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> p_dims(params.params_shape.begin(),
                                params.params_shape.end());
    std::vector<int> i_dims(params.indices_shape.begin(),
                            params.indices_shape.end());
    TensorTf input = litert::tensor::Create(
        "params", litert::tensor::ApiType<T>::value, p_dims);
    MaybeSetQuant<T>(input);
    TensorTf indices(
        {.type = litert::tensor::Type::kI32,
         .shape = i_dims,
         .buffer =
             litert::tensor::OwningCpuBuffer::Copy<litert::tensor::Type::kI32>(
                 params.indices_data)});
    TensorTf output =
        litert::tensor::Gather(input, indices, params.axis, /*batch_dims=*/0);
    MaybeSetQuant<T>(output);
    output.SetName("output");
    return SaveTensorGraph({input}, {output});
  }

  Params params_;
};

// Generator for GATHER_ND with constant `int32_t` index tuples of length
// `Depth`.
template <typename ParamsRank, typename IndicesRank, typename Depth, typename T>
class GatherNd : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, ParamsRank::value> params_shape;
    std::array<Layout::Dim, IndicesRank::value> indices_shape;
    std::vector<int32_t> indices_data;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<GatherNd>;

  static constexpr absl::string_view Name() { return "GatherNd"; }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    Params p;
    std::uniform_int_distribution<int> dim_dist(2, 5);
    for (size_t i = 0; i < kParamsRank; ++i) {
      p.params_shape[i] = dim_dist(rng);
    }
    size_t num_rows = 1;
    std::uniform_int_distribution<int> row_dist(1, 3);
    for (size_t i = 0; i + 1 < kIndicesRank; ++i) {
      p.indices_shape[i] = row_dist(rng);
      num_rows *= static_cast<size_t>(p.indices_shape[i]);
    }
    p.indices_shape[kIndicesRank - 1] = kDepth;
    p.indices_data.resize(num_rows * kDepth);
    for (size_t r = 0; r < num_rows; ++r) {
      for (size_t d = 0; d < kDepth; ++d) {
        std::uniform_int_distribution<int32_t> coord_dist(
            0, static_cast<int32_t>(p.params_shape[d]) - 1);
        p.indices_data[r * kDepth + d] = coord_dist(rng);
      }
    }
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_RETURN_IF_ERROR(ValidateParams(params));
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params));
    return std::make_unique<GatherNd>(std::move(params), std::move(model));
  }

  GatherNd(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override { return ExactSpec(); }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    return MakeSingleRandomInput<T>(params_.params_shape, device, data_builder);
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    LITERT_ASSIGN_OR_RETURN(auto ref_in, Traits::MakeReferenceInputs(inputs));
    LITERT_ASSIGN_OR_RETURN(auto ref_out,
                            Traits::MakeReferenceOutputs(outputs));
    auto [params_buf] = ref_in;
    auto [output] = ref_out;
    LITERT_ASSIGN_OR_RETURN(const size_t expected_in_elems,
                            ValidatePositiveShape(params_.params_shape));
    size_t expected_out_elems = 1;
    for (size_t i = 0; i + 1 < kIndicesRank; ++i) {
      expected_out_elems *= static_cast<size_t>(params_.indices_shape[i]);
    }
    for (size_t i = kDepth; i < kParamsRank; ++i) {
      expected_out_elems *= static_cast<size_t>(params_.params_shape[i]);
    }
    if (params_buf.data.size() != expected_in_elems ||
        output.data.size() != expected_out_elems) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "GatherNd buffer sizes do not match shapes.");
    }
    LITERT_RETURN_IF_ERROR(litert::internal::ReferenceGatherNd(
        params_buf.data.data(), params_.params_shape.data(),
        static_cast<int>(kParamsRank), params_.indices_data.data(),
        params_.indices_shape.data(), static_cast<int>(kIndicesRank),
        output.data.data()));
    return {};
  }

 private:
  static constexpr size_t kParamsRank = ParamsRank::value;
  static constexpr size_t kIndicesRank = IndicesRank::value;
  static constexpr size_t kDepth = Depth::value;
  static_assert(kIndicesRank >= 1 && kDepth >= 1 && kDepth <= kParamsRank);

  static Expected<void> ValidateParams(const Params& params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.params_shape));
    LITERT_ASSIGN_OR_RETURN(const size_t num_indices,
                            ValidatePositiveShape(params.indices_shape));
    if (params.indices_shape[kIndicesRank - 1] !=
        static_cast<Layout::Dim>(kDepth)) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "GatherNd indices trailing dim must match Depth.");
    }
    if (params.indices_data.size() != num_indices) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "GatherNd indices_data size does not match indices_shape.");
    }
    const size_t num_rows = num_indices / kDepth;
    for (size_t r = 0; r < num_rows; ++r) {
      for (size_t d = 0; d < kDepth; ++d) {
        const int32_t coord = params.indices_data[r * kDepth + d];
        if (coord < 0 ||
            coord >= static_cast<int32_t>(params.params_shape[d])) {
          return Error(kLiteRtStatusErrorInvalidArgument,
                       "GatherNd index coordinate out of bounds.");
        }
      }
    }
    std::vector<Layout::Dim> out_shape;
    out_shape.reserve((kIndicesRank - 1) + (kParamsRank - kDepth));
    for (size_t i = 0; i + 1 < kIndicesRank; ++i) {
      out_shape.push_back(params.indices_shape[i]);
    }
    for (size_t i = kDepth; i < kParamsRank; ++i) {
      out_shape.push_back(params.params_shape[i]);
    }
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(out_shape));
    return {};
  }

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
    std::vector<int32_t> p_dims(params.params_shape.begin(),
                                params.params_shape.end());
    std::vector<int> i_dims(params.indices_shape.begin(),
                            params.indices_shape.end());
    TensorTf input = litert::tensor::Create(
        "params", litert::tensor::ApiType<T>::value, p_dims);
    MaybeSetQuant<T>(input);
    TensorTf indices(
        {.type = litert::tensor::Type::kI32,
         .shape = i_dims,
         .buffer =
             litert::tensor::OwningCpuBuffer::Copy<litert::tensor::Type::kI32>(
                 params.indices_data)});
    TensorTf output = litert::tensor::GatherNd(input, indices);
    MaybeSetQuant<T>(output);
    output.SetName("output");
    return SaveTensorGraph({input}, {output});
  }

  Params params_;
};

// Generator for STRIDED_SLICE with optional `ShrinkMask` and unit-stride
// constraint.
template <typename Rank, typename T, typename ShrinkMask = SizeC<0>,
          typename UnitStrideOnly = std::false_type>
class StridedSlice : public TestGraph {
 public:
  struct Params {
    std::array<Layout::Dim, Rank::value> input_shape;
    std::array<int32_t, Rank::value> begin;
    std::array<int32_t, Rank::value> end;
    std::array<int32_t, Rank::value> strides;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<StridedSlice>;

  static constexpr absl::string_view Name() {
    if constexpr (kShrinkMask != 0) {
      return "StridedSliceShrink";
    } else if constexpr (kUnitStrideOnly) {
      return "StridedSliceUnitStride";
    } else {
      return "StridedSliceNonUnit";
    }
  }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    Params p;
    std::uniform_int_distribution<int> dim_dist(3, 6);
    std::uniform_int_distribution<int32_t> stride_dist(1, 2);
    bool has_non_unit_stride = false;
    for (size_t d = 0; d < kRank; ++d) {
      const int n = dim_dist(rng);
      p.input_shape[d] = n;
      if ((kShrinkMask & (int32_t{1} << d)) != 0) {
        std::uniform_int_distribution<int32_t> begin_dist(0, n - 1);
        p.begin[d] = begin_dist(rng);
        p.end[d] = p.begin[d] + 1;
        p.strides[d] = 1;
      } else {
        std::uniform_int_distribution<int32_t> begin_dist(0, n - 2);
        p.begin[d] = begin_dist(rng);
        std::uniform_int_distribution<int32_t> end_dist(p.begin[d] + 1, n);
        p.end[d] = end_dist(rng);
        if constexpr (kUnitStrideOnly) {
          p.strides[d] = 1;
        } else {
          p.strides[d] = stride_dist(rng);
          if (p.strides[d] > 1) {
            has_non_unit_stride = true;
          }
        }
      }
    }
    if constexpr (!kUnitStrideOnly && kShrinkMask == 0) {
      if (!has_non_unit_stride) {
        p.strides[kRank - 1] = 2;
      }
    }
    return Create(std::move(p));
  }

  static Expected<Ptr> Create(Params params) {
    LITERT_ASSIGN_OR_RETURN(litert::internal::StridedSlicePlan plan,
                            PlanParams(params));
    LITERT_ASSIGN_OR_RETURN(LiteRtModelT::Ptr model, BuildGraph(params, plan));
    return std::make_unique<StridedSlice>(std::move(params), std::move(model));
  }

  StridedSlice(Params params, LiteRtModelT::Ptr model)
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
    LITERT_ASSIGN_OR_RETURN(litert::internal::StridedSlicePlan plan,
                            PlanParams(params_));
    if (input.data.size() != plan.input_layout.num_elements ||
        output.data.size() != plan.output_layout.num_elements) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "StridedSlice input/output buffer size mismatch.");
    }
    std::array<int32_t, kRank> dims;
    for (size_t i = 0; i < kRank; ++i) {
      dims[i] = static_cast<int32_t>(params_.input_shape[i]);
    }
    LITERT_RETURN_IF_ERROR(litert::internal::ReferenceStridedSlice(
        input.data.data(), dims.data(), static_cast<int>(kRank),
        params_.begin.data(), params_.end.data(), params_.strides.data(),
        /*begin_mask=*/0, /*end_mask=*/0, /*ellipsis_mask=*/0,
        /*new_axis_mask=*/0, kShrinkMask, output.data.data()));
    return {};
  }

 private:
  static constexpr size_t kRank = Rank::value;
  static constexpr int32_t kShrinkMask = ShrinkMask::value;
  static constexpr bool kUnitStrideOnly = UnitStrideOnly::value;
  static_assert(kRank >= 1 && kRank < 31);
  static_assert(kShrinkMask == 0 || kRank >= 2);
  static_assert(!kUnitStrideOnly || kShrinkMask == 0);
  static constexpr ElementType kElementType = GetElementType<T>();

  static Expected<litert::internal::StridedSlicePlan> PlanParams(
      const Params& params) {
    LITERT_RETURN_IF_ERROR(ValidatePositiveShape(params.input_shape));
    if constexpr (kUnitStrideOnly) {
      for (size_t d = 0; d < kRank; ++d) {
        if (params.strides[d] != 1) {
          return Error(kLiteRtStatusErrorInvalidArgument,
                       "StridedSliceUnitStride requires unit strides.");
        }
      }
    }
    LITERT_ASSIGN_OR_RETURN(
        litert::internal::StridedSlicePlan plan,
        litert::internal::PrepareStridedSlicePlan(
            params.input_shape, params.begin, params.end, params.strides,
            /*begin_mask=*/0, /*end_mask=*/0, /*ellipsis_mask=*/0,
            /*new_axis_mask=*/0, kShrinkMask, sizeof(T)));
    if (plan.output_layout.IsEmpty()) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "StridedSlice generator requires non-empty output.");
    }
    return plan;
  }

  static Expected<LiteRtModelT::Ptr> BuildGraph(
      const Params& params, const litert::internal::StridedSlicePlan& plan) {
    std::vector<int32_t> dims(params.input_shape.begin(),
                              params.input_shape.end());
    std::vector<int32_t> begin(params.begin.begin(), params.begin.end());
    std::vector<int32_t> end(params.end.begin(), params.end.end());
    std::vector<int32_t> strides(params.strides.begin(), params.strides.end());

    std::vector<TensorDetails> op_inputs(4);
    op_inputs[0] =
        TensorDetails{dims, LiteRtElementType(kElementType), "input"};
    op_inputs[1] = TensorDetails{{static_cast<int32_t>(kRank)},
                                 kLiteRtElementTypeInt32,
                                 "begin",
                                 MakeOwningBufferRef(begin)};
    op_inputs[2] = TensorDetails{{static_cast<int32_t>(kRank)},
                                 kLiteRtElementTypeInt32,
                                 "end",
                                 MakeOwningBufferRef(end)};
    op_inputs[3] = TensorDetails{{static_cast<int32_t>(kRank)},
                                 kLiteRtElementTypeInt32,
                                 "strides",
                                 MakeOwningBufferRef(strides)};

    std::vector<TensorDetails> op_outputs(1);
    op_outputs[0] = TensorDetails{plan.output_dims,
                                  LiteRtElementType(kElementType), "output"};
    MaybeSetTensorDetailsQuant<T>(op_inputs[0]);
    MaybeSetTensorDetailsQuant<T>(op_outputs[0]);

    tflite::StridedSliceOptionsT options;
    options.begin_mask = 0;
    options.end_mask = 0;
    options.ellipsis_mask = 0;
    options.new_axis_mask = 0;
    options.shrink_axis_mask = kShrinkMask;
    options.offset = false;
    // TODO(b/595243461): Migrate StridedSlice from SingleOpModelWithOptions to
    // Tensor API once litert::tensor supports StridedSlice.
    // Matches op_version.cc: INT8 -> v2; float/INT16 (rank <= 4) -> v1.
    constexpr int32_t kOpVersion = std::is_same_v<T, int8_t> ? 2 : 1;
    return SingleOpModelWithOptions<kLiteRtOpCodeTflStridedSlice>(
        op_inputs, op_outputs, std::move(options), OpVersion{kOpVersion});
  }

  Params params_;
};

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_INDEXING_H_
