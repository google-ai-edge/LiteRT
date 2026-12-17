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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_BUFFER_ALIASING_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_BUFFER_ALIASING_H_

#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/cc/internal/litert_detail.h"
#include "litert/cc/internal/litert_rng.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/core/model/model.h"
#include "litert/test/generators/common.h"
#include "litert/test/generators/graph_helpers.h"
#include "litert/test/generators/reference_evaluator.h"
#include "litert/test/simple_buffer.h"
#include "tensor/arithmetic.h"
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"

namespace litert::testing {

// Subgraph topologies exercising transitive in-place buffer sharing and live
// sibling consumer preservation across zero-copy reshapes and binary ops.
enum class AliasingTopology {
  // Single-consumer root -> multi-consumer in-place op -> Reshape -> mutating
  // op on one branch while a sibling consumer still reads the shared buffer.
  kSingleReshapeFanout,
  // Multi-hop Reshape -> Reshape chain with three single-consumer reshape
  // branches off the shared tensor, testing sequential live-consumer countdown
  // (2 -> 1 -> 0) and final in-place buffer reuse.
  kMultiHopReshapeChain,
  // Commutative mutating op whose input 0 aliases a still-live shared buffer
  // while input 1 is a single-consumer intermediate. Verifies input 0 is not
  // clobbered and guards planners that consider falling back to input 1 for
  // in-place reuse.
  kSecondInputFallback,
};

template <typename TopologyT, typename Rank, typename T>
class BufferAliasing : public TestGraph {
 private:
  static_assert(
      std::is_same_v<typename TopologyT::value_type, AliasingTopology>);
  static constexpr AliasingTopology kTopology = TopologyT::value;

  static_assert(std::is_same_v<typename Rank::value_type, size_t>);
  static constexpr size_t kRank = Rank::value;
  static_assert(kRank >= 2 && kRank <= 4);

  using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;

 public:
  struct Params {
    std::array<Layout::Dim, kRank> shape;
  };

  using Traits = TestLogicTraits<TypeList<T, T, T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<BufferAliasing>;

  static constexpr absl::string_view Name() { return "BufferAliasing"; }

  template <typename Rng>
  static Expected<BufferAliasing::Ptr> Create(Rng& rng) {
    Params params;
    std::uniform_int_distribution<int> dim_dist(2, 6);
    for (size_t i = 0; i < kRank; ++i) {
      params.shape[i] = dim_dist(rng);
    }
    return Create(std::move(params));
  }

  static Expected<BufferAliasing::Ptr> Create(Params params) {
    LITERT_ASSIGN_OR_RETURN(auto model, BuildGraph(params));
    return std::make_unique<BufferAliasing>(std::move(params),
                                            std::move(model));
  }

  bool HasReference() const override { return true; }

  ConformanceSpec GetConformanceSpec() const override {
    ConformanceSpec spec;
    spec.comparator_kind = ConformanceComparatorKind::kFloatAccumulationAware;
    spec.accumulation_depth = 8;
    return spec;
  }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    VarBuffers inputs;
    inputs.reserve(3);
    RandomTensorDataBuilder builder = data_builder;
    if (!builder.IsFloatDummy()) {
      builder.SetFloatRange(-0.5f, 0.5f);
    }

    for (size_t i = 0; i < 3; ++i) {
      LITERT_ASSIGN_OR_RETURN(auto input,
                              SimpleBuffer::Create<T>(params_.shape));
      LITERT_RETURN_IF_ERROR((input.template WriteRandom<T>(builder, device)));
      inputs.push_back(std::move(input));
    }
    return inputs;
  }

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    return ReferenceEvaluator::Evaluate(Graph(), inputs, outputs);
  }

  BufferAliasing(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(std::move(params)) {}

 private:
  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    if (params.shape[0] < 2) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "BufferAliasing requires shape[0] >= 2.");
    }
    std::vector<int> dims;
    dims.reserve(kRank);
    int total = 1;
    for (Layout::Dim d : params.shape) {
      if (d <= 0 || d > std::numeric_limits<int>::max() / total) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "BufferAliasing shape dimensions must be positive and "
                     "have an element count within int range.");
      }
      const int dim = static_cast<int>(d);
      dims.push_back(dim);
      total *= dim;
    }
    // Since dims[0] >= 2, {1, total} and {1, dims[0], total / dims[0]} are
    // strictly distinct shapes from `dims` while remaining >= 2D for backends
    // that require multidimensional layouts.
    const std::vector<int> flat_2d = {1, total};
    const std::vector<int> mid_3d = {1, dims[0], total / dims[0]};

    TensorTf x =
        litert::tensor::Create("x", litert::tensor::ApiType<T>::value, dims);
    TensorTf y =
        litert::tensor::Create("y", litert::tensor::ApiType<T>::value, dims);
    TensorTf z =
        litert::tensor::Create("z", litert::tensor::ApiType<T>::value, dims);

    TensorTf output;
    if constexpr (kTopology == AliasingTopology::kSingleReshapeFanout) {
      TensorTf t0 = litert::tensor::Add(x, y);
      TensorTf t1 = litert::tensor::Mul(t0, y);
      TensorTf r1 = litert::tensor::Reshape(t1, flat_2d);
      TensorTf z_flat = litert::tensor::Reshape(z, flat_2d);
      TensorTf m1 = litert::tensor::Add(r1, z_flat);
      TensorTf m1_back = litert::tensor::Reshape(m1, dims);
      TensorTf m2 = litert::tensor::Mul(t1, z);
      output = litert::tensor::Add(m1_back, m2);
    } else if constexpr (kTopology == AliasingTopology::kMultiHopReshapeChain) {
      TensorTf t0 = litert::tensor::Sub(x, y);
      TensorTf t1 = litert::tensor::Add(t0, z);
      TensorTf r1 = litert::tensor::Reshape(t1, mid_3d);
      TensorTf r2 = litert::tensor::Reshape(r1, flat_2d);
      TensorTf y_flat = litert::tensor::Reshape(y, flat_2d);
      TensorTf m1 = litert::tensor::Mul(r2, y_flat);
      TensorTf m1_back = litert::tensor::Reshape(m1, dims);
      TensorTf r3 = litert::tensor::Reshape(t1, mid_3d);
      TensorTf x_mid = litert::tensor::Reshape(x, mid_3d);
      TensorTf m2 = litert::tensor::Sub(r3, x_mid);
      TensorTf m2_back = litert::tensor::Reshape(m2, dims);
      TensorTf sum12 = litert::tensor::Add(m1_back, m2_back);
      TensorTf r4 = litert::tensor::Reshape(t1, flat_2d);
      TensorTf z_flat = litert::tensor::Reshape(z, flat_2d);
      TensorTf m3 = litert::tensor::Mul(r4, z_flat);
      TensorTf m3_back = litert::tensor::Reshape(m3, dims);
      output = litert::tensor::Add(sum12, m3_back);
    } else {
      static_assert(kTopology == AliasingTopology::kSecondInputFallback);
      TensorTf t0 = litert::tensor::Add(x, y);
      TensorTf t1 = litert::tensor::Mul(t0, z);
      TensorTf r1 = litert::tensor::Reshape(t1, flat_2d);
      TensorTf x_flat = litert::tensor::Reshape(x, flat_2d);
      TensorTf z_flat = litert::tensor::Reshape(z, flat_2d);
      TensorTf rhs_dead = litert::tensor::Add(x_flat, z_flat);
      TensorTf m1 = litert::tensor::Mul(r1, rhs_dead);
      TensorTf m1_back = litert::tensor::Reshape(m1, dims);
      TensorTf m2 = litert::tensor::Sub(t1, y);
      output = litert::tensor::Add(m1_back, m2);
    }

    output.SetName("output");
    return SaveTensorGraph({x, y, z}, {output});
  }

  Params params_;
};

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_BUFFER_ALIASING_H_
