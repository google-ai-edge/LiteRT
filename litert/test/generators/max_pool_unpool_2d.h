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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_MAX_POOL_UNPOOL_2D_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_MAX_POOL_UNPOOL_2D_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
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
#include "litert/test/simple_buffer.h"
#include "tensor/arithmetic.h"
#include "tensor/backends/tflite/arithmetic_tflite.h"
#include "tensor/datatypes.h"
#include "tensor/tensor.h"
#include "tflite/c/builtin_op_data.h"
#include "tflite/types/half.h"

namespace litert::testing {

// Generates a paired MediaPipe UNet custom-op chain:
//   CUSTOM "MaxPoolingWithArgmax2D" -> CUSTOM "MaxUnpooling2D"
// with float/half argmax indices and a standalone C++ Reference().
template <typename T, typename KernelSize = SizeC<2>>
class MaxPoolUnpool2d : public TestGraph {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, tflite::half>,
                "MaxPoolUnpool2d T must be float or tflite::half.");
  static_assert(std::is_same_v<typename KernelSize::value_type, size_t>);
  static_assert(KernelSize::value >= 2 && KernelSize::value <= 4,
                "MaxPoolUnpool2d KernelSize must be in [2, 4].");

  using TensorTf = litert::tensor::Tensor<litert::tensor::TfLiteMixinTag>;
  static constexpr int32_t kKernel = static_cast<int32_t>(KernelSize::value);
  static constexpr litert::tensor::Type kTensorType =
      litert::tensor::ApiType<T>::value;

 public:
  struct Params {
    int32_t batch = 1;
    int32_t pooled_h = 1;
    int32_t pooled_w = 1;
    int32_t channels = 1;
  };

  using Traits = TestLogicTraits<TypeList<T>, TypeList<T>, Params>;
  using Ptr = std::unique_ptr<MaxPoolUnpool2d>;

  static constexpr absl::string_view Name() {
    if constexpr (kKernel == 2) {
      return "MaxPoolUnpool2dK2";
    } else if constexpr (kKernel == 3) {
      return "MaxPoolUnpool2dK3";
    } else {
      return "MaxPoolUnpool2dK4";
    }
  }

  template <typename Rng>
  static Expected<MaxPoolUnpool2d::Ptr> Create(Rng& rng) {
    Params params;
    params.batch = std::uniform_int_distribution<int32_t>(1, 2)(rng);
    params.pooled_h = std::uniform_int_distribution<int32_t>(2, 6)(rng);
    params.pooled_w = std::uniform_int_distribution<int32_t>(2, 6)(rng);
    params.channels = std::uniform_int_distribution<int32_t>(1, 16)(rng);
    return Create(params);
  }

  static Expected<MaxPoolUnpool2d::Ptr> Create(Params params) {
    if (params.batch <= 0 || params.pooled_h <= 0 || params.pooled_w <= 0 ||
        params.channels <= 0 ||
        params.pooled_h > std::numeric_limits<int32_t>::max() / kKernel ||
        params.pooled_w > std::numeric_limits<int32_t>::max() / kKernel) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "Invalid MaxPoolUnpool2d dimensions");
    }
    const size_t max_elems = std::min<size_t>(
        std::numeric_limits<size_t>::max() / sizeof(T),
        static_cast<size_t>(std::numeric_limits<Layout::Dim>::max()));
    size_t elems = 1;
    for (Layout::Dim dim : FullShape(params)) {
      if (elems > max_elems / static_cast<size_t>(dim)) {
        return Error(kLiteRtStatusErrorInvalidArgument,
                     "MaxPoolUnpool2d tensor size overflow");
      }
      elems *= static_cast<size_t>(dim);
    }
    LITERT_ASSIGN_OR_RETURN(auto model, BuildGraph(params));
    return std::make_unique<MaxPoolUnpool2d>(params, std::move(model));
  }

  bool HasReference() const override { return true; }

  Expected<VarBuffers> MakeInputs(
      DefaultDevice& device,
      const RandomTensorDataBuilder& data_builder) const override {
    LITERT_ASSIGN_OR_RETURN(auto input,
                            SimpleBuffer::Create<T>(FullShape(params_)));
    if (data_builder.IsFloatDummy()) {
      LITERT_RETURN_IF_ERROR(
          (input.template WriteRandom<T>(data_builder, device)));
      VarBuffers inputs;
      inputs.push_back(std::move(input));
      return inputs;
    }

    // Populate each KxK window with distinct non-zero FP16-exact values so
    // argmax has no ties and never collides with the 0.0f unpool background.
    auto view = input.template Span<T>();
    std::array<int32_t, static_cast<size_t>(kKernel) * kKernel> perm;
    std::iota(perm.begin(), perm.end(), 0);
    std::uniform_int_distribution<int32_t> base_dist(-4, 2);

    ForEachWindow([&](auto visit_cell) {
      std::shuffle(perm.begin(), perm.end(), device);
      const float base = static_cast<float>(base_dist(device));
      int32_t idx = 0;
      visit_cell([&](size_t offset) {
        view[offset] = static_cast<T>(base + 0.25f +
                                      0.5f * static_cast<float>(perm[idx++]));
      });
    });

    VarBuffers inputs;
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

    const auto shape = FullShape(params_);
    const size_t expected_elems =
        static_cast<size_t>(shape[0]) * shape[1] * shape[2] * shape[3];
    if (!std::equal(input.dimensions.begin(), input.dimensions.end(),
                    shape.begin(), shape.end()) ||
        !std::equal(output.dimensions.begin(), output.dimensions.end(),
                    shape.begin(), shape.end()) ||
        input.data.size() != expected_elems ||
        output.data.size() != expected_elems) {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   "MaxPoolUnpool2d input/output shape or size mismatch");
    }

    const T* src = input.data.data();
    T* dst = output.data.data();
    std::fill(dst, dst + output.data.size(), static_cast<T>(0.0f));

    ForEachWindow([&](auto visit_cell) {
      size_t best_offset = 0;
      float max_val = -std::numeric_limits<float>::infinity();
      bool first = true;
      visit_cell([&](size_t offset) {
        const float v = static_cast<float>(src[offset]);
        if (first || v > max_val) {
          max_val = v;
          best_offset = offset;
          first = false;
        }
      });
      dst[best_offset] = src[best_offset];
    });
    return {};
  }

  MaxPoolUnpool2d(Params params, LiteRtModelT::Ptr model)
      : TestGraph(std::move(model)), params_(params) {}

 private:
  static std::array<Layout::Dim, 4> FullShape(const Params& params) {
    return {params.batch, params.pooled_h * kKernel, params.pooled_w * kKernel,
            params.channels};
  }

  template <typename WindowFn>
  void ForEachWindow(WindowFn&& fn) const {
    const int32_t in_h = params_.pooled_h * kKernel;
    const int32_t in_w = params_.pooled_w * kKernel;
    for (int32_t b = 0; b < params_.batch; ++b) {
      for (int32_t py = 0; py < params_.pooled_h; ++py) {
        for (int32_t px = 0; px < params_.pooled_w; ++px) {
          for (int32_t c = 0; c < params_.channels; ++c) {
            fn([&](auto cell_fn) {
              for (int32_t ky = 0; ky < kKernel; ++ky) {
                for (int32_t kx = 0; kx < kKernel; ++kx) {
                  const size_t offset =
                      ((static_cast<size_t>(b) * in_h + py * kKernel + ky) *
                           in_w +
                       px * kKernel + kx) *
                          params_.channels +
                      c;
                  cell_fn(offset);
                }
              }
            });
          }
        }
      }
    }
  }

  static std::vector<uint8_t> MakePoolOptions(TfLitePadding padding) {
    TfLitePoolParams pool_params = {};
    pool_params.padding = padding;
    pool_params.stride_width = kKernel;
    pool_params.stride_height = kKernel;
    pool_params.filter_width = kKernel;
    pool_params.filter_height = kKernel;
    pool_params.activation = kTfLiteActNone;
    std::vector<uint8_t> bytes(sizeof(pool_params));
    std::memcpy(bytes.data(), &pool_params, sizeof(pool_params));
    return bytes;
  }

  static Expected<LiteRtModelT::Ptr> BuildGraph(const Params& params) {
    const std::vector<int> full_shape = {
        params.batch, params.pooled_h * kKernel, params.pooled_w * kKernel,
        params.channels};
    const std::vector<int> pooled_shape = {params.batch, params.pooled_h,
                                           params.pooled_w, params.channels};

    TensorTf input = litert::tensor::Create("input", kTensorType, full_shape);
    auto pooled = litert::tensor::Custom(
        {input}, "MaxPoolingWithArgmax2D", MakePoolOptions(kTfLitePaddingSame),
        {pooled_shape, pooled_shape}, {kTensorType, kTensorType});
    auto out = litert::tensor::Custom({pooled[0], pooled[1]}, "MaxUnpooling2D",
                                      MakePoolOptions(kTfLitePaddingValid),
                                      {full_shape}, {kTensorType});
    out[0].SetName("output");
    return SaveTensorGraph({input}, {out[0]});
  }

  Params params_;
};

}  // namespace litert::testing

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_TEST_GENERATORS_MAX_POOL_UNPOOL_2D_H_
