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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_OPS_SIMPLE_UNARY_H_
#define ODML_LITERT_LITERT_CORE_MODEL_OPS_SIMPLE_UNARY_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/core/model/model.h"
#include "litert/core/model/ops/reference_numeric_utils.h"
#include "litert/core/model/shape_inference_types.h"
#include "litert/core/util/tensor_layout_util.h"

namespace litert::internal {

// Infers the output shape for an identity op (output shape == input shape).
inline LiteRtStatus InferIdentity(absl::Span<Dims> input_shapes,
                                  std::vector<Dims>& output_shapes) {
  if (input_shapes.empty() || output_shapes.size() != 1) {
    LITERT_LOG(LITERT_ERROR,
               "Invalid number of input/output shapes for unary op.");
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  output_shapes[0] = input_shapes[0];
  return kLiteRtStatusOk;
}

#define DEFINE_SIMPLE_UNARY_INFER(name)                               \
  inline LiteRtStatus Infer##name(const LiteRtOpT& op,                \
                                  absl::Span<Dims> input_shapes,      \
                                  std::vector<Dims>& output_shapes) { \
    return InferIdentity(input_shapes, output_shapes);                \
  }

DEFINE_SIMPLE_UNARY_INFER(Abs)
DEFINE_SIMPLE_UNARY_INFER(Cast)
DEFINE_SIMPLE_UNARY_INFER(Ceil)
DEFINE_SIMPLE_UNARY_INFER(Cos)
DEFINE_SIMPLE_UNARY_INFER(Cumsum)
DEFINE_SIMPLE_UNARY_INFER(Dequantize)
DEFINE_SIMPLE_UNARY_INFER(Elu)
DEFINE_SIMPLE_UNARY_INFER(Exp)
DEFINE_SIMPLE_UNARY_INFER(Floor)
DEFINE_SIMPLE_UNARY_INFER(Gelu)
DEFINE_SIMPLE_UNARY_INFER(HardSwish)
DEFINE_SIMPLE_UNARY_INFER(L2Normalization)
DEFINE_SIMPLE_UNARY_INFER(LeakyRelu)
DEFINE_SIMPLE_UNARY_INFER(Log)
DEFINE_SIMPLE_UNARY_INFER(LogicalNot)
DEFINE_SIMPLE_UNARY_INFER(Logistic)
DEFINE_SIMPLE_UNARY_INFER(LogSoftmax)
DEFINE_SIMPLE_UNARY_INFER(Neg)
DEFINE_SIMPLE_UNARY_INFER(Quantize)
DEFINE_SIMPLE_UNARY_INFER(Relu)
DEFINE_SIMPLE_UNARY_INFER(Relu0To1)
DEFINE_SIMPLE_UNARY_INFER(Relu6)
DEFINE_SIMPLE_UNARY_INFER(ReluN1To1)
DEFINE_SIMPLE_UNARY_INFER(ReverseV2)
DEFINE_SIMPLE_UNARY_INFER(Round)
DEFINE_SIMPLE_UNARY_INFER(Rsqrt)
DEFINE_SIMPLE_UNARY_INFER(Sign)
DEFINE_SIMPLE_UNARY_INFER(Sin)
DEFINE_SIMPLE_UNARY_INFER(Softmax)
DEFINE_SIMPLE_UNARY_INFER(Sqrt)
DEFINE_SIMPLE_UNARY_INFER(Square)
DEFINE_SIMPLE_UNARY_INFER(Tanh)

#undef DEFINE_SIMPLE_UNARY_INFER

inline void ReferenceSoftmax(const float* input_data, float* output_data,
                             int batch, int depth, float beta) {
  for (int b = 0; b < batch; ++b) {
    float max_val = input_data[b * depth];
    for (int d = 1; d < depth; ++d) {
      max_val = std::max(max_val, input_data[b * depth + d]);
    }
    float sum = 0;
    for (int d = 0; d < depth; ++d) {
      sum += std::exp(beta * (input_data[b * depth + d] - max_val));
    }
    for (int d = 0; d < depth; ++d) {
      output_data[b * depth + d] =
          std::exp(beta * (input_data[b * depth + d] - max_val)) / sum;
    }
  }
}

inline void ReferenceLogSoftmax(const float* input_data, float* output_data,
                                int batch, int depth) {
  for (int b = 0; b < batch; ++b) {
    float max_val = input_data[b * depth];
    for (int d = 1; d < depth; ++d) {
      max_val = std::max(max_val, input_data[b * depth + d]);
    }
    float sum = 0;
    for (int d = 0; d < depth; ++d) {
      sum += std::exp(input_data[b * depth + d] - max_val);
    }
    float log_sum = std::log(sum);
    for (int d = 0; d < depth; ++d) {
      output_data[b * depth + d] =
          (input_data[b * depth + d] - max_val) - log_sum;
    }
  }
}

template <typename UnaryOp>
inline void ReferenceUnaryGeneric(const float* input_data, size_t num_elements,
                                  float* output_data, UnaryOp op) {
  for (size_t i = 0; i < num_elements; ++i) {
    output_data[i] = op(input_data[i]);
  }
}

inline void ReferenceTanh(const float* input_data, size_t num_elements,
                          float* output_data) {
  ReferenceUnaryGeneric(input_data, num_elements, output_data,
                        [](float val) { return std::tanh(val); });
}

inline void ReferenceLogistic(const float* input_data, size_t num_elements,
                              float* output_data) {
  ReferenceUnaryGeneric(input_data, num_elements, output_data, [](float val) {
    return 1.0f / (1.0f + std::exp(-val));
  });
}

inline void ReferenceRsqrt(const float* input_data, size_t num_elements,
                           float* output_data) {
  ReferenceUnaryGeneric(input_data, num_elements, output_data,
                        [](float val) { return 1.0f / std::sqrt(val); });
}

inline void ReferenceSin(const float* input_data, size_t num_elements,
                         float* output_data) {
  ReferenceUnaryGeneric(input_data, num_elements, output_data,
                        [](float val) { return std::sin(val); });
}

inline void ReferenceCos(const float* input_data, size_t num_elements,
                         float* output_data) {
  ReferenceUnaryGeneric(input_data, num_elements, output_data,
                        [](float val) { return std::cos(val); });
}

// Elementwise cast from `InT` to `OutT`. Custom floating-point storage types
// (`kIsFloatingPoint<T>`) convert via `float` (with `-0.0 -> false` when
// casting to `bool`).
template <typename OutT, typename InT>
inline void ReferenceCast(const InT* input_data, size_t num_elements,
                          OutT* output_data) {
  constexpr bool kCustomFloat =
      (kIsFloatingPoint<InT> && !std::is_floating_point_v<InT>) ||
      (kIsFloatingPoint<OutT> && !std::is_floating_point_v<OutT>);
  for (size_t i = 0; i < num_elements; ++i) {
    if constexpr (kCustomFloat) {
      if constexpr (std::is_same_v<OutT, bool>) {
        output_data[i] = static_cast<float>(input_data[i]) != 0.0f;
      } else {
        output_data[i] = static_cast<OutT>(static_cast<float>(input_data[i]));
      }
    } else {
      output_data[i] = static_cast<OutT>(input_data[i]);
    }
  }
}

template <typename InT>
inline void ReferenceDequantize(const InT* input_data, size_t num_elements,
                                float* output_data, float scale,
                                int64_t zero_point) {
  for (size_t i = 0; i < num_elements; ++i) {
    output_data[i] = DequantizeValue(input_data[i], scale, zero_point);
  }
}

// Dequantizes `input_data` to `float` using per-channel affine parameters along
// `quantized_dimension` (normalized in `[-rank, rank - 1]`). `dims` must be
// non-null with `rank > 0`. `zero_points` may be null, in which case all zero
// points default to 0. Valid empty tensors return `kLiteRtStatusOk` without
// dereferencing `scales`, `input_data`, or `output_data`; invalid shapes,
// byte-count overflow, or null buffers for non-empty tensors return
// `kLiteRtStatusErrorInvalidArgument`.
template <typename InT>
inline LiteRtStatus ReferenceDequantizePerChannel(
    const InT* absl_nullable input_data, const int32_t* absl_nonnull dims,
    int rank, int32_t quantized_dimension, const float* absl_nullable scales,
    const int64_t* absl_nullable zero_points,
    float* absl_nullable output_data) {
  if (rank <= 0) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  Expected<AxisLayout> layout = PrepareAxisLayout(
      absl::MakeConstSpan(dims, rank), quantized_dimension, sizeof(InT));
  if (!layout || !CheckedByteCount(layout->num_elements, sizeof(float))) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  if (layout->IsEmpty()) {
    return kLiteRtStatusOk;
  }
  if (scales == nullptr || input_data == nullptr || output_data == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  for (size_t o = 0; o < layout->outer_size; ++o) {
    for (size_t c = 0; c < layout->axis_size; ++c) {
      const float scale = scales[c];
      const int64_t zp = zero_points != nullptr ? zero_points[c] : 0;
      const size_t base = (o * layout->axis_size + c) * layout->inner_size;
      for (size_t i = 0; i < layout->inner_size; ++i) {
        output_data[base + i] =
            DequantizeValue(input_data[base + i], scale, zp);
      }
    }
  }
  return kLiteRtStatusOk;
}

inline void ReferenceGelu(const float* input_data, size_t num_elements,
                          bool approximate, float* output_data) {
  if (approximate) {
    // Tanh-based GELU approximation:
    // 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))).
    constexpr float kGeluCubicCoeff = 0.044715f;
    const float kSqrtTwoOverPi = std::sqrt(2.0f / static_cast<float>(M_PI));
    ReferenceUnaryGeneric(
        input_data, num_elements, output_data, [kSqrtTwoOverPi](float val) {
          return 0.5f * val *
                 (1.0f + std::tanh(kSqrtTwoOverPi *
                                   (val + kGeluCubicCoeff * val * val * val)));
        });
  } else {
    ReferenceUnaryGeneric(input_data, num_elements, output_data, [](float val) {
      return 0.5f * val * (1.0f + std::erf(val / std::sqrt(2.0f)));
    });
  }
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_OPS_SIMPLE_UNARY_H_
