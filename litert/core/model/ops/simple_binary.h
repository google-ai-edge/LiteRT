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

#ifndef ODML_LITERT_LITERT_CORE_MODEL_OPS_SIMPLE_BINARY_H_
#define ODML_LITERT_LITERT_CORE_MODEL_OPS_SIMPLE_BINARY_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>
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
#include "tflite/converter/schema/schema_generated.h"

namespace litert::internal {

inline LiteRtStatus InferElementwiseBinary(absl::Span<Dims> input_shapes,
                                           std::vector<Dims>& output_shapes) {
  if (input_shapes.size() != 2 || output_shapes.size() != 1) {
    LITERT_LOG(LITERT_ERROR,
               "Invalid number of input/output shapes for binary op.");
    return kLiteRtStatusErrorShapeInferenceFailed;
  }
  const auto& s1 = input_shapes[0];
  const auto& s2 = input_shapes[1];

  size_t rank1 = s1.size();
  size_t rank2 = s2.size();
  size_t max_rank = std::max(rank1, rank2);
  Dims out_shape(max_rank);

  for (int i = 0; i < max_rank; ++i) {
    // Reverse index
    int idx1 = rank1 - 1 - i;
    int idx2 = rank2 - 1 - i;
    int32_t d1 = (idx1 >= 0) ? s1[idx1] : 1;
    int32_t d2 = (idx2 >= 0) ? s2[idx2] : 1;

    if (d1 == -1 || d2 == -1) {
      out_shape[max_rank - 1 - i] = -1;
    } else if (d1 == d2) {
      out_shape[max_rank - 1 - i] = d1;
    } else if (d1 == 1) {
      out_shape[max_rank - 1 - i] = d2;
    } else if (d2 == 1) {
      out_shape[max_rank - 1 - i] = d1;
    } else {
      LITERT_LOG(LITERT_ERROR, "Incompatible dims for binary op.");
      return kLiteRtStatusErrorShapeInferenceFailed;
    }
  }

  output_shapes[0] = std::move(out_shape);
  return kLiteRtStatusOk;
}

#define DEFINE_SIMPLE_BINARY_INFER(name)                              \
  inline LiteRtStatus Infer##name(const LiteRtOpT& op,                \
                                  absl::Span<Dims> input_shapes,      \
                                  std::vector<Dims>& output_shapes) { \
    return InferElementwiseBinary(input_shapes, output_shapes);       \
  }

DEFINE_SIMPLE_BINARY_INFER(Add)
DEFINE_SIMPLE_BINARY_INFER(Atan2)
DEFINE_SIMPLE_BINARY_INFER(Div)
DEFINE_SIMPLE_BINARY_INFER(Equal)
DEFINE_SIMPLE_BINARY_INFER(FloorDiv)
DEFINE_SIMPLE_BINARY_INFER(FloorMod)
DEFINE_SIMPLE_BINARY_INFER(Greater)
DEFINE_SIMPLE_BINARY_INFER(GreaterEqual)
DEFINE_SIMPLE_BINARY_INFER(Less)
DEFINE_SIMPLE_BINARY_INFER(LessEqual)
DEFINE_SIMPLE_BINARY_INFER(LogicalAnd)
DEFINE_SIMPLE_BINARY_INFER(LogicalOr)
DEFINE_SIMPLE_BINARY_INFER(Maximum)
DEFINE_SIMPLE_BINARY_INFER(Minimum)
DEFINE_SIMPLE_BINARY_INFER(Mul)
DEFINE_SIMPLE_BINARY_INFER(NotEqual)
DEFINE_SIMPLE_BINARY_INFER(Pow)
DEFINE_SIMPLE_BINARY_INFER(Prelu)
DEFINE_SIMPLE_BINARY_INFER(SquaredDifference)
DEFINE_SIMPLE_BINARY_INFER(Sub)

#undef DEFINE_SIMPLE_BINARY_INFER

namespace detail {

template <typename In1T, typename In2T, typename OutT, typename BinaryOp>
inline void ExecuteBinaryWithPlan(const BroadcastPlan<2>& plan,
                                  const In1T* a_data, const In2T* b_data,
                                  OutT* output_data, BinaryOp&& op) {
  for (const BroadcastSpan<2>& span : plan.Spans()) {
    const size_t a_base = span.input_offsets[0];
    const size_t b_base = span.input_offsets[1];
    const size_t a_step = span.input_steps[0];
    const size_t b_step = span.input_steps[1];
    OutT* out_ptr = output_data + span.output_offset;
    for (size_t i = 0; i < span.count; ++i) {
      out_ptr[i] = op(a_data[a_base + i * a_step], b_data[b_base + i * b_step]);
    }
  }
}

template <typename In1T, typename In2T, typename OutT, typename Fn>
inline LiteRtStatus InvokeBinaryWithPlanFromRawPointers(
    const In1T* absl_nullable a_data, const int32_t* absl_nullable a_dims,
    int a_rank, const In2T* absl_nullable b_data,
    const int32_t* absl_nullable b_dims, int b_rank,
    OutT* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank, Fn&& fn) {
  Expected<absl::Span<const int32_t>> a_span = MakeDimsSpan(a_dims, a_rank);
  Expected<absl::Span<const int32_t>> b_span = MakeDimsSpan(b_dims, b_rank);
  Expected<absl::Span<const int32_t>> out_span =
      MakeDimsSpan(output_dims, rank);
  if (!a_span || !b_span || !out_span) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  Expected<BroadcastPlan<2>> plan = PrepareBroadcastPlan<2>(
      {*a_span, *b_span}, {sizeof(In1T), sizeof(In2T)}, *out_span, sizeof(OutT),
      BroadcastOutputMode::kInferredExact);
  if (!plan) {
    return plan.Error().Status();
  }
  if (plan->IsEmpty()) {
    return kLiteRtStatusOk;
  }
  if (a_data == nullptr || b_data == nullptr || output_data == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  return fn(*plan, a_data, b_data, output_data);
}

}  // namespace detail

// Evaluates `op(a, b)` elementwise over two concrete tensors under
// trailing-dimension NumPy broadcasting (`output.dims == broadcast(a.dims,
// b.dims)`).
//
// Domain and preconditions:
//   - Shapes must be concrete and nonnegative, and `output.dims` must equal the
//     exact inferred broadcast shape of `a.dims` and `b.dims`.
//   - Span capacities must cover the checked element counts for all tensors.
//   - `output.data` must not alias `a.data` or `b.data` when broadcasting.
//   - Valid empty outputs return `kLiteRtStatusOk` without invoking `op` or
//     dereferencing any data pointer.
template <typename In1T, typename In2T, typename OutT, typename BinaryOp>
inline LiteRtStatus ReferenceBinaryGeneric(ConstTensorView<In1T> a,
                                           ConstTensorView<In2T> b,
                                           TensorView<OutT> output,
                                           BinaryOp op) {
  Expected<BroadcastPlan<2>> plan = PrepareBroadcastPlan(a, b, output);
  if (!plan) {
    return plan.Error().Status();
  }
  if (plan->IsEmpty()) {
    return kLiteRtStatusOk;
  }
  detail::ExecuteBinaryWithPlan(*plan, a.data.data(), b.data.data(),
                                output.data.data(), op);
  return kLiteRtStatusOk;
}

// Raw-pointer overload of `ReferenceBinaryGeneric` for callers with separate
// data and dimension pointers. Valid empty outputs return `kLiteRtStatusOk`
// before checking data pointers for null, and `*_dims` may be null when
// `*_rank == 0`.
template <typename InT, typename OutT, typename BinaryOp>
inline LiteRtStatus ReferenceBinaryGeneric(
    const InT* absl_nullable input1_data,
    const int32_t* absl_nullable input1_dims, int input1_rank,
    const InT* absl_nullable input2_data,
    const int32_t* absl_nullable input2_dims, int input2_rank,
    OutT* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank, BinaryOp op) {
  return detail::InvokeBinaryWithPlanFromRawPointers<InT, InT, OutT>(
      input1_data, input1_dims, input1_rank, input2_data, input2_dims,
      input2_rank, output_data, output_dims, rank,
      [&](const BroadcastPlan<2>& plan, const InT* a, const InT* b, OutT* out) {
        detail::ExecuteBinaryWithPlan(plan, a, b, out, op);
        return kLiteRtStatusOk;
      });
}

namespace detail {

template <typename BinaryOp>
inline LiteRtStatus ReferenceBinaryWithActivation(
    const float* absl_nullable a_data, const int32_t* absl_nullable a_dims,
    int a_rank, const float* absl_nullable b_data,
    const int32_t* absl_nullable b_dims, int b_rank,
    float* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank, BinaryOp op, tflite::ActivationFunctionType faf) {
  return InvokeBinaryWithPlanFromRawPointers<float, float, float>(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank,
      [&](const BroadcastPlan<2>& plan, const float* a, const float* b,
          float* out) {
        ExecuteBinaryWithPlan(plan, a, b, out, op);
        ApplyActivation(out, plan.output_num_elements, faf);
        return kLiteRtStatusOk;
      });
}

}  // namespace detail

// Elementwise float arithmetic reference kernels (`Add`, `Sub`, `Mul`, `Div`,
// `Pow`) under trailing-dimension NumPy broadcasting, with optional fused
// activation (`faf`) where supported. Follows `ReferenceBinaryGeneric`'s
// raw-pointer validation contract.
inline LiteRtStatus ReferenceAdd(
    const float* absl_nullable a_data, const int32_t* absl_nullable a_dims,
    int a_rank, const float* absl_nullable b_data,
    const int32_t* absl_nullable b_dims, int b_rank,
    float* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank,
    tflite::ActivationFunctionType faf = tflite::ActivationFunctionType_NONE) {
  return detail::ReferenceBinaryWithActivation(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, std::plus<float>(), faf);
}

inline LiteRtStatus ReferenceSub(
    const float* absl_nullable a_data, const int32_t* absl_nullable a_dims,
    int a_rank, const float* absl_nullable b_data,
    const int32_t* absl_nullable b_dims, int b_rank,
    float* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank,
    tflite::ActivationFunctionType faf = tflite::ActivationFunctionType_NONE) {
  return detail::ReferenceBinaryWithActivation(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, std::minus<float>(), faf);
}

inline LiteRtStatus ReferenceMul(
    const float* absl_nullable a_data, const int32_t* absl_nullable a_dims,
    int a_rank, const float* absl_nullable b_data,
    const int32_t* absl_nullable b_dims, int b_rank,
    float* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank,
    tflite::ActivationFunctionType faf = tflite::ActivationFunctionType_NONE) {
  return detail::ReferenceBinaryWithActivation(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, std::multiplies<float>(), faf);
}

inline LiteRtStatus ReferenceDiv(
    const float* absl_nullable a_data, const int32_t* absl_nullable a_dims,
    int a_rank, const float* absl_nullable b_data,
    const int32_t* absl_nullable b_dims, int b_rank,
    float* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank,
    tflite::ActivationFunctionType faf = tflite::ActivationFunctionType_NONE) {
  return detail::ReferenceBinaryWithActivation(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, std::divides<float>(), faf);
}

inline LiteRtStatus ReferencePow(const float* absl_nullable a_data,
                                 const int32_t* absl_nullable a_dims,
                                 int a_rank, const float* absl_nullable b_data,
                                 const int32_t* absl_nullable b_dims,
                                 int b_rank, float* absl_nullable output_data,
                                 const int32_t* absl_nullable output_dims,
                                 int rank) {
  return ReferenceBinaryGeneric(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, [](float a, float b) { return std::pow(a, b); });
}

namespace detail {

// Compares two elements using IEEE-754 `float` semantics for custom 16-bit
// floating-point storage types (e.g. `bf16_t`, whose `operator==` is bitwise)
// while delegating directly to `pred(lhs, rhs)` for built-in types.
template <typename T, typename Pred>
inline auto MakeElementwiseCompare(Pred pred) {
  return [pred](const T& lhs, const T& rhs) {
    if constexpr (kIsFloatingPoint<T> && !std::is_floating_point_v<T>) {
      return pred(static_cast<float>(lhs), static_cast<float>(rhs));
    } else {
      return pred(lhs, rhs);
    }
  };
}

}  // namespace detail

// Elementwise comparison reference kernels (`Equal`, `NotEqual`, `Greater`,
// `GreaterEqual`, `Less`, `LessEqual`) under trailing-dimension NumPy
// broadcasting. Uses IEEE-754 `float` comparisons for custom floating-point
// storage types (`kIsFloatingPoint<T>`) and follows `ReferenceBinaryGeneric`'s
// raw-pointer validation contract.
template <typename T, typename OutT = bool>
inline LiteRtStatus ReferenceEqual(const T* absl_nullable a_data,
                                   const int32_t* absl_nullable a_dims,
                                   int a_rank, const T* absl_nullable b_data,
                                   const int32_t* absl_nullable b_dims,
                                   int b_rank, OutT* absl_nullable output_data,
                                   const int32_t* absl_nullable output_dims,
                                   int rank) {
  return ReferenceBinaryGeneric(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, detail::MakeElementwiseCompare<T>(std::equal_to<>()));
}

template <typename T, typename OutT = bool>
inline LiteRtStatus ReferenceNotEqual(const T* absl_nullable a_data,
                                      const int32_t* absl_nullable a_dims,
                                      int a_rank, const T* absl_nullable b_data,
                                      const int32_t* absl_nullable b_dims,
                                      int b_rank,
                                      OutT* absl_nullable output_data,
                                      const int32_t* absl_nullable output_dims,
                                      int rank) {
  return ReferenceBinaryGeneric(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, detail::MakeElementwiseCompare<T>(std::not_equal_to<>()));
}

template <typename T, typename OutT = bool>
inline LiteRtStatus ReferenceGreater(const T* absl_nullable a_data,
                                     const int32_t* absl_nullable a_dims,
                                     int a_rank, const T* absl_nullable b_data,
                                     const int32_t* absl_nullable b_dims,
                                     int b_rank,
                                     OutT* absl_nullable output_data,
                                     const int32_t* absl_nullable output_dims,
                                     int rank) {
  return ReferenceBinaryGeneric(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, detail::MakeElementwiseCompare<T>(std::greater<>()));
}

template <typename T, typename OutT = bool>
inline LiteRtStatus ReferenceGreaterEqual(
    const T* absl_nullable a_data, const int32_t* absl_nullable a_dims,
    int a_rank, const T* absl_nullable b_data,
    const int32_t* absl_nullable b_dims, int b_rank,
    OutT* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank) {
  return ReferenceBinaryGeneric(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, detail::MakeElementwiseCompare<T>(std::greater_equal<>()));
}

template <typename T, typename OutT = bool>
inline LiteRtStatus ReferenceLess(const T* absl_nullable a_data,
                                  const int32_t* absl_nullable a_dims,
                                  int a_rank, const T* absl_nullable b_data,
                                  const int32_t* absl_nullable b_dims,
                                  int b_rank, OutT* absl_nullable output_data,
                                  const int32_t* absl_nullable output_dims,
                                  int rank) {
  return ReferenceBinaryGeneric(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, detail::MakeElementwiseCompare<T>(std::less<>()));
}

template <typename T, typename OutT = bool>
inline LiteRtStatus ReferenceLessEqual(
    const T* absl_nullable a_data, const int32_t* absl_nullable a_dims,
    int a_rank, const T* absl_nullable b_data,
    const int32_t* absl_nullable b_dims, int b_rank,
    OutT* absl_nullable output_data, const int32_t* absl_nullable output_dims,
    int rank) {
  return ReferenceBinaryGeneric(
      a_data, a_dims, a_rank, b_data, b_dims, b_rank, output_data, output_dims,
      rank, detail::MakeElementwiseCompare<T>(std::less_equal<>()));
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_CORE_MODEL_OPS_SIMPLE_BINARY_H_
