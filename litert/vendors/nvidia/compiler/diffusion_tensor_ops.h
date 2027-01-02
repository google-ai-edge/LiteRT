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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_TENSOR_OPS_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_TENSOR_OPS_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

// Tensor ops the "diffusion" partition policy (diffusion_lowering.h) takes
// beyond those of the policies validated on language models: the rounding,
// padding, slicing, reversal and pooling of the encoders and decoders that
// run beside a transformer (a patch grid, a feature stem, a waveform
// decoder). Left on the CPU, each of them cuts its graph into engines.
//
// A rule says when the plugin takes an op and what its lowering needs; the
// graph builder gathers the facts and maps the plans to layers
// (diffusion_tensor_ops_lowering.inc). Every rule is a function of the policy
// and asks for static shapes of positive dimensions and for unquantized
// FLOAT32 data computed at run time: no other policy changes what it selects,
// and an op outside a rule stays on the CPU.
//
// No TensorRT types: the tests of this header need neither TensorRT nor a
// GPU.

namespace litert::nvidia {

// The most dimensions a TensorRT tensor has (nvinfer1::Dims::MAX_DIMS).
inline constexpr size_t kMaxDiffusionTensorRank = 8;

// What a rule needs to know of a tensor of an op.
struct DiffusionOpTensor {
  // Computed at run time: not a constant of the model.
  bool runtime = false;
  // FLOAT32 without quantization parameters.
  bool float32_unquantized = false;
  // Ranked, with no dynamic dimension; `dims` is then its shape.
  bool is_static = false;
  std::vector<int64_t> dims;
};

// Whether `tensor` is unquantized FLOAT32 of a static shape of positive
// dimensions that TensorRT can hold: what every rule asks of the data an op
// gives.
inline bool IsDiffusionStaticFloat32(const DiffusionOpTensor& tensor) {
  if (!tensor.float32_unquantized || !tensor.is_static ||
      tensor.dims.size() > kMaxDiffusionTensorRank) {
    return false;
  }
  for (const int64_t dim : tensor.dims) {
    if (dim <= 0) {
      return false;
    }
  }
  return true;
}

// The same of the data an op reads, which is moreover computed at run time.
inline bool IsDiffusionRuntimeFloat32(const DiffusionOpTensor& tensor) {
  return tensor.runtime && IsDiffusionStaticFloat32(tensor);
}

// FLOOR and CEIL of `input` into `output`: one elementwise layer.
inline bool AcceptsDiffusionRounding(bool diffusion_policy,
                                     const DiffusionOpTensor& input,
                                     const DiffusionOpTensor& output) {
  return diffusion_policy && IsDiffusionRuntimeFloat32(input) &&
         IsDiffusionStaticFloat32(output) && input.dims == output.dims;
}

// LEAKY_RELU, x for x >= 0 and alpha * x below, lowered as max(x, alpha * x):
// the two agree exactly for alpha in [0, 1], and for no other alpha.
inline bool AcceptsDiffusionLeakyRelu(bool diffusion_policy,
                                      const DiffusionOpTensor& input,
                                      const DiffusionOpTensor& output,
                                      float alpha) {
  return diffusion_policy && IsDiffusionRuntimeFloat32(input) &&
         IsDiffusionStaticFloat32(output) && input.dims == output.dims &&
         std::isfinite(alpha) && alpha >= 0.0f && alpha <= 1.0f;
}

// What PlanDiffusionPad needs to know of a PAD op.
struct DiffusionPadFacts {
  DiffusionOpTensor input;
  DiffusionOpTensor output;
  // The paddings are an INT32 constant of shape `paddings_dims`, and
  // `paddings` its values row by row: before and after, for each axis.
  bool paddings_constant_int32 = false;
  std::vector<int64_t> paddings_dims;
  std::vector<int32_t> paddings;
};

// The zeros a PAD puts before and after the values along each axis.
struct DiffusionPadPlan {
  std::vector<int64_t> before;
  std::vector<int64_t> after;
};

// PAD with zeros by constant, non-negative amounts, lowered as a
// concatenation with zero constants along each padded axis. The output must
// be the input grown by the paddings.
inline std::optional<DiffusionPadPlan> PlanDiffusionPad(
    bool diffusion_policy, const DiffusionPadFacts& facts) {
  if (!diffusion_policy || !IsDiffusionRuntimeFloat32(facts.input) ||
      !IsDiffusionStaticFloat32(facts.output) ||
      !facts.paddings_constant_int32) {
    return std::nullopt;
  }
  const size_t rank = facts.input.dims.size();
  if (rank == 0 || facts.output.dims.size() != rank ||
      facts.paddings_dims.size() != 2 ||
      facts.paddings_dims[0] != static_cast<int64_t>(rank) ||
      facts.paddings_dims[1] != 2 || facts.paddings.size() != 2 * rank) {
    return std::nullopt;
  }
  DiffusionPadPlan plan;
  for (size_t axis = 0; axis < rank; ++axis) {
    const int64_t before = facts.paddings[2 * axis];
    const int64_t after = facts.paddings[2 * axis + 1];
    if (before < 0 || after < 0 ||
        facts.output.dims[axis] - facts.input.dims[axis] != before + after) {
      return std::nullopt;
    }
    plan.before.push_back(before);
    plan.after.push_back(after);
  }
  return plan;
}

// What PlanDiffusionStridedSlice needs to know of a STRIDED_SLICE op.
struct DiffusionStridedSliceFacts {
  DiffusionOpTensor input;
  DiffusionOpTensor output;
  // begin, end and strides are INT32 constants of one dimension, with these
  // values.
  bool indices_constant_int32 = false;
  std::vector<int32_t> begin;
  std::vector<int32_t> end;
  std::vector<int32_t> strides;
  // The options of the op were read, with these values.
  bool options_read = false;
  int32_t begin_mask = 0;
  int32_t end_mask = 0;
  int32_t ellipsis_mask = 0;
  int32_t new_axis_mask = 0;
  int32_t shrink_axis_mask = 0;
  bool offset = false;
};

// The elements a STRIDED_SLICE keeps along each axis: `size` of them, from
// `start`, every `stride`-th.
struct DiffusionStridedSlicePlan {
  std::vector<int64_t> start;
  std::vector<int64_t> size;
  std::vector<int64_t> stride;
};

// STRIDED_SLICE with constant begin, end and strides, one of each per axis,
// lowered as one slice layer. Strides are at least 1; a negative begin or end
// counts from the end of the axis, and a begin or end mask bit takes the
// whole of its side. The slice must lie within the axis without being
// clamped to it, and the output must have its shape. An op that inserts,
// removes or elides axes (ellipsis, new axis and shrink masks) or reads end
// as an offset is declined.
inline std::optional<DiffusionStridedSlicePlan> PlanDiffusionStridedSlice(
    bool diffusion_policy, const DiffusionStridedSliceFacts& facts) {
  if (!diffusion_policy || !IsDiffusionRuntimeFloat32(facts.input) ||
      !IsDiffusionStaticFloat32(facts.output) ||
      !facts.indices_constant_int32 || !facts.options_read ||
      facts.ellipsis_mask != 0 || facts.new_axis_mask != 0 ||
      facts.shrink_axis_mask != 0 || facts.offset) {
    return std::nullopt;
  }
  const size_t rank = facts.input.dims.size();
  if (rank == 0 || facts.output.dims.size() != rank ||
      facts.begin.size() != rank || facts.end.size() != rank ||
      facts.strides.size() != rank) {
    return std::nullopt;
  }
  DiffusionStridedSlicePlan plan;
  for (size_t axis = 0; axis < rank; ++axis) {
    const int64_t dim = facts.input.dims[axis];
    const int64_t stride = facts.strides[axis];
    if (stride < 1) {
      return std::nullopt;
    }
    int64_t begin = 0;
    if (((facts.begin_mask >> axis) & 1) == 0) {
      begin = facts.begin[axis];
      if (begin < 0) begin += dim;
    }
    int64_t end = dim;
    if (((facts.end_mask >> axis) & 1) == 0) {
      end = facts.end[axis];
      if (end < 0) end += dim;
    }
    if (begin < 0 || begin >= end || end > dim) {
      return std::nullopt;
    }
    const int64_t size = (end - begin - 1) / stride + 1;
    if (facts.output.dims[axis] != size) {
      return std::nullopt;
    }
    plan.start.push_back(begin);
    plan.size.push_back(size);
    plan.stride.push_back(stride);
  }
  return plan;
}

// What PlanDiffusionReverse needs to know of a REVERSE_V2 op.
struct DiffusionReverseFacts {
  DiffusionOpTensor input;
  DiffusionOpTensor output;
  // The axes are an INT32 constant of one dimension, with these values.
  bool axes_constant_int32 = false;
  std::vector<int32_t> axes;
};

// The axes a REVERSE_V2 reverses, each once, in increasing order.
struct DiffusionReversePlan {
  std::vector<int32_t> axes;
};

// REVERSE_V2 along constant axes, lowered as a gather of the reversed
// positions of each axis. An axis may be given from the end, and none twice.
inline std::optional<DiffusionReversePlan> PlanDiffusionReverse(
    bool diffusion_policy, const DiffusionReverseFacts& facts) {
  if (!diffusion_policy || !IsDiffusionRuntimeFloat32(facts.input) ||
      !IsDiffusionStaticFloat32(facts.output) ||
      facts.input.dims != facts.output.dims || !facts.axes_constant_int32) {
    return std::nullopt;
  }
  const int64_t rank = static_cast<int64_t>(facts.input.dims.size());
  if (rank == 0) {
    return std::nullopt;
  }
  std::vector<bool> reversed(static_cast<size_t>(rank), false);
  for (const int32_t given : facts.axes) {
    const int64_t axis = given < 0 ? given + rank : given;
    if (axis < 0 || axis >= rank || reversed[static_cast<size_t>(axis)]) {
      return std::nullopt;
    }
    reversed[static_cast<size_t>(axis)] = true;
  }
  DiffusionReversePlan plan;
  for (int64_t axis = 0; axis < rank; ++axis) {
    if (reversed[static_cast<size_t>(axis)]) {
      plan.axes.push_back(static_cast<int32_t>(axis));
    }
  }
  return plan;
}

// The positions a reversal of `size` elements reads, in order: size - 1 down
// to 0.
inline std::vector<int32_t> DiffusionReversedPositions(int64_t size) {
  std::vector<int32_t> positions;
  for (int64_t i = size - 1; i >= 0; --i) {
    positions.push_back(static_cast<int32_t>(i));
  }
  return positions;
}

// What PlanDiffusionAveragePool needs to know of an AVERAGE_POOL_2D op.
struct DiffusionAveragePoolFacts {
  DiffusionOpTensor input;   // NHWC
  DiffusionOpTensor output;  // NHWC
  // The options of the op were read, with these values.
  bool options_read = false;
  bool padding_valid = false;
  int32_t stride_h = 0;
  int32_t stride_w = 0;
  int32_t filter_h = 0;
  int32_t filter_w = 0;
  // The fused activation is none, or one the builder adds after any op.
  bool activation_supported = false;
};

// The windows of an AVERAGE_POOL_2D that tile its input.
struct DiffusionAveragePoolPlan {
  int64_t window_h = 0;
  int64_t window_w = 0;
  int64_t output_h = 0;
  int64_t output_w = 0;
};

// AVERAGE_POOL_2D over windows that tile the input (VALID padding, the stride
// of each axis its window, an input of whole windows), lowered as a reshape
// that gives each window two axes of its own and a mean over them. A pooling
// with overlapping windows, or with padding, is declined.
inline std::optional<DiffusionAveragePoolPlan> PlanDiffusionAveragePool(
    bool diffusion_policy, const DiffusionAveragePoolFacts& facts) {
  if (!diffusion_policy || !IsDiffusionRuntimeFloat32(facts.input) ||
      !IsDiffusionStaticFloat32(facts.output) || !facts.options_read ||
      !facts.padding_valid || !facts.activation_supported ||
      facts.input.dims.size() != 4 || facts.output.dims.size() != 4) {
    return std::nullopt;
  }
  if (facts.filter_h < 1 || facts.filter_w < 1 ||
      facts.stride_h != facts.filter_h || facts.stride_w != facts.filter_w) {
    return std::nullopt;
  }
  const std::vector<int64_t>& in = facts.input.dims;
  const std::vector<int64_t>& out = facts.output.dims;
  if (in[1] % facts.filter_h != 0 || in[2] % facts.filter_w != 0) {
    return std::nullopt;
  }
  DiffusionAveragePoolPlan plan;
  plan.window_h = facts.filter_h;
  plan.window_w = facts.filter_w;
  plan.output_h = in[1] / facts.filter_h;
  plan.output_w = in[2] / facts.filter_w;
  if (out[0] != in[0] || out[1] != plan.output_h || out[2] != plan.output_w ||
      out[3] != in[3]) {
    return std::nullopt;
  }
  return plan;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_TENSOR_OPS_H_
