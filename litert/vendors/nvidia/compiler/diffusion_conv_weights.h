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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_CONV_WEIGHTS_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_CONV_WEIGHTS_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"
#include "litert/vendors/nvidia/compiler/diffusion_tensor_ops.h"

// The filters of the convolutions the plugin lowers: where a filter may come
// from, how its elements are laid out for TensorRT, and which transposed and
// depthwise convolutions the "diffusion" partition policy
// (diffusion_lowering.h) takes. The graph builder gathers the facts and maps
// the plans to layers (diffusion_conv_lowering.inc).
//
// A filter is given to TensorRT as weights of a layer, so it must be known
// when the engine is built. Besides a FLOAT32 or FLOAT16 constant, which every
// policy takes, the diffusion policy takes the two forms a weight-only
// quantized export stores a filter in: an INT8 constant with a scale per
// output channel, and a FLOAT16 constant behind a DEQUANTIZE.
//
// The shapes and sizes the rules read come from a model file, which may say
// anything: the rules compare them without a sum or a product that could
// overflow, and take a constant only when it stores every element of its
// shape.
//
// No TensorRT types: the tests of this header need neither TensorRT nor a
// GPU.

namespace litert::nvidia {

// The element type of a filter, as far as the rules tell types apart.
enum class ConvFilterElement { kOther, kFloat32, kFloat16, kInt8 };

// Where the weights of a convolution come from.
enum class ConvFilterSource {
  // Not a filter the plugin lowers: the op stays on the CPU.
  kNone,
  // A FLOAT32 or FLOAT16 constant, in its own type.
  kFloatConstant,
  // An INT8 constant with a scale per output channel, dequantized on the
  // host to FLOAT32: scale[o] * q.
  kInt8PerChannelConstant,
  // The FLOAT32 result of a DEQUANTIZE of a FLOAT16 constant: the FLOAT16
  // elements of that constant.
  kFloat16Dequantize,
};

// What ClassifyConvFilter needs to know of the filter operand of a
// convolution.
struct ConvFilterFacts {
  // The operand is a constant of the model, of `element` and of `bytes`
  // bytes.
  bool constant = false;
  ConvFilterElement element = ConvFilterElement::kOther;
  int64_t bytes = 0;
  // Its static shape, output channels first (empty when unranked or dynamic).
  std::vector<int64_t> dims;
  // The quantization of a constant, when it is per channel: the axis and the
  // scale and zero point of each channel.
  bool per_channel_quantized = false;
  int32_t quantized_dimension = 0;
  std::vector<float> scales;
  std::vector<int64_t> zero_points;
  // The operand is not a constant but the result of a DEQUANTIZE that the
  // plugin takes as the widening of a FLOAT16 constant
  // (AcceptsFloat16ConstantDequantize), `dequantize_bytes` being the bytes of
  // that constant.
  bool float16_dequantize = false;
  int64_t dequantize_bytes = 0;
};

namespace diffusion_conv_weights_internal {

// The elements of a filter of shape `dims`, or 0 when it is not a static
// shape of four positive dimensions whose product an int64_t holds.
inline int64_t FilterElements(const std::vector<int64_t>& dims) {
  if (dims.size() != 4) {
    return 0;
  }
  int64_t elements = 1;
  for (const int64_t dim : dims) {
    if (dim <= 0 || elements > std::numeric_limits<int64_t>::max() / dim) {
      return 0;
    }
    elements *= dim;
  }
  return elements;
}

// Whether `bytes` bytes are `elements` elements of `element_size` bytes.
inline bool HoldsElements(int64_t bytes, int64_t elements,
                          int64_t element_size) {
  return bytes >= 0 && bytes % element_size == 0 &&
         bytes / element_size == elements;
}

}  // namespace diffusion_conv_weights_internal

// The source of the filter described by `facts`: a constant, or the
// DEQUANTIZE of one, of four dimensions that stores every element of its
// shape. A FLOAT32 or FLOAT16 constant is a source under every policy; the
// two others only under the diffusion policy:
//  - an INT8 constant quantized per channel along its first dimension, with a
//    zero point of 0 and a finite scale that is not negative for every output
//    channel;
//  - a DEQUANTIZE of a FLOAT16 constant.
// A constant of any other type, and a filter computed at run time, is none.
inline ConvFilterSource ClassifyConvFilter(bool diffusion_policy,
                                           const ConvFilterFacts& facts) {
  using diffusion_conv_weights_internal::FilterElements;
  using diffusion_conv_weights_internal::HoldsElements;
  if (facts.constant) {
    const int64_t elements = FilterElements(facts.dims);
    if (elements == 0) {
      return ConvFilterSource::kNone;
    }
    if (facts.element == ConvFilterElement::kFloat32 ||
        facts.element == ConvFilterElement::kFloat16) {
      const int64_t element_size = facts.element == ConvFilterElement::kFloat32
                                       ? static_cast<int64_t>(sizeof(float))
                                       : static_cast<int64_t>(sizeof(uint16_t));
      return HoldsElements(facts.bytes, elements, element_size)
                 ? ConvFilterSource::kFloatConstant
                 : ConvFilterSource::kNone;
    }
    if (!diffusion_policy || facts.element != ConvFilterElement::kInt8 ||
        !facts.per_channel_quantized || facts.quantized_dimension != 0) {
      return ConvFilterSource::kNone;
    }
    if (facts.bytes != elements ||
        facts.scales.size() != static_cast<size_t>(facts.dims[0]) ||
        facts.zero_points.size() != facts.scales.size()) {
      return ConvFilterSource::kNone;
    }
    for (size_t channel = 0; channel < facts.scales.size(); ++channel) {
      if (!std::isfinite(facts.scales[channel]) ||
          facts.scales[channel] < 0.0f || facts.zero_points[channel] != 0) {
        return ConvFilterSource::kNone;
      }
    }
    return ConvFilterSource::kInt8PerChannelConstant;
  }
  if (!diffusion_policy || !facts.float16_dequantize) {
    return ConvFilterSource::kNone;
  }
  const int64_t elements = FilterElements(facts.dims);
  if (elements == 0 || !HoldsElements(facts.dequantize_bytes, elements,
                                      static_cast<int64_t>(sizeof(uint16_t)))) {
    return ConvFilterSource::kNone;
  }
  return ConvFilterSource::kFloat16Dequantize;
}

// What IsConvBiasReadable needs to know of the bias operand of a CONV_2D: it
// is a constant of the model, of `element` and of `bytes` bytes.
struct ConvBiasFacts {
  bool constant = false;
  ConvFilterElement element = ConvFilterElement::kOther;
  int64_t bytes = 0;
};

// Whether the bias described by `facts` can be the bias of a convolution
// layer of `out_channels` channels: a FLOAT32 or FLOAT16 constant that stores
// one element per channel. Under every policy: a layer takes no other bias.
inline bool IsConvBiasReadable(const ConvBiasFacts& facts,
                               int64_t out_channels) {
  using diffusion_conv_weights_internal::HoldsElements;
  if (!facts.constant || out_channels <= 0) {
    return false;
  }
  if (facts.element == ConvFilterElement::kFloat32) {
    return HoldsElements(facts.bytes, out_channels,
                         static_cast<int64_t>(sizeof(float)));
  }
  if (facts.element == ConvFilterElement::kFloat16) {
    return HoldsElements(facts.bytes, out_channels,
                         static_cast<int64_t>(sizeof(uint16_t)));
  }
  return false;
}

// The type of the weights of a convolution.
enum class ConvWeightType { kFloat32, kFloat16 };

// The type the kernel or the bias of a convolution, stored in `stored`, is
// given to TensorRT in. Under the diffusion policy both get one type,
// whatever each is stored in: FLOAT16 where convolutions compute in it
// (`fp16_conv`, UseDiffusionFp16Conv), else FLOAT32, to which a FLOAT16
// filter widens exactly. Under every other policy each keeps the type it is
// stored in: those policies lower a convolution as they did.
inline ConvWeightType DiffusionConvWeightType(bool diffusion_policy,
                                              bool fp16_conv,
                                              ConvWeightType stored) {
  if (!diffusion_policy) {
    return stored;
  }
  return fp16_conv ? ConvWeightType::kFloat16 : ConvWeightType::kFloat32;
}

// The filter of a CONV_2D, [out, kernel_h, kernel_w, in] with elements of
// `element_size` bytes, in the layout TensorRT reads a convolution kernel
// in: [out, in, kernel_h, kernel_w]. `dst` holds as many bytes as `src`.
inline void ConvFilterToOihw(const uint8_t* src, int64_t out, int64_t kernel_h,
                             int64_t kernel_w, int64_t in, size_t element_size,
                             uint8_t* dst) {
  for (int64_t o = 0; o < out; ++o) {
    for (int64_t i = 0; i < in; ++i) {
      for (int64_t h = 0; h < kernel_h; ++h) {
        for (int64_t w = 0; w < kernel_w; ++w) {
          const size_t src_index =
              static_cast<size_t>(((o * kernel_h + h) * kernel_w + w) * in + i);
          const size_t dst_index =
              static_cast<size_t>(((o * in + i) * kernel_h + h) * kernel_w + w);
          std::memcpy(dst + dst_index * element_size,
                      src + src_index * element_size, element_size);
        }
      }
    }
  }
}

// The INT8 filter of a CONV_2D, [out, kernel_h, kernel_w, in] with a scale per
// output channel, as FLOAT32 in TensorRT's layout:
// dst[o, i, h, w] = scales[o] * float(src[o, h, w, i]).
inline void DequantizeInt8ConvFilterToOihw(const int8_t* src, int64_t out,
                                           int64_t kernel_h, int64_t kernel_w,
                                           int64_t in, const float* scales,
                                           float* dst) {
  for (int64_t o = 0; o < out; ++o) {
    const float scale = scales[o];
    for (int64_t i = 0; i < in; ++i) {
      for (int64_t h = 0; h < kernel_h; ++h) {
        for (int64_t w = 0; w < kernel_w; ++w) {
          const size_t src_index =
              static_cast<size_t>(((o * kernel_h + h) * kernel_w + w) * in + i);
          const size_t dst_index =
              static_cast<size_t>(((o * in + i) * kernel_h + h) * kernel_w + w);
          dst[dst_index] = scale * static_cast<float>(src[src_index]);
        }
      }
    }
  }
}

// The filter of a TRANSPOSE_CONV, [out, kernel_h, kernel_w, in], in the
// layout TensorRT reads a deconvolution kernel in: [in, out, kernel_h,
// kernel_w]. The taps keep their places: both give input element (y, x) times
// tap (h, w) to output element (y * stride_h + h, x * stride_w + w).
inline void TransposeConvFilterToIohw(const uint8_t* src, int64_t out,
                                      int64_t kernel_h, int64_t kernel_w,
                                      int64_t in, size_t element_size,
                                      uint8_t* dst) {
  for (int64_t o = 0; o < out; ++o) {
    for (int64_t i = 0; i < in; ++i) {
      for (int64_t h = 0; h < kernel_h; ++h) {
        for (int64_t w = 0; w < kernel_w; ++w) {
          const size_t src_index =
              static_cast<size_t>(((o * kernel_h + h) * kernel_w + w) * in + i);
          const size_t dst_index = static_cast<size_t>(
              ((i * out + o) * kernel_h + h) * kernel_w + w);
          std::memcpy(dst + dst_index * element_size,
                      src + src_index * element_size, element_size);
        }
      }
    }
  }
}

// The filter of a DEPTHWISE_CONV_2D over one input channel, [1, kernel_h,
// kernel_w, out], as the kernel of the convolution of that channel into `out`
// channels: [out, 1, kernel_h, kernel_w].
inline void DepthwiseFilterToOihw(const uint8_t* src, int64_t kernel_h,
                                  int64_t kernel_w, int64_t out,
                                  size_t element_size, uint8_t* dst) {
  for (int64_t o = 0; o < out; ++o) {
    for (int64_t h = 0; h < kernel_h; ++h) {
      for (int64_t w = 0; w < kernel_w; ++w) {
        const size_t src_index =
            static_cast<size_t>((h * kernel_w + w) * out + o);
        const size_t dst_index =
            static_cast<size_t>((o * kernel_h + h) * kernel_w + w);
        std::memcpy(dst + dst_index * element_size,
                    src + src_index * element_size, element_size);
      }
    }
  }
}

// `count` FLOAT16 values, given by their bits, as the FLOAT32 values they
// are: every FLOAT16 is a FLOAT32, subnormals, infinities and NaNs included.
inline void WidenHalfBitsToFloat32(const uint16_t* src, size_t count,
                                   float* dst) {
  for (size_t i = 0; i < count; ++i) {
    dst[i] = HalfBitsToFloat(src[i]);
  }
}

// The padding of a convolution, as far as the rules tell paddings apart.
enum class ConvPadding { kOther, kSame, kValid };

// What PlanDiffusionTransposeConv needs to know of a TRANSPOSE_CONV op.
struct DiffusionTransposeConvFacts {
  DiffusionOpTensor input;   // NHWC
  DiffusionOpTensor output;  // NHWC
  // The filter: its source and its shape [out, kernel_h, kernel_w, in].
  ConvFilterSource filter_source = ConvFilterSource::kNone;
  std::vector<int64_t> filter_dims;
  // The output shape operand is an INT32 constant of one dimension, with
  // these values.
  bool output_shape_constant_int32 = false;
  std::vector<int32_t> output_shape;
  // The options of the op were read, with these values.
  bool options_read = false;
  ConvPadding padding = ConvPadding::kOther;
  int32_t stride_h = 0;
  int32_t stride_w = 0;
  bool has_fused_activation = false;
  // The bias, when the op has one: an unquantized FLOAT32 constant of one
  // dimension that stores each of its `bias_elements` elements.
  bool has_bias = false;
  bool bias_constant_float32 = false;
  int64_t bias_elements = 0;
};

// The deconvolution of a TRANSPOSE_CONV.
struct DiffusionTransposeConvPlan {
  int64_t in_channels = 0;
  int64_t out_channels = 0;
  int64_t kernel_h = 0;
  int64_t kernel_w = 0;
  int64_t stride_h = 0;
  int64_t stride_w = 0;
};

namespace diffusion_conv_weights_internal {

// Whether `out` is the size of the whole deconvolution of `in` elements by
// `kernel` taps moved by `stride`, (in - 1) * stride + kernel. All four are
// positive.
inline bool IsWholeDeconvolution(int64_t in, int64_t out, int64_t kernel,
                                 int64_t stride) {
  return out >= kernel && (out - kernel) % stride == 0 &&
         (out - kernel) / stride == in - 1;
}

}  // namespace diffusion_conv_weights_internal

// TRANSPOSE_CONV with VALID padding and no fused activation, lowered as one
// deconvolution layer. The filter is a FLOAT32 or FLOAT16 constant or a
// DEQUANTIZE of a FLOAT16 constant; the output is the whole deconvolution,
// (in - 1) * stride + kernel along each spatial axis, and the output shape
// operand a constant that says the same; the bias is absent or a FLOAT32
// constant of one element per output channel. SAME padding, which crops the
// deconvolution, is declined.
inline std::optional<DiffusionTransposeConvPlan> PlanDiffusionTransposeConv(
    bool diffusion_policy, const DiffusionTransposeConvFacts& facts) {
  if (!diffusion_policy || !IsDiffusionRuntimeFloat32(facts.input) ||
      !IsDiffusionStaticFloat32(facts.output) || facts.input.dims.size() != 4 ||
      facts.output.dims.size() != 4 ||
      (facts.filter_source != ConvFilterSource::kFloatConstant &&
       facts.filter_source != ConvFilterSource::kFloat16Dequantize) ||
      diffusion_conv_weights_internal::FilterElements(facts.filter_dims) == 0 ||
      !facts.options_read || facts.padding != ConvPadding::kValid ||
      facts.has_fused_activation || facts.stride_h < 1 || facts.stride_w < 1 ||
      !facts.output_shape_constant_int32 || facts.output_shape.size() != 4) {
    return std::nullopt;
  }
  using diffusion_conv_weights_internal::IsWholeDeconvolution;
  const std::vector<int64_t>& in = facts.input.dims;
  const std::vector<int64_t>& out = facts.output.dims;
  DiffusionTransposeConvPlan plan;
  plan.out_channels = facts.filter_dims[0];
  plan.kernel_h = facts.filter_dims[1];
  plan.kernel_w = facts.filter_dims[2];
  plan.in_channels = facts.filter_dims[3];
  plan.stride_h = facts.stride_h;
  plan.stride_w = facts.stride_w;
  if (in[3] != plan.in_channels || out[0] != in[0] ||
      !IsWholeDeconvolution(in[1], out[1], plan.kernel_h, plan.stride_h) ||
      !IsWholeDeconvolution(in[2], out[2], plan.kernel_w, plan.stride_w) ||
      out[3] != plan.out_channels) {
    return std::nullopt;
  }
  for (size_t axis = 0; axis < 4; ++axis) {
    if (facts.output_shape[axis] != out[axis]) {
      return std::nullopt;
    }
  }
  if (facts.has_bias && (!facts.bias_constant_float32 ||
                         facts.bias_elements != plan.out_channels)) {
    return std::nullopt;
  }
  return plan;
}

// What PlanDiffusionDepthwiseConv needs to know of a DEPTHWISE_CONV_2D op.
struct DiffusionDepthwiseConvFacts {
  DiffusionOpTensor input;   // NHWC
  DiffusionOpTensor output;  // NHWC
  // The filter: its source and its shape [1, kernel_h, kernel_w, out].
  ConvFilterSource filter_source = ConvFilterSource::kNone;
  std::vector<int64_t> filter_dims;
  // The options of the op were read, with these values.
  bool options_read = false;
  ConvPadding padding = ConvPadding::kOther;
  int32_t stride_h = 0;
  int32_t stride_w = 0;
  int32_t dilation_h = 0;
  int32_t dilation_w = 0;
  int32_t depth_multiplier = 0;
  // The fused activation is none, or one the builder adds after any op.
  bool activation_supported = false;
  // The bias, when the op has one: an unquantized FLOAT32 constant of one
  // dimension that stores each of its `bias_elements` elements.
  bool has_bias = false;
  bool bias_constant_float32 = false;
  int64_t bias_elements = 0;
};

// The convolution of a DEPTHWISE_CONV_2D over one input channel.
struct DiffusionDepthwiseConvPlan {
  int64_t out_channels = 0;
  int64_t kernel_h = 0;
  int64_t kernel_w = 0;
};

namespace diffusion_conv_weights_internal {

// The size a convolution of `kernel` taps, `dilation` apart, moved by
// `stride`, gives along an axis of `in` elements, or 0 when it gives none.
// All four are positive.
inline int64_t ConvOutputSize(int64_t in, int64_t kernel, int64_t stride,
                              int64_t dilation, ConvPadding padding) {
  if (padding == ConvPadding::kSame) {
    return (in - 1) / stride + 1;
  }
  // The taps span (kernel - 1) * dilation + 1 elements: more than `in` when
  // the quotient below is less than kernel - 1.
  if (kernel - 1 > (in - 1) / dilation) {
    return 0;
  }
  const int64_t span = (kernel - 1) * dilation + 1;
  return (in - span) / stride + 1;
}

}  // namespace diffusion_conv_weights_internal

// DEPTHWISE_CONV_2D over an input of one channel, which is the plain
// convolution of that channel into depth-multiplier output channels, lowered
// as one convolution layer. The filter is a FLOAT32 or FLOAT16 constant or a
// DEQUANTIZE of a FLOAT16 constant; padding is SAME or VALID, strides and
// dilations at least 1; the output has the shape those give; the bias is
// absent or a FLOAT32 constant of one element per output channel. An input of
// several channels, a grouped convolution, is declined.
inline std::optional<DiffusionDepthwiseConvPlan> PlanDiffusionDepthwiseConv(
    bool diffusion_policy, const DiffusionDepthwiseConvFacts& facts) {
  using diffusion_conv_weights_internal::ConvOutputSize;
  if (!diffusion_policy || !IsDiffusionRuntimeFloat32(facts.input) ||
      !IsDiffusionStaticFloat32(facts.output) || facts.input.dims.size() != 4 ||
      facts.output.dims.size() != 4 ||
      (facts.filter_source != ConvFilterSource::kFloatConstant &&
       facts.filter_source != ConvFilterSource::kFloat16Dequantize) ||
      diffusion_conv_weights_internal::FilterElements(facts.filter_dims) == 0 ||
      !facts.options_read ||
      (facts.padding != ConvPadding::kSame &&
       facts.padding != ConvPadding::kValid) ||
      !facts.activation_supported || facts.stride_h < 1 || facts.stride_w < 1 ||
      facts.dilation_h < 1 || facts.dilation_w < 1) {
    return std::nullopt;
  }
  const std::vector<int64_t>& in = facts.input.dims;
  const std::vector<int64_t>& out = facts.output.dims;
  DiffusionDepthwiseConvPlan plan;
  plan.kernel_h = facts.filter_dims[1];
  plan.kernel_w = facts.filter_dims[2];
  plan.out_channels = facts.filter_dims[3];
  if (in[3] != 1 || facts.filter_dims[0] != 1 ||
      facts.depth_multiplier != plan.out_channels || out[0] != in[0] ||
      out[1] != ConvOutputSize(in[1], plan.kernel_h, facts.stride_h,
                               facts.dilation_h, facts.padding) ||
      out[2] != ConvOutputSize(in[2], plan.kernel_w, facts.stride_w,
                               facts.dilation_w, facts.padding) ||
      out[3] != plan.out_channels) {
    return std::nullopt;
  }
  if (facts.has_bias && (!facts.bias_constant_float32 ||
                         facts.bias_elements != plan.out_channels)) {
    return std::nullopt;
  }
  return plan;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_CONV_WEIGHTS_H_
