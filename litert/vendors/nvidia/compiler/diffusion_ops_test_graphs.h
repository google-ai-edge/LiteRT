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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_OPS_TEST_GRAPHS_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_OPS_TEST_GRAPHS_H_

// Graphs of the tensor ops and convolutions the diffusion partition policy
// takes (diffusion_tensor_ops.h, diffusion_conv_weights.h), one op each over
// small synthetic shapes, and what each op computes as plain loops:
// diffusion_partition_report_host_test partitions them between other ops,
// diffusion_ops_build_test builds plans for them, and diffusion_ops_gpu_test
// runs the plans on a device and compares them with the loops.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia::diffusion_ops_test {

// Sets or clears an environment variable for a scope and restores the prior
// value on exit.
class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_(name) {
    if (const char* current = std::getenv(name); current != nullptr) {
      previous_ = current;
    }
    if (value == nullptr) {
      unsetenv(name_.c_str());
    } else {
      setenv(name_.c_str(), value, 1);
    }
  }
  ~ScopedTestEnv() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedTestEnv(const ScopedTestEnv&) = delete;
  ScopedTestEnv& operator=(const ScopedTestEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

inline constexpr char kPolicy[] = "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY";
inline constexpr char kActivations[] =
    "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS";
inline constexpr char kFp16Conv[] =
    "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV";

// The values of LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS: FP32 activations,
// FP16, BF16, and unset (null), which is FP32 under the diffusion policy.
inline constexpr const char* kActivationModes[] = {"0", "1", "bf16", nullptr};

inline std::string Printable(const char* value) {
  return value == nullptr ? "<unset>" : value;
}

// A graph built tensor by tensor and op by op, in the order of the calls. It
// owns its model and the bytes of its constants.
class TestGraph {
 public:
  TestGraph() : graph_(&model_.EmplaceSubgraph()) {}
  TestGraph(const TestGraph&) = delete;
  TestGraph& operator=(const TestGraph&) = delete;

  // A FLOAT32 input of the graph.
  LiteRtTensorT& Input(const std::vector<int32_t>& dims) {
    LiteRtTensorT& tensor = Value(dims);
    graph_->Inputs().push_back(&tensor);
    return tensor;
  }

  // A tensor an op computes.
  LiteRtTensorT& Value(const std::vector<int32_t>& dims,
                       LiteRtElementType type = kLiteRtElementTypeFloat32) {
    LiteRtTensorT& tensor = graph_->EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(type, dims));
    return tensor;
  }

  LiteRtTensorT& Float32Constant(const std::vector<int32_t>& dims,
                                 const std::vector<float>& values) {
    return Constant(kLiteRtElementTypeFloat32, dims, values.data(),
                    values.size() * sizeof(float));
  }

  // A FLOAT16 constant of the values nearest `values`.
  LiteRtTensorT& Float16Constant(const std::vector<int32_t>& dims,
                                 const std::vector<float>& values) {
    std::vector<uint16_t> bits;
    for (const float value : values) bits.push_back(FloatToHalfBits(value));
    return Constant(kLiteRtElementTypeFloat16, dims, bits.data(),
                    bits.size() * sizeof(uint16_t));
  }

  LiteRtTensorT& Int32Constant(const std::vector<int32_t>& dims,
                               const std::vector<int32_t>& values) {
    return Constant(kLiteRtElementTypeInt32, dims, values.data(),
                    values.size() * sizeof(int32_t));
  }

  // An INT8 constant quantized per channel along its first dimension.
  LiteRtTensorT& Int8PerChannelConstant(
      const std::vector<int32_t>& dims, const std::vector<int8_t>& values,
      const std::vector<float>& scales,
      const std::vector<int64_t>& zero_points) {
    LiteRtTensorT& tensor =
        Constant(kLiteRtElementTypeInt8, dims, values.data(), values.size());
    tensor.SetQarams(MakePerChannelQuantization(
        scales, zero_points, /*quantized_dimension=*/0, tensor));
    return tensor;
  }

  // An op of `code` with `options`, a T type of the TFLite schema, over
  // `inputs`, giving `output`.
  template <typename Options>
  LiteRtOpT& Op(LiteRtOpCode code, Options options,
                const std::vector<LiteRtTensorT*>& inputs,
                LiteRtTensorT& output) {
    tflite::BuiltinOptionsUnion options_union;
    options_union.Set(std::move(options));
    return AddOp(code, std::move(options_union), inputs, output);
  }

  // An op of `code`, which has no options, over `inputs`, giving `output`.
  LiteRtOpT& Op(LiteRtOpCode code, const std::vector<LiteRtTensorT*>& inputs,
                LiteRtTensorT& output) {
    return AddOp(code, tflite::BuiltinOptionsUnion(), inputs, output);
  }

  // Makes `tensor` an output of the graph.
  void Output(LiteRtTensorT& tensor) { graph_->Outputs().push_back(&tensor); }

  LiteRtSubgraphT& subgraph() { return *graph_; }

  // Whether the builder takes `op` under the environment as it is.
  bool Supported(LiteRtOpT& op) {
    return IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), &op));
  }

  litert::Expected<TensorRtBuildResult> Build() {
    return BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

 private:
  LiteRtTensorT& Constant(LiteRtElementType type,
                          const std::vector<int32_t>& dims, const void* data,
                          size_t bytes) {
    const uint8_t* const first = static_cast<const uint8_t*>(data);
    constants_.emplace_back(first, first + bytes);
    LiteRtTensorT& tensor = Value(dims, type);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(constants_.back().data(), bytes));
    return tensor;
  }

  LiteRtOpT& AddOp(LiteRtOpCode code, tflite::BuiltinOptionsUnion options,
                   const std::vector<LiteRtTensorT*>& inputs,
                   LiteRtTensorT& output) {
    LiteRtOpT& op = graph_->EmplaceOp();
    op.SetOpCode(code);
    litert::internal::SetTflOptions(op, std::move(options));
    for (LiteRtTensorT* input : inputs) {
      litert::internal::AttachInput(input, op);
    }
    litert::internal::AttachOutput(&output, op);
    return op;
  }

  LiteRtModelT model_;
  LiteRtSubgraphT* graph_;
  std::deque<std::vector<uint8_t>> constants_;
};

// The ops of the diffusion policy the tests build, each in one form.
enum class DiffusionOpKind {
  kFloor,
  kCeil,
  kLeakyRelu,
  kPad,
  kStridedSlice,
  kReverse,
  kAveragePool,
  // CONV_2D by an INT8 filter with a scale per output channel.
  kConvInt8Filter,
  // CONV_2D, dilated and with SAME padding, by a FLOAT16 filter behind a
  // DEQUANTIZE.
  kConvFloat16Filter,
  // TRANSPOSE_CONV by a FLOAT16 filter behind a DEQUANTIZE.
  kTransposeConv,
  // DEPTHWISE_CONV_2D of one input channel by a FLOAT16 filter behind a
  // DEQUANTIZE.
  kDepthwiseConv,
};

inline constexpr DiffusionOpKind kDiffusionOpKinds[] = {
    DiffusionOpKind::kFloor,
    DiffusionOpKind::kCeil,
    DiffusionOpKind::kLeakyRelu,
    DiffusionOpKind::kPad,
    DiffusionOpKind::kStridedSlice,
    DiffusionOpKind::kReverse,
    DiffusionOpKind::kAveragePool,
    DiffusionOpKind::kConvInt8Filter,
    DiffusionOpKind::kConvFloat16Filter,
    DiffusionOpKind::kTransposeConv,
    DiffusionOpKind::kDepthwiseConv,
};

inline const char* DiffusionOpKindName(DiffusionOpKind kind) {
  switch (kind) {
    case DiffusionOpKind::kFloor:
      return "floor";
    case DiffusionOpKind::kCeil:
      return "ceil";
    case DiffusionOpKind::kLeakyRelu:
      return "leaky_relu";
    case DiffusionOpKind::kPad:
      return "pad";
    case DiffusionOpKind::kStridedSlice:
      return "strided_slice";
    case DiffusionOpKind::kReverse:
      return "reverse_v2";
    case DiffusionOpKind::kAveragePool:
      return "average_pool_2d";
    case DiffusionOpKind::kConvInt8Filter:
      return "conv_2d_int8_filter";
    case DiffusionOpKind::kConvFloat16Filter:
      return "conv_2d_float16_filter";
    case DiffusionOpKind::kTransposeConv:
      return "transpose_conv";
    case DiffusionOpKind::kDepthwiseConv:
      return "depthwise_conv_2d";
  }
  return "";
}

// Whether the op of `kind` is a convolution, whose values TensorRT computes
// with rounded inputs.
inline bool IsConvolution(DiffusionOpKind kind) {
  return kind == DiffusionOpKind::kConvInt8Filter ||
         kind == DiffusionOpKind::kConvFloat16Filter ||
         kind == DiffusionOpKind::kTransposeConv ||
         kind == DiffusionOpKind::kDepthwiseConv;
}

// The shapes of the tests, NHWC. Every op but the depthwise convolution reads
// [1, 1, kWidth, kChannels]; that one reads [1, 1, kDepthwiseWidth, 1].
inline constexpr int32_t kWidth = 64;
inline constexpr int32_t kChannels = 16;
inline constexpr int32_t kDepthwiseWidth = 1024;
// The channels the convolutions give.
inline constexpr int32_t kConvOut = 8;
inline constexpr int32_t kDepthwiseOut = 6;
inline constexpr float kLeakyReluAlpha = 0.1f;
inline constexpr int32_t kPadBefore = 2;
inline constexpr int32_t kPadAfter = 1;
inline constexpr int32_t kSliceStride = 4;
inline constexpr int32_t kPoolWindow = 4;
inline constexpr int32_t kConvKernel = 3;
inline constexpr int32_t kConvDilation = 3;
inline constexpr int32_t kTransposeConvKernel = 4;
inline constexpr int32_t kTransposeConvStride = 2;
inline constexpr int32_t kDepthwiseKernel = 12;
inline constexpr int32_t kDepthwiseStride = 3;

inline std::vector<int32_t> InputDims(DiffusionOpKind kind) {
  if (kind == DiffusionOpKind::kDepthwiseConv) {
    return {1, 1, kDepthwiseWidth, 1};
  }
  return {1, 1, kWidth, kChannels};
}

inline std::vector<int32_t> OutputDims(DiffusionOpKind kind) {
  switch (kind) {
    case DiffusionOpKind::kFloor:
    case DiffusionOpKind::kCeil:
    case DiffusionOpKind::kLeakyRelu:
    case DiffusionOpKind::kReverse:
      return {1, 1, kWidth, kChannels};
    case DiffusionOpKind::kPad:
      return {1, 1, kWidth + kPadBefore + kPadAfter, kChannels};
    case DiffusionOpKind::kStridedSlice:
      return {1, 1, kWidth / kSliceStride, kChannels};
    case DiffusionOpKind::kAveragePool:
      return {1, 1, kWidth / kPoolWindow, kChannels};
    case DiffusionOpKind::kConvInt8Filter:
      return {1, 1, kWidth - kConvKernel + 1, kConvOut};
    case DiffusionOpKind::kConvFloat16Filter:
      return {1, 1, kWidth, kConvOut};
    case DiffusionOpKind::kTransposeConv:
      return {1, 1, (kWidth - 1) * kTransposeConvStride + kTransposeConvKernel,
              kConvOut};
    case DiffusionOpKind::kDepthwiseConv:
      return {1, 1, (kDepthwiseWidth - kDepthwiseKernel) / kDepthwiseStride + 1,
              kDepthwiseOut};
  }
  return {};
}

inline size_t Volume(const std::vector<int32_t>& dims) {
  size_t volume = 1;
  for (const int32_t dim : dims) volume *= static_cast<size_t>(dim);
  return volume;
}

// Values every FLOAT16 holds: multiples of 1/64 of magnitude below 1.
inline std::vector<float> FilterValues(size_t count) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] =
        static_cast<float>(static_cast<int>((i * 29 + 7) % 61) - 30) / 64.0f;
  }
  return values;
}

inline std::vector<float> BiasValues(size_t count) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = 0.0625f * static_cast<float>(static_cast<int>(i % 9) - 4);
  }
  return values;
}

// The INT8 elements and the scale of each output channel of the filter of
// kConvInt8Filter, [kConvOut, 1, kConvKernel, kChannels]. Every fourth scale
// is 0.
inline std::vector<int8_t> Int8FilterValues() {
  std::vector<int8_t> values(static_cast<size_t>(kConvOut) * kConvKernel *
                             kChannels);
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<int8_t>(static_cast<int>((i * 37 + 5) % 255) - 127);
  }
  return values;
}

inline std::vector<float> Int8FilterScales() {
  std::vector<float> scales(kConvOut);
  for (int32_t o = 0; o < kConvOut; ++o) {
    scales[o] = 0.0009765625f * static_cast<float>(o % 4);
  }
  return scales;
}

// The values of an input of `count` elements: quarters between -5 and 5, the
// whole numbers among them, in an order without period along the width.
inline std::vector<float> InputValues(size_t count) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] =
        0.25f * static_cast<float>(static_cast<int>((i * 37 + 11) % 41) - 20);
  }
  return values;
}

// Adds the op of `kind` to `graph`, reading `input` of InputDims(kind), with
// the DEQUANTIZE of its filter before it when it has one, and returns it.
// `*output` is its result, of OutputDims(kind). With `replacement` the op has
// that op code instead of its own and keeps its operands: an op no policy
// takes in the place of the op.
inline LiteRtOpT& AddDiffusionOp(
    TestGraph& graph, DiffusionOpKind kind, LiteRtTensorT& input,
    LiteRtTensorT** output,
    std::optional<LiteRtOpCode> replacement = std::nullopt) {
  LiteRtTensorT& out = graph.Value(OutputDims(kind));
  *output = &out;
  const auto code = [&](LiteRtOpCode own) {
    return replacement.has_value() ? *replacement : own;
  };
  // A FLOAT16 constant of `dims` and the FLOAT32 tensor a DEQUANTIZE makes of
  // it.
  const auto dequantized_filter =
      [&](const std::vector<int32_t>& dims) -> LiteRtTensorT& {
    LiteRtTensorT& constant =
        graph.Float16Constant(dims, FilterValues(Volume(dims)));
    LiteRtTensorT& filter = graph.Value(dims);
    graph.Op(kLiteRtOpCodeTflDequantize, tflite::DequantizeOptionsT(),
             {&constant}, filter);
    return filter;
  };
  switch (kind) {
    case DiffusionOpKind::kFloor:
      return graph.Op(code(kLiteRtOpCodeTflFloor), {&input}, out);
    case DiffusionOpKind::kCeil:
      return graph.Op(code(kLiteRtOpCodeTflCeil), {&input}, out);
    case DiffusionOpKind::kLeakyRelu: {
      tflite::LeakyReluOptionsT options;
      options.alpha = kLeakyReluAlpha;
      return graph.Op(code(kLiteRtOpCodeTflLeakyRelu), std::move(options),
                      {&input}, out);
    }
    case DiffusionOpKind::kPad: {
      LiteRtTensorT& paddings = graph.Int32Constant(
          {4, 2}, {0, 0, 0, 0, kPadBefore, kPadAfter, 0, 0});
      return graph.Op(code(kLiteRtOpCodeTflPad), tflite::PadOptionsT(),
                      {&input, &paddings}, out);
    }
    case DiffusionOpKind::kStridedSlice: {
      LiteRtTensorT& begin = graph.Int32Constant({4}, {0, 0, 0, 0});
      LiteRtTensorT& end = graph.Int32Constant({4}, {1, 1, kWidth, kChannels});
      LiteRtTensorT& strides =
          graph.Int32Constant({4}, {1, 1, kSliceStride, 1});
      return graph.Op(code(kLiteRtOpCodeTflStridedSlice),
                      tflite::StridedSliceOptionsT(),
                      {&input, &begin, &end, &strides}, out);
    }
    case DiffusionOpKind::kReverse: {
      LiteRtTensorT& axes = graph.Int32Constant({1}, {2});
      return graph.Op(code(kLiteRtOpCodeTflReverseV2),
                      tflite::ReverseV2OptionsT(), {&input, &axes}, out);
    }
    case DiffusionOpKind::kAveragePool: {
      tflite::Pool2DOptionsT options;
      options.padding = tflite::Padding_VALID;
      options.stride_h = 1;
      options.stride_w = kPoolWindow;
      options.filter_height = 1;
      options.filter_width = kPoolWindow;
      return graph.Op(code(kLiteRtOpCodeTflAveragePool2d), std::move(options),
                      {&input}, out);
    }
    case DiffusionOpKind::kConvInt8Filter: {
      LiteRtTensorT& filter = graph.Int8PerChannelConstant(
          {kConvOut, 1, kConvKernel, kChannels}, Int8FilterValues(),
          Int8FilterScales(), std::vector<int64_t>(kConvOut, 0));
      LiteRtTensorT& bias =
          graph.Float32Constant({kConvOut}, BiasValues(kConvOut));
      tflite::Conv2DOptionsT options;
      options.padding = tflite::Padding_VALID;
      options.stride_h = 1;
      options.stride_w = 1;
      options.dilation_h_factor = 1;
      options.dilation_w_factor = 1;
      return graph.Op(code(kLiteRtOpCodeTflConv2d), std::move(options),
                      {&input, &filter, &bias}, out);
    }
    case DiffusionOpKind::kConvFloat16Filter: {
      LiteRtTensorT& filter =
          dequantized_filter({kConvOut, 1, kConvKernel, kChannels});
      LiteRtTensorT& bias =
          graph.Float32Constant({kConvOut}, BiasValues(kConvOut));
      tflite::Conv2DOptionsT options;
      options.padding = tflite::Padding_SAME;
      options.stride_h = 1;
      options.stride_w = 1;
      options.dilation_h_factor = 1;
      options.dilation_w_factor = kConvDilation;
      return graph.Op(code(kLiteRtOpCodeTflConv2d), std::move(options),
                      {&input, &filter, &bias}, out);
    }
    case DiffusionOpKind::kTransposeConv: {
      LiteRtTensorT& output_shape = graph.Int32Constant({4}, OutputDims(kind));
      LiteRtTensorT& filter =
          dequantized_filter({kConvOut, 1, kTransposeConvKernel, kChannels});
      LiteRtTensorT& bias =
          graph.Float32Constant({kConvOut}, BiasValues(kConvOut));
      tflite::TransposeConvOptionsT options;
      options.padding = tflite::Padding_VALID;
      options.stride_h = 1;
      options.stride_w = kTransposeConvStride;
      return graph.Op(code(kLiteRtOpCodeTflTransposeConv), std::move(options),
                      {&output_shape, &filter, &input, &bias}, out);
    }
    case DiffusionOpKind::kDepthwiseConv: {
      LiteRtTensorT& filter =
          dequantized_filter({1, 1, kDepthwiseKernel, kDepthwiseOut});
      LiteRtTensorT& bias =
          graph.Float32Constant({kDepthwiseOut}, BiasValues(kDepthwiseOut));
      tflite::DepthwiseConv2DOptionsT options;
      options.padding = tflite::Padding_VALID;
      options.stride_h = 1;
      options.stride_w = kDepthwiseStride;
      options.depth_multiplier = kDepthwiseOut;
      options.dilation_h_factor = 1;
      options.dilation_w_factor = 1;
      return graph.Op(code(kLiteRtOpCodeTflDepthwiseConv2d), std::move(options),
                      {&input, &filter, &bias}, out);
    }
  }
  std::abort();
}

// A convolution along the width of one row: input [width, in], filter
// [out, kernel, in] and bias [out] give [out_width, out], the tap j of output
// x reading input x * stride + j * dilation - pad_before, or nothing outside
// the row. The sum is taken in double.
inline std::vector<float> RowConvolution(
    const std::vector<float>& input, int32_t width, int32_t in,
    const std::vector<float>& filter, int32_t out, int32_t kernel,
    const std::vector<float>& bias, int32_t stride, int32_t dilation,
    int32_t pad_before, int32_t out_width) {
  std::vector<float> result(static_cast<size_t>(out_width) * out);
  for (int32_t x = 0; x < out_width; ++x) {
    for (int32_t o = 0; o < out; ++o) {
      double sum = bias[o];
      for (int32_t j = 0; j < kernel; ++j) {
        const int32_t source = x * stride + j * dilation - pad_before;
        if (source < 0 || source >= width) continue;
        for (int32_t i = 0; i < in; ++i) {
          sum +=
              static_cast<double>(input[static_cast<size_t>(source) * in + i]) *
              filter[(static_cast<size_t>(o) * kernel + j) * in + i];
        }
      }
      result[static_cast<size_t>(x) * out + o] = static_cast<float>(sum);
    }
  }
  return result;
}

// What the op of `kind` gives for `input`, of InputDims(kind), as plain
// loops over the constants AddDiffusionOp gives it.
inline std::vector<float> DiffusionOpReference(
    DiffusionOpKind kind, const std::vector<float>& input) {
  const std::vector<int32_t> out_dims = OutputDims(kind);
  const int32_t out_width = out_dims[2];
  std::vector<float> out(Volume(out_dims), 0.0f);
  // The elements a FLOAT16 filter of `count` holds.
  const auto float16_filter = [](size_t count) {
    std::vector<float> values = FilterValues(count);
    for (float& value : values) {
      value = HalfBitsToFloat(FloatToHalfBits(value));
    }
    return values;
  };
  switch (kind) {
    case DiffusionOpKind::kFloor:
      for (size_t i = 0; i < out.size(); ++i) out[i] = std::floor(input[i]);
      return out;
    case DiffusionOpKind::kCeil:
      for (size_t i = 0; i < out.size(); ++i) out[i] = std::ceil(input[i]);
      return out;
    case DiffusionOpKind::kLeakyRelu:
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = input[i] >= 0.0f ? input[i] : kLeakyReluAlpha * input[i];
      }
      return out;
    case DiffusionOpKind::kPad:
      for (int32_t x = 0; x < kWidth; ++x) {
        for (int32_t c = 0; c < kChannels; ++c) {
          out[static_cast<size_t>(x + kPadBefore) * kChannels + c] =
              input[static_cast<size_t>(x) * kChannels + c];
        }
      }
      return out;
    case DiffusionOpKind::kStridedSlice:
      for (int32_t x = 0; x < out_width; ++x) {
        for (int32_t c = 0; c < kChannels; ++c) {
          out[static_cast<size_t>(x) * kChannels + c] =
              input[static_cast<size_t>(x) * kSliceStride * kChannels + c];
        }
      }
      return out;
    case DiffusionOpKind::kReverse:
      for (int32_t x = 0; x < kWidth; ++x) {
        for (int32_t c = 0; c < kChannels; ++c) {
          out[static_cast<size_t>(x) * kChannels + c] =
              input[static_cast<size_t>(kWidth - 1 - x) * kChannels + c];
        }
      }
      return out;
    case DiffusionOpKind::kAveragePool:
      for (int32_t x = 0; x < out_width; ++x) {
        for (int32_t c = 0; c < kChannels; ++c) {
          double sum = 0.0;
          for (int32_t j = 0; j < kPoolWindow; ++j) {
            sum +=
                input[static_cast<size_t>(x * kPoolWindow + j) * kChannels + c];
          }
          out[static_cast<size_t>(x) * kChannels + c] =
              static_cast<float>(sum / kPoolWindow);
        }
      }
      return out;
    case DiffusionOpKind::kConvInt8Filter: {
      const std::vector<int8_t> quantized = Int8FilterValues();
      const std::vector<float> scales = Int8FilterScales();
      std::vector<float> filter(quantized.size());
      const size_t per_channel = quantized.size() / kConvOut;
      for (size_t i = 0; i < quantized.size(); ++i) {
        filter[i] = scales[i / per_channel] * static_cast<float>(quantized[i]);
      }
      return RowConvolution(input, kWidth, kChannels, filter, kConvOut,
                            kConvKernel, BiasValues(kConvOut), /*stride=*/1,
                            /*dilation=*/1, /*pad_before=*/0, out_width);
    }
    case DiffusionOpKind::kConvFloat16Filter:
      // SAME padding of a kernel that spans (3 - 1) * 3 + 1 = 7 elements: 3
      // before and 3 after.
      return RowConvolution(
          input, kWidth, kChannels,
          float16_filter(static_cast<size_t>(kConvOut) * kConvKernel *
                         kChannels),
          kConvOut, kConvKernel, BiasValues(kConvOut), /*stride=*/1,
          kConvDilation, /*pad_before=*/(kConvKernel - 1) * kConvDilation / 2,
          out_width);
    case DiffusionOpKind::kTransposeConv: {
      const std::vector<float> filter = float16_filter(
          static_cast<size_t>(kConvOut) * kTransposeConvKernel * kChannels);
      const std::vector<float> bias = BiasValues(kConvOut);
      std::vector<double> sums(out.size());
      for (int32_t x = 0; x < out_width; ++x) {
        for (int32_t o = 0; o < kConvOut; ++o) {
          sums[static_cast<size_t>(x) * kConvOut + o] = bias[o];
        }
      }
      for (int32_t x = 0; x < kWidth; ++x) {
        for (int32_t j = 0; j < kTransposeConvKernel; ++j) {
          const size_t target =
              static_cast<size_t>(x) * kTransposeConvStride + j;
          for (int32_t o = 0; o < kConvOut; ++o) {
            for (int32_t i = 0; i < kChannels; ++i) {
              sums[target * kConvOut + o] +=
                  static_cast<double>(
                      input[static_cast<size_t>(x) * kChannels + i]) *
                  filter[(static_cast<size_t>(o) * kTransposeConvKernel + j) *
                             kChannels +
                         i];
            }
          }
        }
      }
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<float>(sums[i]);
      }
      return out;
    }
    case DiffusionOpKind::kDepthwiseConv: {
      // The filter [1, 1, kernel, out] as [out, kernel, 1].
      const std::vector<float> depthwise =
          float16_filter(static_cast<size_t>(kDepthwiseKernel) * kDepthwiseOut);
      std::vector<float> filter(depthwise.size());
      for (int32_t o = 0; o < kDepthwiseOut; ++o) {
        for (int32_t j = 0; j < kDepthwiseKernel; ++j) {
          filter[static_cast<size_t>(o) * kDepthwiseKernel + j] =
              depthwise[static_cast<size_t>(j) * kDepthwiseOut + o];
        }
      }
      return RowConvolution(input, kDepthwiseWidth, /*in=*/1, filter,
                            kDepthwiseOut, kDepthwiseKernel,
                            BiasValues(kDepthwiseOut), kDepthwiseStride,
                            /*dilation=*/1, /*pad_before=*/0, out_width);
    }
  }
  return out;
}

// The filter [channels, 1, 3, channels] and the bias of the CONV_2D that
// SingleOpGraph may put before its op.
inline std::vector<float> LeadingConvFilter(int32_t channels) {
  std::vector<float> filter =
      FilterValues(static_cast<size_t>(channels) * 3 * channels);
  for (float& value : filter) value *= 0.25f;
  return filter;
}

// A graph of the one op of `kind`, with the DEQUANTIZE of its filter when it
// has one. With `behind_convolution` the op reads the result of a CONV_2D
// with a constant FLOAT32 filter, SAME padding and the shape of its input:
// under the defaults of the diffusion policy that convolution computes in
// FLOAT16 and holds its result as an FP16 island value and an NCHW twin,
// which the op then reads.
class SingleOpGraph {
 public:
  explicit SingleOpGraph(DiffusionOpKind kind, bool behind_convolution = false)
      : kind_(kind), behind_convolution_(behind_convolution) {
    const std::vector<int32_t> dims = InputDims(kind);
    LiteRtTensorT* value = &graph_.Input(dims);
    if (behind_convolution) {
      const int32_t channels = dims[3];
      LiteRtTensorT& filter = graph_.Float32Constant(
          {channels, 1, 3, channels}, LeadingConvFilter(channels));
      LiteRtTensorT& bias =
          graph_.Float32Constant({channels}, BiasValues(channels));
      LiteRtTensorT& convolved = graph_.Value(dims);
      tflite::Conv2DOptionsT options;
      options.padding = tflite::Padding_SAME;
      options.stride_h = 1;
      options.stride_w = 1;
      options.dilation_h_factor = 1;
      options.dilation_w_factor = 1;
      graph_.Op(kLiteRtOpCodeTflConv2d, std::move(options),
                {value, &filter, &bias}, convolved);
      value = &convolved;
    }
    LiteRtTensorT* output = nullptr;
    op_ = &AddDiffusionOp(graph_, kind, *value, &output);
    graph_.Output(*output);
  }

  bool Supported() { return graph_.Supported(*op_); }

  litert::Expected<TensorRtBuildResult> Build() { return graph_.Build(); }

  size_t InputElements() const { return Volume(InputDims(kind_)); }
  size_t OutputElements() const { return Volume(OutputDims(kind_)); }

  // What the graph gives for `input`, as plain loops.
  std::vector<float> Reference(const std::vector<float>& input) const {
    if (!behind_convolution_) {
      return DiffusionOpReference(kind_, input);
    }
    const std::vector<int32_t> dims = InputDims(kind_);
    return DiffusionOpReference(
        kind_, RowConvolution(input, dims[2], dims[3],
                              LeadingConvFilter(dims[3]), dims[3],
                              /*kernel=*/3, BiasValues(dims[3]), /*stride=*/1,
                              /*dilation=*/1, /*pad_before=*/1, dims[2]));
  }

 private:
  DiffusionOpKind kind_;
  bool behind_convolution_;
  TestGraph graph_;
  LiteRtOpT* op_ = nullptr;
};

}  // namespace litert::nvidia::diffusion_ops_test

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DIFFUSION_OPS_TEST_GRAPHS_H_
