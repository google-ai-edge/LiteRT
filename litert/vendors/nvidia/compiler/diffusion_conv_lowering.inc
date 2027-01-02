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

// Members of TensorRtGraphBuilder (compiler/tensorrt_graph_builder.cc), which
// includes this file inside the class: the filters of the convolutions the
// builder lowers (diffusion_conv_weights.h), and the two convolutions the
// "diffusion" partition policy adds to CONV_2D,
//   TRANSPOSE_CONV     -> a deconvolution layer
//   DEPTHWISE_CONV_2D  -> a convolution layer, over an input of one channel
// A filter is given to TensorRT as the weights of its layer. The builder
// reads it from a FLOAT32 or FLOAT16 constant under every policy, and under
// the diffusion policy also from an INT8 constant with a scale per output
// channel (CONV_2D only) and from the FLOAT16 constant behind a DEQUANTIZE.
// The lowerings of the two convolutions read their input with GetTensor and
// give their result with SetOutputTensor: they take no part in FP16 islands or
// NCHW twins.

public:
// The FLOAT16 constant that `filter` is the DEQUANTIZE of, when the builder
// takes that DEQUANTIZE as the widening of a constant
// (IsDiffusionFloat16ConstantDequantize).
static std::optional<Tensor> Float16DequantizeSourceOf(const Tensor& filter) {
  if (filter.HasWeights() || filter.IsSubgraphInput()) {
    return std::nullopt;
  }
  const auto dequantize = filter.GetDefiningOp();
  if (!dequantize.HasValue() ||
      dequantize->Code() != kLiteRtOpCodeTflDequantize) {
    return std::nullopt;
  }
  const auto widens = IsDiffusionFloat16ConstantDequantize(*dequantize);
  if (!widens.HasValue() || !*widens) {
    return std::nullopt;
  }
  return dequantize->Inputs()[0];
}

// Where the weights of a convolution with the filter operand `filter` come
// from (ClassifyConvFilter).
static ConvFilterSource ConvFilterSourceOf(const Tensor& filter) {
  ConvFilterFacts facts;
  bool is_static = false;
  DescribeStaticShape(filter, &is_static, &facts.dims);
  if (filter.HasWeights()) {
    facts.constant = true;
    switch (filter.ElementType()) {
      case litert::ElementType::Float32:
        facts.element = ConvFilterElement::kFloat32;
        break;
      case litert::ElementType::Float16:
        facts.element = ConvFilterElement::kFloat16;
        break;
      case litert::ElementType::Int8:
        facts.element = ConvFilterElement::kInt8;
        break;
      default:
        break;
    }
    facts.bytes = static_cast<int64_t>(filter.Weights().Bytes().size());
    if (filter.QTypeId() == kLiteRtQuantizationPerChannel) {
      const auto q = filter.PerChannelQuantization();
      if (q.scales != nullptr && q.zero_points != nullptr) {
        facts.per_channel_quantized = true;
        facts.quantized_dimension = q.quantized_dimension;
        facts.scales.assign(q.scales, q.scales + q.num_channels);
        facts.zero_points.assign(q.zero_points, q.zero_points + q.num_channels);
      }
    }
  } else if (const auto source = Float16DequantizeSourceOf(filter);
             source.has_value()) {
    facts.float16_dequantize = true;
    facts.dequantize_bytes =
        static_cast<int64_t>(source->Weights().Bytes().size());
  }
  return ClassifyConvFilter(DiffusionPolicyRequested(), facts);
}

// Whether the builder can read the weights of CONV_2D `op` as those of a
// convolution layer: its filter (ConvFilterSourceOf) and, when it has one,
// its bias (IsConvBiasReadable).
static bool HasConv2dWeightSources(const Op& op) {
  if (op.Inputs().size() < 2 ||
      ConvFilterSourceOf(op.Inputs()[1]) == ConvFilterSource::kNone) {
    return false;
  }
  if (op.Inputs().size() < 3 || op.Inputs()[2].Get() == nullptr) {
    return true;
  }
  // A filter with a source has a static shape, output channels first.
  bool filter_static = false;
  std::vector<int64_t> filter_dims;
  DescribeStaticShape(op.Inputs()[1], &filter_static, &filter_dims);
  if (!filter_static || filter_dims.empty()) {
    return false;
  }
  const Tensor bias = op.Inputs()[2];
  ConvBiasFacts facts;
  if (bias.HasWeights()) {
    facts.constant = true;
    if (bias.ElementType() == litert::ElementType::Float32) {
      facts.element = ConvFilterElement::kFloat32;
    } else if (bias.ElementType() == litert::ElementType::Float16) {
      facts.element = ConvFilterElement::kFloat16;
    }
    facts.bytes = static_cast<int64_t>(bias.Weights().Bytes().size());
  }
  return IsConvBiasReadable(facts, filter_dims[0]);
}

// The plan of TRANSPOSE_CONV `op` when the diffusion policy takes it
// (PlanDiffusionTransposeConv). Its operands are the output shape, the
// filter, the input and, when it has one, the bias.
static std::optional<DiffusionTransposeConvPlan> DiffusionTransposeConvPlanOf(
    const Op& op) {
  if (!DiffusionPolicyRequested() ||
      (op.Inputs().size() != 3 && op.Inputs().size() != 4) ||
      op.Outputs().size() != 1) {
    return std::nullopt;
  }
  DiffusionTransposeConvFacts facts;
  facts.input = DescribeDiffusionOpTensor(op.Inputs()[2]);
  facts.output = DescribeDiffusionOpTensor(op.Outputs()[0]);
  const Tensor filter = op.Inputs()[1];
  facts.filter_source = ConvFilterSourceOf(filter);
  bool filter_static = false;
  DescribeStaticShape(filter, &filter_static, &facts.filter_dims);
  if (auto shape = DiffusionInt32VectorOf(op.Inputs()[0]); shape.has_value()) {
    facts.output_shape_constant_int32 = true;
    facts.output_shape = std::move(*shape);
  }
  const LiteRtCompilerContext* ctx = op.ctx();
  uint32_t padding = litert::kPaddingSame;
  uint32_t activation = litert::kActivationFunctionTypeNone;
  facts.options_read =
      ctx->get_transpose_conv_padding_option(op.Get(), &padding) ==
          kLiteRtStatusOk &&
      ctx->get_transpose_conv_stride_h_option(op.Get(), &facts.stride_h) ==
          kLiteRtStatusOk &&
      ctx->get_transpose_conv_stride_w_option(op.Get(), &facts.stride_w) ==
          kLiteRtStatusOk &&
      ctx->get_transpose_conv_fused_activation_option(op.Get(), &activation) ==
          kLiteRtStatusOk;
  facts.padding = DiffusionConvPaddingOf(padding);
  facts.has_fused_activation =
      activation != litert::kActivationFunctionTypeNone;
  if (op.Inputs().size() == 4 && op.Inputs()[3].Get() != nullptr) {
    DescribeDiffusionConvBias(op.Inputs()[3], &facts.has_bias,
                              &facts.bias_constant_float32,
                              &facts.bias_elements);
  }
  return PlanDiffusionTransposeConv(/*diffusion_policy=*/true, facts);
}

// The plan of DEPTHWISE_CONV_2D `op` when the diffusion policy takes it as a
// convolution of one input channel (PlanDiffusionDepthwiseConv).
static std::optional<DiffusionDepthwiseConvPlan> DiffusionDepthwiseConvPlanOf(
    const Op& op) {
  if (!DiffusionPolicyRequested() ||
      (op.Inputs().size() != 2 && op.Inputs().size() != 3) ||
      op.Outputs().size() != 1) {
    return std::nullopt;
  }
  DiffusionDepthwiseConvFacts facts;
  facts.input = DescribeDiffusionOpTensor(op.Inputs()[0]);
  facts.output = DescribeDiffusionOpTensor(op.Outputs()[0]);
  const Tensor filter = op.Inputs()[1];
  facts.filter_source = ConvFilterSourceOf(filter);
  bool filter_static = false;
  DescribeStaticShape(filter, &filter_static, &facts.filter_dims);
  const LiteRtCompilerContext* ctx = op.ctx();
  uint32_t padding = litert::kPaddingSame;
  uint32_t activation = litert::kActivationFunctionTypeNone;
  facts.options_read =
      ctx->get_depthwise_conv_2d_padding_option(op.Get(), &padding) ==
          kLiteRtStatusOk &&
      ctx->get_depthwise_conv_2d_stride_h_option(op.Get(), &facts.stride_h) ==
          kLiteRtStatusOk &&
      ctx->get_depthwise_conv_2d_stride_w_option(op.Get(), &facts.stride_w) ==
          kLiteRtStatusOk &&
      ctx->get_depthwise_conv_2d_dilation_h_option(
          op.Get(), &facts.dilation_h) == kLiteRtStatusOk &&
      ctx->get_depthwise_conv_2d_dilation_w_option(
          op.Get(), &facts.dilation_w) == kLiteRtStatusOk &&
      ctx->get_depthwise_conv_2d_depth_multiplier_option(
          op.Get(), &facts.depth_multiplier) == kLiteRtStatusOk &&
      ctx->get_depthwise_conv_2d_fused_activation_option(
          op.Get(), &activation) == kLiteRtStatusOk;
  facts.padding = DiffusionConvPaddingOf(padding);
  facts.activation_supported = IsSupportedFusedActivation(activation);
  if (op.Inputs().size() == 3 && op.Inputs()[2].Get() != nullptr) {
    DescribeDiffusionConvBias(op.Inputs()[2], &facts.has_bias,
                              &facts.bias_constant_float32,
                              &facts.bias_elements);
  }
  return PlanDiffusionDepthwiseConv(/*diffusion_policy=*/true, facts);
}

// Whether DEPTHWISE_CONV_2D `op` is lowered as a convolution of one input
// channel: the one-row form of every policy (IsDepthwiseConv2dSupported)
// declines it, and the diffusion policy takes it.
static bool IsDiffusionDepthwiseConv2d(const Op& op) {
  const auto one_row = IsDepthwiseConv2dSupported(op);
  if (one_row.HasValue() && *one_row) {
    return false;
  }
  return DiffusionDepthwiseConvPlanOf(op).has_value();
}

private:
static ConvPadding DiffusionConvPaddingOf(uint32_t padding) {
  if (padding == litert::kPaddingSame) {
    return ConvPadding::kSame;
  }
  if (padding == litert::kPaddingValid) {
    return ConvPadding::kValid;
  }
  return ConvPadding::kOther;
}

// What the rules need to know of the bias operand `bias` of a convolution:
// whether it is an unquantized FLOAT32 constant of one dimension that stores
// each of its elements, and how many those are.
static void DescribeDiffusionConvBias(const Tensor& bias, bool* has_bias,
                                      bool* constant_float32,
                                      int64_t* elements) {
  *has_bias = true;
  *constant_float32 = false;
  *elements = 0;
  bool is_static = false;
  std::vector<int64_t> dims;
  DescribeStaticShape(bias, &is_static, &dims);
  if (!is_static || dims.size() != 1 || !bias.HasWeights() ||
      bias.ElementType() != litert::ElementType::Float32 ||
      bias.QTypeId() != kLiteRtQuantizationNone) {
    return;
  }
  const size_t bytes = bias.Weights().Bytes().size();
  if (bytes % sizeof(float) != 0 ||
      static_cast<int64_t>(bytes / sizeof(float)) != dims[0]) {
    return;
  }
  *constant_float32 = true;
  *elements = dims[0];
}

// The elements of a float filter as the model stores them: the bytes, the
// size of an element and the type TensorRT calls it.
struct DiffusionFloatFilter {
  const uint8_t* bytes = nullptr;
  size_t element_size = 0;
  nvinfer1::DataType type = nvinfer1::DataType::kFLOAT;
};

// The elements of `filter`, a FLOAT32 or FLOAT16 constant or the DEQUANTIZE
// of a FLOAT16 constant, of `elements` elements.
Expected<DiffusionFloatFilter> ReadDiffusionFloatFilter(const Tensor& filter,
                                                        int64_t elements) {
  Tensor constant = filter;
  if (!filter.HasWeights()) {
    const auto source = Float16DequantizeSourceOf(filter);
    if (!source.has_value()) {
      return Error(kLiteRtStatusErrorUnsupported,
                   "The filter of a convolution is not a constant the builder "
                   "reads");
    }
    constant = *source;
  }
  DiffusionFloatFilter read;
  if (constant.ElementType() == litert::ElementType::Float16) {
    read.element_size = sizeof(uint16_t);
    read.type = nvinfer1::DataType::kHALF;
  } else if (constant.ElementType() == litert::ElementType::Float32) {
    read.element_size = sizeof(float);
    read.type = nvinfer1::DataType::kFLOAT;
  } else {
    return Error(kLiteRtStatusErrorUnsupported,
                 "The filter of a convolution must be FP32 or FP16");
  }
  const auto bytes = constant.Weights().Bytes();
  if (bytes.size() != static_cast<size_t>(elements) * read.element_size) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "Unexpected convolution filter size");
  }
  read.bytes = reinterpret_cast<const uint8_t*>(bytes.data());
  return read;
}

// The kernel of CONV_2D `op` in TensorRT's layout, from the source of its
// filter (ConvFilterSourceOf).
Expected<nvinfer1::Weights> MakeConv2dKernelWeights(const Op& op) {
  const Tensor filter = op.Inputs()[1];
  const ConvFilterSource source = ConvFilterSourceOf(filter);
  if (source == ConvFilterSource::kFloatConstant) {
    return MakeConv2dWeightsOihw(filter);
  }
  if (source == ConvFilterSource::kNone) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "The filter of a Conv2D is not a constant the builder reads");
  }
  LITERT_ASSIGN_OR_RETURN(auto type, filter.RankedTensorType());
  const auto dims = type.Layout().Dimensions();
  const int64_t out_channels = dims[0];
  const int64_t kernel_h = dims[1];
  const int64_t kernel_w = dims[2];
  const int64_t in_channels = dims[3];
  // The source says the filter stores this many elements: the product does
  // not overflow.
  const int64_t elements = out_channels * kernel_h * kernel_w * in_channels;
  if (source == ConvFilterSource::kInt8PerChannelConstant) {
    const auto q = filter.PerChannelQuantization();
    const auto bytes = filter.Weights().Bytes();
    owned_weights_.emplace_back(static_cast<size_t>(elements) * sizeof(float));
    auto& storage = owned_weights_.back();
    DequantizeInt8ConvFilterToOihw(
        reinterpret_cast<const int8_t*>(bytes.data()), out_channels, kernel_h,
        kernel_w, in_channels, q.scales,
        reinterpret_cast<float*>(storage.data()));
    return nvinfer1::Weights{nvinfer1::DataType::kFLOAT, storage.data(),
                             elements};
  }
  LITERT_ASSIGN_OR_RETURN(const DiffusionFloatFilter read,
                          ReadDiffusionFloatFilter(filter, elements));
  owned_weights_.emplace_back(static_cast<size_t>(elements) *
                              read.element_size);
  auto& storage = owned_weights_.back();
  ConvFilterToOihw(read.bytes, out_channels, kernel_h, kernel_w, in_channels,
                   read.element_size, storage.data());
  return nvinfer1::Weights{read.type, storage.data(), elements};
}

// Gives `weights`, FLOAT32 or FLOAT16 weights of a convolution, the type
// `type`, one of the two. Weights of another type, and no weights, stay as
// they are.
void ConvertDiffusionConvWeights(nvinfer1::DataType type,
                                 nvinfer1::Weights* weights) {
  if (weights->values == nullptr || weights->count <= 0 ||
      weights->type == type) {
    return;
  }
  const size_t count = static_cast<size_t>(weights->count);
  if (weights->type == nvinfer1::DataType::kFLOAT &&
      type == nvinfer1::DataType::kHALF) {
    owned_weights_.emplace_back(count * sizeof(uint16_t));
    auto& storage = owned_weights_.back();
    ConvertFloat32ToFp16Bits(static_cast<const float*>(weights->values), count,
                             reinterpret_cast<uint16_t*>(storage.data()));
    weights->type = type;
    weights->values = storage.data();
  } else if (weights->type == nvinfer1::DataType::kHALF &&
             type == nvinfer1::DataType::kFLOAT) {
    owned_weights_.emplace_back(count * sizeof(float));
    auto& storage = owned_weights_.back();
    WidenHalfBitsToFloat32(static_cast<const uint16_t*>(weights->values), count,
                           reinterpret_cast<float*>(storage.data()));
    weights->type = type;
    weights->values = storage.data();
  }
}

// Gives the kernel and the bias of a convolution the type the policy gives
// each (DiffusionConvWeightType): under the diffusion policy one type for
// both, FLOAT16 where convolutions compute in it, else FLOAT32; under every
// other policy the type each is stored in.
void UnifyDiffusionConvWeightTypes(nvinfer1::Weights* kernel,
                                   nvinfer1::Weights* bias) {
  const char* policy = std::getenv(kPartitionPolicyEnv);
  const bool diffusion_policy = IsDiffusionPartitionPolicy(policy);
  const bool fp16_conv =
      UseDiffusionFp16Conv(policy, CurrentDiffusionActivations(),
                           std::getenv(kDiffusionFp16ConvEnv));
  for (nvinfer1::Weights* weights : {kernel, bias}) {
    if (weights->type != nvinfer1::DataType::kFLOAT &&
        weights->type != nvinfer1::DataType::kHALF) {
      continue;
    }
    const ConvWeightType stored = weights->type == nvinfer1::DataType::kHALF
                                      ? ConvWeightType::kFloat16
                                      : ConvWeightType::kFloat32;
    ConvertDiffusionConvWeights(
        DiffusionConvWeightType(diffusion_policy, fp16_conv, stored) ==
                ConvWeightType::kFloat16
            ? nvinfer1::DataType::kHALF
            : nvinfer1::DataType::kFLOAT,
        weights);
  }
}

// The type the result of a convolution `op` returns to: that of the
// activations, or of the output where activations are FLOAT32.
Expected<nvinfer1::DataType> DiffusionConvResultType(const Op& op) {
  if (Fp16ActivationsEnabled()) {
    return ModeFloatType();
  }
  LITERT_ASSIGN_OR_RETURN(auto output_type, op.Outputs()[0].RankedTensorType());
  return ConvertDataType(output_type.ElementType());
}

// TRANSPOSE_CONV as one deconvolution: the kernel [in, out, kernel_h,
// kernel_w] with its taps in place, the strides of the op and no padding.
Expected<void> LowerDiffusionTransposeConv(const Op& op) {
  const std::optional<DiffusionTransposeConvPlan> plan =
      DiffusionTransposeConvPlanOf(op);
  if (!plan.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported TensorRT TRANSPOSE_CONV");
  }
  LITERT_ASSIGN_OR_RETURN(auto* input_nhwc, GetTensor(op.Inputs()[2]));
  LITERT_ASSIGN_OR_RETURN(auto* input_nchw, TransposeNhcwToNchw(input_nhwc));
  const int64_t elements =
      plan->in_channels * plan->out_channels * plan->kernel_h * plan->kernel_w;
  LITERT_ASSIGN_OR_RETURN(const DiffusionFloatFilter read,
                          ReadDiffusionFloatFilter(op.Inputs()[1], elements));
  owned_weights_.emplace_back(static_cast<size_t>(elements) *
                              read.element_size);
  TransposeConvFilterToIohw(read.bytes, plan->out_channels, plan->kernel_h,
                            plan->kernel_w, plan->in_channels,
                            read.element_size, owned_weights_.back().data());
  nvinfer1::Weights kernel_weights{read.type, owned_weights_.back().data(),
                                   elements};
  nvinfer1::Weights bias_weights{};
  const bool has_bias =
      op.Inputs().size() == 4 && op.Inputs()[3].Get() != nullptr;
  if (has_bias) {
    LITERT_ASSIGN_OR_RETURN(bias_weights, MakeWeights(op.Inputs()[3]));
  }
  UnifyDiffusionConvWeightTypes(&kernel_weights, &bias_weights);
  // TensorRT wants the input of a deconvolution in the type of its kernel.
  LITERT_ASSIGN_OR_RETURN(input_nchw,
                          AddCastTensor(input_nchw, kernel_weights.type));
  nvinfer1::Dims kernel_dims{};
  kernel_dims.nbDims = 2;
  kernel_dims.d[0] = plan->kernel_h;
  kernel_dims.d[1] = plan->kernel_w;
  auto* deconv =
      network_->addDeconvolutionNd(*input_nchw, plan->out_channels, kernel_dims,
                                   kernel_weights, bias_weights);
  if (deconv == nullptr || deconv->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add TensorRT deconvolution layer");
  }
  LITERT_RETURN_IF_ERROR(RegisterRefitWeight(
      kernel_weights,
      "deconv_kernel_" + std::to_string(op.Inputs()[1].TensorIndex())));
  if (has_bias) {
    LITERT_RETURN_IF_ERROR(RegisterRefitWeight(
        bias_weights,
        "deconv_bias_" + std::to_string(op.Inputs()[3].TensorIndex())));
  }
  nvinfer1::Dims stride_dims{};
  stride_dims.nbDims = 2;
  stride_dims.d[0] = plan->stride_h;
  stride_dims.d[1] = plan->stride_w;
  deconv->setStrideNd(stride_dims);
  LITERT_ASSIGN_OR_RETURN(const nvinfer1::DataType result_type,
                          DiffusionConvResultType(op));
  LITERT_ASSIGN_OR_RETURN(auto* output_nchw,
                          AddCastTensor(deconv->getOutput(0), result_type));
  LITERT_ASSIGN_OR_RETURN(auto* output_nhwc, TransposeNchwToNhwc(output_nchw));
  return SetOutputTensor(op.Outputs()[0], output_nhwc);
}

// DEPTHWISE_CONV_2D over an input of one channel as the convolution of that
// channel into the output channels: the kernel [out, 1, kernel_h, kernel_w]
// and the strides, dilations and padding of the op.
Expected<void> LowerDiffusionDepthwiseConv2d(const Op& op) {
  const std::optional<DiffusionDepthwiseConvPlan> plan =
      DiffusionDepthwiseConvPlanOf(op);
  if (!plan.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported TensorRT DEPTHWISE_CONV_2D");
  }
  LITERT_ASSIGN_OR_RETURN(auto* input_nhwc, GetTensor(op.Inputs()[0]));
  LITERT_ASSIGN_OR_RETURN(auto* input_nchw, TransposeNhcwToNchw(input_nhwc));
  const int64_t elements = plan->out_channels * plan->kernel_h * plan->kernel_w;
  LITERT_ASSIGN_OR_RETURN(const DiffusionFloatFilter read,
                          ReadDiffusionFloatFilter(op.Inputs()[1], elements));
  owned_weights_.emplace_back(static_cast<size_t>(elements) *
                              read.element_size);
  DepthwiseFilterToOihw(read.bytes, plan->kernel_h, plan->kernel_w,
                        plan->out_channels, read.element_size,
                        owned_weights_.back().data());
  nvinfer1::Weights kernel_weights{read.type, owned_weights_.back().data(),
                                   elements};
  nvinfer1::Weights bias_weights{};
  const bool has_bias =
      op.Inputs().size() == 3 && op.Inputs()[2].Get() != nullptr;
  if (has_bias) {
    LITERT_ASSIGN_OR_RETURN(bias_weights, MakeWeights(op.Inputs()[2]));
  }
  UnifyDiffusionConvWeightTypes(&kernel_weights, &bias_weights);
  // TensorRT wants the input of a convolution in the type of its kernel.
  LITERT_ASSIGN_OR_RETURN(input_nchw,
                          AddCastTensor(input_nchw, kernel_weights.type));
  nvinfer1::Dims kernel_dims{};
  kernel_dims.nbDims = 2;
  kernel_dims.d[0] = plan->kernel_h;
  kernel_dims.d[1] = plan->kernel_w;
  auto* conv =
      network_->addConvolutionNd(*input_nchw, plan->out_channels, kernel_dims,
                                 kernel_weights, bias_weights);
  if (conv == nullptr || conv->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the convolution of a DEPTHWISE_CONV_2D");
  }
  LITERT_RETURN_IF_ERROR(RegisterRefitWeight(
      kernel_weights,
      "dwconv_kernel_" + std::to_string(op.Inputs()[1].TensorIndex())));
  if (has_bias) {
    LITERT_RETURN_IF_ERROR(RegisterRefitWeight(
        bias_weights,
        "dwconv_bias_" + std::to_string(op.Inputs()[2].TensorIndex())));
  }
  const LiteRtCompilerContext* ctx = op.ctx();
  int32_t stride_w = 1;
  int32_t stride_h = 1;
  int32_t dilation_w = 1;
  int32_t dilation_h = 1;
  uint32_t padding = litert::kPaddingSame;
  uint32_t activation = litert::kActivationFunctionTypeNone;
  LITERT_RETURN_IF_ERROR(
      ctx->get_depthwise_conv_2d_stride_w_option(op.Get(), &stride_w));
  LITERT_RETURN_IF_ERROR(
      ctx->get_depthwise_conv_2d_stride_h_option(op.Get(), &stride_h));
  LITERT_RETURN_IF_ERROR(
      ctx->get_depthwise_conv_2d_dilation_w_option(op.Get(), &dilation_w));
  LITERT_RETURN_IF_ERROR(
      ctx->get_depthwise_conv_2d_dilation_h_option(op.Get(), &dilation_h));
  LITERT_RETURN_IF_ERROR(
      ctx->get_depthwise_conv_2d_padding_option(op.Get(), &padding));
  LITERT_RETURN_IF_ERROR(ctx->get_depthwise_conv_2d_fused_activation_option(
      op.Get(), &activation));
  nvinfer1::Dims stride_dims{};
  stride_dims.nbDims = 2;
  stride_dims.d[0] = stride_h;
  stride_dims.d[1] = stride_w;
  conv->setStrideNd(stride_dims);
  nvinfer1::Dims dilation_dims{};
  dilation_dims.nbDims = 2;
  dilation_dims.d[0] = dilation_h;
  dilation_dims.d[1] = dilation_w;
  conv->setDilationNd(dilation_dims);
  if (padding == litert::kPaddingSame) {
    conv->setPaddingMode(nvinfer1::PaddingMode::kSAME_UPPER);
  }
  LITERT_ASSIGN_OR_RETURN(auto* conv_output,
                          AddFusedActivation(conv->getOutput(0), activation));
  LITERT_ASSIGN_OR_RETURN(const nvinfer1::DataType result_type,
                          DiffusionConvResultType(op));
  LITERT_ASSIGN_OR_RETURN(conv_output, AddCastTensor(conv_output, result_type));
  LITERT_ASSIGN_OR_RETURN(auto* output_nhwc, TransposeNchwToNhwc(conv_output));
  return SetOutputTensor(op.Outputs()[0], output_nhwc);
}
