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
// includes this file inside the class: the tensor ops of the "diffusion"
// partition policy (diffusion_tensor_ops.h),
//   FLOOR, CEIL      -> a unary layer
//   LEAKY_RELU       -> max(x, alpha * x) of two elementwise layers
//   PAD              -> a concatenation with zero constants
//   STRIDED_SLICE    -> a slice layer
//   REVERSE_V2       -> a gather of the reversed positions of each axis
//   AVERAGE_POOL_2D  -> a reshape and a mean over the two axes of a window
// An op is taken when the rule of the header accepts the facts gathered here,
// and its lowering builds what the plan of the rule says, so what is taken
// builds. The lowerings read their input with GetTensor and give their result
// with SetOutputTensor: they take no part in FP16 islands or NCHW twins, whose
// values they read as the NHWC tensors those stand for.

public:
// What the rules of the diffusion policy need to know of `tensor`.
static DiffusionOpTensor DescribeDiffusionOpTensor(const Tensor& tensor) {
  DiffusionOpTensor described;
  described.runtime = !tensor.HasWeights();
  described.float32_unquantized =
      tensor.ElementType() == litert::ElementType::Float32 &&
      tensor.QTypeId() == kLiteRtQuantizationNone;
  DescribeStaticShape(tensor, &described.is_static, &described.dims);
  return described;
}

// The values of `tensor` when it is an INT32 constant.
static std::optional<std::vector<int32_t>> DiffusionInt32ConstantOf(
    const Tensor& tensor) {
  if (!tensor.HasWeights() ||
      tensor.ElementType() != litert::ElementType::Int32) {
    return std::nullopt;
  }
  auto values = ReadInt32Constant(tensor);
  if (!values.HasValue()) {
    return std::nullopt;
  }
  return std::move(*values);
}

// The values of `tensor` when it is an INT32 constant of one dimension.
static std::optional<std::vector<int32_t>> DiffusionInt32VectorOf(
    const Tensor& tensor) {
  bool is_static = false;
  std::vector<int64_t> dims;
  DescribeStaticShape(tensor, &is_static, &dims);
  if (!is_static || dims.size() != 1) {
    return std::nullopt;
  }
  return DiffusionInt32ConstantOf(tensor);
}

// FLOOR or CEIL `op`, taken under the diffusion policy
// (AcceptsDiffusionRounding).
static bool IsDiffusionRounding(const Op& op) {
  if (!DiffusionPolicyRequested() || op.Inputs().size() != 1 ||
      op.Outputs().size() != 1) {
    return false;
  }
  return AcceptsDiffusionRounding(/*diffusion_policy=*/true,
                                  DescribeDiffusionOpTensor(op.Inputs()[0]),
                                  DescribeDiffusionOpTensor(op.Outputs()[0]));
}

// The alpha of LEAKY_RELU `op` when the diffusion policy takes it
// (AcceptsDiffusionLeakyRelu).
static std::optional<float> DiffusionLeakyReluAlphaOf(const Op& op) {
  if (!DiffusionPolicyRequested() || op.Inputs().size() != 1 ||
      op.Outputs().size() != 1) {
    return std::nullopt;
  }
  float alpha = 0.0f;
  if (op.ctx()->get_leaky_relu_alpha_option(op.Get(), &alpha) !=
          kLiteRtStatusOk ||
      !AcceptsDiffusionLeakyRelu(
          /*diffusion_policy=*/true, DescribeDiffusionOpTensor(op.Inputs()[0]),
          DescribeDiffusionOpTensor(op.Outputs()[0]), alpha)) {
    return std::nullopt;
  }
  return alpha;
}

// The plan of PAD `op` when the diffusion policy takes it (PlanDiffusionPad).
static std::optional<DiffusionPadPlan> DiffusionPadPlanOf(const Op& op) {
  if (!DiffusionPolicyRequested() || op.Inputs().size() != 2 ||
      op.Outputs().size() != 1) {
    return std::nullopt;
  }
  DiffusionPadFacts facts;
  facts.input = DescribeDiffusionOpTensor(op.Inputs()[0]);
  facts.output = DescribeDiffusionOpTensor(op.Outputs()[0]);
  const Tensor paddings = op.Inputs()[1];
  if (auto values = DiffusionInt32ConstantOf(paddings); values.has_value()) {
    bool is_static = false;
    DescribeStaticShape(paddings, &is_static, &facts.paddings_dims);
    facts.paddings_constant_int32 = is_static;
    facts.paddings = std::move(*values);
  }
  return PlanDiffusionPad(/*diffusion_policy=*/true, facts);
}

// The plan of STRIDED_SLICE `op` when the diffusion policy takes it
// (PlanDiffusionStridedSlice).
static std::optional<DiffusionStridedSlicePlan> DiffusionStridedSlicePlanOf(
    const Op& op) {
  if (!DiffusionPolicyRequested() || op.Inputs().size() != 4 ||
      op.Outputs().size() != 1) {
    return std::nullopt;
  }
  DiffusionStridedSliceFacts facts;
  facts.input = DescribeDiffusionOpTensor(op.Inputs()[0]);
  facts.output = DescribeDiffusionOpTensor(op.Outputs()[0]);
  auto begin = DiffusionInt32VectorOf(op.Inputs()[1]);
  auto end = DiffusionInt32VectorOf(op.Inputs()[2]);
  auto strides = DiffusionInt32VectorOf(op.Inputs()[3]);
  if (begin.has_value() && end.has_value() && strides.has_value()) {
    facts.indices_constant_int32 = true;
    facts.begin = std::move(*begin);
    facts.end = std::move(*end);
    facts.strides = std::move(*strides);
  }
  const LiteRtCompilerContext* ctx = op.ctx();
  facts.options_read =
      ctx->get_strided_slice_begin_mask_option(op.Get(), &facts.begin_mask) ==
          kLiteRtStatusOk &&
      ctx->get_strided_slice_end_mask_option(op.Get(), &facts.end_mask) ==
          kLiteRtStatusOk &&
      ctx->get_strided_slice_ellipsis_mask_option(
          op.Get(), &facts.ellipsis_mask) == kLiteRtStatusOk &&
      ctx->get_strided_slice_new_axis_mask_option(
          op.Get(), &facts.new_axis_mask) == kLiteRtStatusOk &&
      ctx->get_strided_slice_shrink_axis_mask_option(
          op.Get(), &facts.shrink_axis_mask) == kLiteRtStatusOk &&
      ctx->get_strided_slice_offset_option(op.Get(), &facts.offset) ==
          kLiteRtStatusOk;
  return PlanDiffusionStridedSlice(/*diffusion_policy=*/true, facts);
}

// The plan of REVERSE_V2 `op` when the diffusion policy takes it
// (PlanDiffusionReverse).
static std::optional<DiffusionReversePlan> DiffusionReversePlanOf(
    const Op& op) {
  if (!DiffusionPolicyRequested() || op.Inputs().size() != 2 ||
      op.Outputs().size() != 1) {
    return std::nullopt;
  }
  DiffusionReverseFacts facts;
  facts.input = DescribeDiffusionOpTensor(op.Inputs()[0]);
  facts.output = DescribeDiffusionOpTensor(op.Outputs()[0]);
  if (auto axes = DiffusionInt32VectorOf(op.Inputs()[1]); axes.has_value()) {
    facts.axes_constant_int32 = true;
    facts.axes = std::move(*axes);
  }
  return PlanDiffusionReverse(/*diffusion_policy=*/true, facts);
}

// The plan of AVERAGE_POOL_2D `op` when the diffusion policy takes it
// (PlanDiffusionAveragePool).
static std::optional<DiffusionAveragePoolPlan> DiffusionAveragePoolPlanOf(
    const Op& op) {
  if (!DiffusionPolicyRequested() || op.Inputs().size() != 1 ||
      op.Outputs().size() != 1) {
    return std::nullopt;
  }
  DiffusionAveragePoolFacts facts;
  facts.input = DescribeDiffusionOpTensor(op.Inputs()[0]);
  facts.output = DescribeDiffusionOpTensor(op.Outputs()[0]);
  const LiteRtCompilerContext* ctx = op.ctx();
  uint32_t padding = litert::kPaddingSame;
  uint32_t activation = litert::kActivationFunctionTypeNone;
  facts.options_read =
      ctx->get_average_pool_2d_padding_option(op.Get(), &padding) ==
          kLiteRtStatusOk &&
      ctx->get_average_pool_2d_stride_h_option(op.Get(), &facts.stride_h) ==
          kLiteRtStatusOk &&
      ctx->get_average_pool_2d_stride_w_option(op.Get(), &facts.stride_w) ==
          kLiteRtStatusOk &&
      ctx->get_average_pool_2d_filter_height_option(
          op.Get(), &facts.filter_h) == kLiteRtStatusOk &&
      ctx->get_average_pool_2d_filter_width_option(op.Get(), &facts.filter_w) ==
          kLiteRtStatusOk &&
      ctx->get_average_pool_2d_fused_activation_option(op.Get(), &activation) ==
          kLiteRtStatusOk;
  facts.padding_valid = padding == litert::kPaddingValid;
  facts.activation_supported = IsSupportedFusedActivation(activation);
  return PlanDiffusionAveragePool(/*diffusion_policy=*/true, facts);
}

// Whether the builder takes `op`, one of the tensor ops listed at the top of
// this file: only under the diffusion policy, and only in the form its rule
// accepts.
static bool IsDiffusionTensorOpSupported(const Op& op) {
  switch (op.Code()) {
    case kLiteRtOpCodeTflFloor:
    case kLiteRtOpCodeTflCeil:
      return IsDiffusionRounding(op);
    case kLiteRtOpCodeTflLeakyRelu:
      return DiffusionLeakyReluAlphaOf(op).has_value();
    case kLiteRtOpCodeTflPad:
      return DiffusionPadPlanOf(op).has_value();
    case kLiteRtOpCodeTflStridedSlice:
      return DiffusionStridedSlicePlanOf(op).has_value();
    case kLiteRtOpCodeTflReverseV2:
      return DiffusionReversePlanOf(op).has_value();
    case kLiteRtOpCodeTflAveragePool2d:
      return DiffusionAveragePoolPlanOf(op).has_value();
    default:
      return false;
  }
}

private:
// Lowers `op`, one that IsDiffusionTensorOpSupported takes.
Expected<void> LowerDiffusionTensorOp(const Op& op) {
  switch (op.Code()) {
    case kLiteRtOpCodeTflFloor:
    case kLiteRtOpCodeTflCeil:
      return LowerDiffusionRounding(op);
    case kLiteRtOpCodeTflLeakyRelu:
      return LowerDiffusionLeakyRelu(op);
    case kLiteRtOpCodeTflPad:
      return LowerDiffusionPad(op);
    case kLiteRtOpCodeTflStridedSlice:
      return LowerDiffusionStridedSlice(op);
    case kLiteRtOpCodeTflReverseV2:
      return LowerDiffusionReverse(op);
    case kLiteRtOpCodeTflAveragePool2d:
      return LowerDiffusionAveragePool(op);
    default:
      return Error(kLiteRtStatusErrorUnsupported,
                   "Not a tensor op of the diffusion policy");
  }
}

// The value `value` again, as a tensor of its own: for an op that changes
// nothing, whose result may be an output of the engine.
Expected<nvinfer1::ITensor*> DiffusionIdentity(nvinfer1::ITensor* value) {
  auto* layer = network_->addIdentity(*value);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add TensorRT identity layer");
  }
  return layer->getOutput(0);
}

// FLOOR or CEIL, in FLOAT32: a 16-bit activation type holds whole numbers only
// up to its precision.
Expected<void> LowerDiffusionRounding(const Op& op) {
  if (!IsDiffusionRounding(op)) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported TensorRT FLOOR or CEIL");
  }
  LITERT_ASSIGN_OR_RETURN(auto* value, GetTensor(op.Inputs()[0]));
  LITERT_ASSIGN_OR_RETURN(value,
                          AddCastTensor(value, nvinfer1::DataType::kFLOAT));
  auto* layer =
      network_->addUnary(*value, op.Code() == kLiteRtOpCodeTflFloor
                                     ? nvinfer1::UnaryOperation::kFLOOR
                                     : nvinfer1::UnaryOperation::kCEIL);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add TensorRT rounding layer");
  }
  return SetOutputTensor(op.Outputs()[0], layer->getOutput(0));
}

// LEAKY_RELU as max(x, alpha * x), alpha being in [0, 1].
Expected<void> LowerDiffusionLeakyRelu(const Op& op) {
  const std::optional<float> alpha = DiffusionLeakyReluAlphaOf(op);
  if (!alpha.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported TensorRT LEAKY_RELU");
  }
  LITERT_ASSIGN_OR_RETURN(auto* value, GetTensor(op.Inputs()[0]));
  nvinfer1::Dims ones{};
  ones.nbDims = value->getDimensions().nbDims;
  for (int i = 0; i < ones.nbDims; ++i) {
    ones.d[i] = 1;
  }
  LITERT_ASSIGN_OR_RETURN(
      auto* alpha_tensor,
      AddFloatConstant(
          absl::MakeConstSpan(&*alpha, 1), ones,
          "leaky_relu_alpha_" + std::to_string(op.Outputs()[0].TensorIndex()),
          value->getType()));
  auto* scaled = network_->addElementWise(
      *value, *alpha_tensor, nvinfer1::ElementWiseOperation::kPROD);
  if (scaled == nullptr || scaled->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the product of a LEAKY_RELU");
  }
  auto* layer = network_->addElementWise(*value, *scaled->getOutput(0),
                                         nvinfer1::ElementWiseOperation::kMAX);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the maximum of a LEAKY_RELU");
  }
  return SetOutputTensor(op.Outputs()[0], layer->getOutput(0));
}

// PAD: along each padded axis, zeros of the paddings before and after the
// values.
Expected<void> LowerDiffusionPad(const Op& op) {
  const std::optional<DiffusionPadPlan> plan = DiffusionPadPlanOf(op);
  if (!plan.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported, "Unsupported TensorRT PAD");
  }
  LITERT_ASSIGN_OR_RETURN(auto* value, GetTensor(op.Inputs()[0]));
  nvinfer1::ITensor* const input = value;
  const std::string suffix =
      "_" + std::to_string(op.Outputs()[0].TensorIndex()) + "_";
  for (size_t axis = 0; axis < plan->before.size(); ++axis) {
    if (plan->before[axis] == 0 && plan->after[axis] == 0) {
      continue;
    }
    std::vector<nvinfer1::ITensor*> parts;
    nvinfer1::Dims zeros_dims = value->getDimensions();
    if (plan->before[axis] > 0) {
      zeros_dims.d[axis] = plan->before[axis];
      LITERT_ASSIGN_OR_RETURN(
          auto* zeros,
          AddZeroFloatTensor(zeros_dims, value->getType(),
                             "pad_before" + suffix + std::to_string(axis)));
      parts.push_back(zeros);
    }
    parts.push_back(value);
    if (plan->after[axis] > 0) {
      zeros_dims.d[axis] = plan->after[axis];
      LITERT_ASSIGN_OR_RETURN(
          auto* zeros,
          AddZeroFloatTensor(zeros_dims, value->getType(),
                             "pad_after" + suffix + std::to_string(axis)));
      parts.push_back(zeros);
    }
    LITERT_ASSIGN_OR_RETURN(
        value, ConcatTensors(std::move(parts), static_cast<int>(axis),
                             "the zeros and the values of a PAD"));
  }
  if (value == input) {
    LITERT_ASSIGN_OR_RETURN(value, DiffusionIdentity(value));
  }
  return SetOutputTensor(op.Outputs()[0], value);
}

Expected<void> LowerDiffusionStridedSlice(const Op& op) {
  const std::optional<DiffusionStridedSlicePlan> plan =
      DiffusionStridedSlicePlanOf(op);
  if (!plan.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported TensorRT STRIDED_SLICE");
  }
  LITERT_ASSIGN_OR_RETURN(auto* value, GetTensor(op.Inputs()[0]));
  nvinfer1::Dims start{};
  nvinfer1::Dims size{};
  nvinfer1::Dims stride{};
  start.nbDims = size.nbDims = stride.nbDims =
      static_cast<int32_t>(plan->start.size());
  for (size_t axis = 0; axis < plan->start.size(); ++axis) {
    start.d[axis] = plan->start[axis];
    size.d[axis] = plan->size[axis];
    stride.d[axis] = plan->stride[axis];
  }
  auto* layer = network_->addSlice(*value, start, size, stride);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add TensorRT strided slice layer");
  }
  return SetOutputTensor(op.Outputs()[0], layer->getOutput(0));
}

// REVERSE_V2: along each reversed axis, the elements at the positions from the
// last to the first.
Expected<void> LowerDiffusionReverse(const Op& op) {
  const std::optional<DiffusionReversePlan> plan = DiffusionReversePlanOf(op);
  if (!plan.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported TensorRT REVERSE_V2");
  }
  LITERT_ASSIGN_OR_RETURN(auto* value, GetTensor(op.Inputs()[0]));
  nvinfer1::ITensor* const input = value;
  const std::string suffix =
      "_" + std::to_string(op.Outputs()[0].TensorIndex()) + "_";
  for (const int32_t axis : plan->axes) {
    const std::vector<int32_t> positions =
        DiffusionReversedPositions(value->getDimensions().d[axis]);
    nvinfer1::Dims positions_dims{};
    positions_dims.nbDims = 1;
    positions_dims.d[0] = static_cast<int32_t>(positions.size());
    LITERT_ASSIGN_OR_RETURN(
        auto* positions_tensor,
        AddInt32Constant(positions, positions_dims,
                         "reverse_positions" + suffix + std::to_string(axis),
                         /*refittable=*/false));
    auto* layer = network_->addGather(*value, *positions_tensor, axis);
    if (layer == nullptr || layer->getOutput(0) == nullptr) {
      return Error(kLiteRtStatusErrorCompilation,
                   "Failed to add the gather of a REVERSE_V2");
    }
    value = layer->getOutput(0);
  }
  if (value == input) {
    LITERT_ASSIGN_OR_RETURN(value, DiffusionIdentity(value));
  }
  return SetOutputTensor(op.Outputs()[0], value);
}

// AVERAGE_POOL_2D over windows that tile the input: [N, H, W, C] as
// [N, H / window_h, window_h, W / window_w, window_w, C], and the mean over
// the two axes of a window. As for MEAN, the sum is taken in FLOAT32.
Expected<void> LowerDiffusionAveragePool(const Op& op) {
  const std::optional<DiffusionAveragePoolPlan> plan =
      DiffusionAveragePoolPlanOf(op);
  if (!plan.has_value()) {
    return Error(kLiteRtStatusErrorUnsupported,
                 "Unsupported TensorRT AVERAGE_POOL_2D");
  }
  LITERT_ASSIGN_OR_RETURN(auto* value, GetTensor(op.Inputs()[0]));
  LITERT_ASSIGN_OR_RETURN(value,
                          AddCastTensor(value, nvinfer1::DataType::kFLOAT));
  const nvinfer1::Dims dims = value->getDimensions();
  nvinfer1::Dims windows{};
  windows.nbDims = 6;
  windows.d[0] = dims.d[0];
  windows.d[1] = plan->output_h;
  windows.d[2] = plan->window_h;
  windows.d[3] = plan->output_w;
  windows.d[4] = plan->window_w;
  windows.d[5] = dims.d[3];
  LITERT_ASSIGN_OR_RETURN(auto* reshaped, ReshapeTensor(value, windows));
  auto* layer =
      network_->addReduce(*reshaped, nvinfer1::ReduceOperation::kAVG,
                          (1U << 2) | (1U << 4), /*keepDimensions=*/false);
  if (layer == nullptr || layer->getOutput(0) == nullptr) {
    return Error(kLiteRtStatusErrorCompilation,
                 "Failed to add the mean of an AVERAGE_POOL_2D");
  }
  uint32_t activation = litert::kActivationFunctionTypeNone;
  LITERT_RETURN_IF_ERROR(op.ctx()->get_average_pool_2d_fused_activation_option(
      op.Get(), &activation));
  LITERT_ASSIGN_OR_RETURN(auto* out,
                          AddFusedActivation(layer->getOutput(0), activation));
  return SetOutputTensor(op.Outputs()[0], out);
}
