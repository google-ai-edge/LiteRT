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

#include "litert/vendors/amd/tests/host/fake_host.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <set>

namespace fake {
namespace {

LiteRtStatus Ok() { return kLiteRtStatusOk; }

// Requirements objects handed to the vendor library live until process exit.
std::vector<std::unique_ptr<LiteRtTensorBufferRequirementsT>>&
RequirementsArena() {
  static std::vector<std::unique_ptr<LiteRtTensorBufferRequirementsT>> arena;
  return arena;
}

LiteRtStatus MakeRequirements(int n, const LiteRtTensorBufferType* types,
                              size_t size, size_t alignment,
                              LiteRtTensorBufferRequirements* out) {
  if (!types || !out || n < 1) return kLiteRtStatusErrorInvalidArgument;
  auto req = std::make_unique<LiteRtTensorBufferRequirementsT>();
  req->types.assign(types, types + n);
  req->size = size;
  req->alignment = alignment;
  *out = req.get();
  static std::mutex mu;  // Dispatch may be driven from several threads
  std::lock_guard<std::mutex> lock(mu);
  RequirementsArena().push_back(std::move(req));
  return Ok();
}

// ---- Runtime context (Dispatch side) ----

LiteRtStatus CreateRequirements(int n, const LiteRtTensorBufferType* types,
                                size_t size, int, const uint32_t*,
                                LiteRtTensorBufferRequirements* out) {
  return MakeRequirements(n, types, size, 1, out);
}

LiteRtStatus CreateRequirementsWithAlignment(
    int n, const LiteRtTensorBufferType* types, size_t size, int,
    const uint32_t*, size_t alignment, LiteRtTensorBufferRequirements* out) {
  return MakeRequirements(n, types, size, alignment, out);
}

LiteRtStatus GetBufferType(LiteRtTensorBuffer b, LiteRtTensorBufferType* type) {
  if (!b || !type) return kLiteRtStatusErrorInvalidArgument;
  *type = b->type;
  return Ok();
}

LiteRtStatus GetPackedSize(LiteRtTensorBuffer b, size_t* size) {
  if (!b || !size) return kLiteRtStatusErrorInvalidArgument;
  *size = b->data.size();
  return Ok();
}

LiteRtStatus LockBuffer(LiteRtTensorBuffer b, void** addr,
                        LiteRtTensorBufferLockMode) {
  if (!b || !addr) return kLiteRtStatusErrorInvalidArgument;
  b->max_lock_depth = std::max(b->max_lock_depth, ++b->lock_depth);
  *addr = b->data.data();
  return Ok();
}

LiteRtStatus GetSize(LiteRtTensorBuffer b, size_t* size) {
  if (!b || !size) return kLiteRtStatusErrorInvalidArgument;
  *size = b->data.size();
  return Ok();
}

LiteRtStatus GetOffset(LiteRtTensorBuffer b, size_t* offset) {
  if (!b || !offset) return kLiteRtStatusErrorInvalidArgument;
  *offset = 0;
  return Ok();
}

LiteRtStatus GetCustomHandle(LiteRtTensorBuffer b, HwMemoryHandle* handle) {
  if (!b || !handle || b->type < kLiteRtTensorBufferTypeUserCustomBuffer ||
      b->type > kLiteRtTensorBufferTypeUserCustomBufferEnd) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *handle = b->data.data();
  return Ok();
}

LiteRtStatus UnlockBuffer(LiteRtTensorBuffer b) {
  if (!b || b->lock_depth == 0) return kLiteRtStatusErrorInvalidArgument;
  --b->lock_depth;
  return Ok();
}

LiteRtStatus GetOpaqueOptions(LiteRtOptions options,
                              LiteRtOpaqueOptions* head) {
  if (!options || !head) return kLiteRtStatusErrorInvalidArgument;
  static thread_local LiteRtOpaqueOptionsT node;
  node.id = "amd_options";
  node.payload = options->amd_options_toml;
  *head = options->amd_options_toml.empty() ? nullptr : &node;
  return Ok();
}

LiteRtStatus FindOpaqueOptionsData(LiteRtOpaqueOptions head, const char* id,
                                   void** payload) {
  if (!head || !id || !payload) return kLiteRtStatusErrorInvalidArgument;
  if (head->id != id) return kLiteRtStatusErrorNotFound;
  *payload = const_cast<char*>(head->payload.c_str());
  return Ok();
}

// ---- Compiler context (plugin side) ----

LiteRtStatus NumModelSubgraphs(LiteRtModel m, LiteRtParamIndex* n) {
  *n = m->subgraphs.size();
  return Ok();
}
LiteRtStatus ModelSubgraph(LiteRtModel m, LiteRtParamIndex i,
                           LiteRtSubgraph* g) {
  if (i >= m->subgraphs.size()) return kLiteRtStatusErrorIndexOOB;
  *g = m->subgraphs[i].get();
  return Ok();
}
LiteRtStatus NumSubgraphOps(LiteRtSubgraph g, LiteRtParamIndex* n) {
  *n = g->ops.size();
  return Ok();
}
LiteRtStatus SubgraphOp(LiteRtSubgraph g, LiteRtParamIndex i, LiteRtOp* op) {
  if (i >= g->ops.size()) return kLiteRtStatusErrorIndexOOB;
  *op = g->ops[i].get();
  return Ok();
}
LiteRtStatus NumSubgraphInputs(LiteRtSubgraph g, LiteRtParamIndex* n) {
  *n = g->inputs.size();
  return Ok();
}
LiteRtStatus SubgraphInput(LiteRtSubgraph g, LiteRtParamIndex i,
                           LiteRtTensor* t) {
  if (i >= g->inputs.size()) return kLiteRtStatusErrorIndexOOB;
  *t = g->inputs[i];
  return Ok();
}
LiteRtStatus NumSubgraphOutputs(LiteRtSubgraph g, LiteRtParamIndex* n) {
  *n = g->outputs.size();
  return Ok();
}
LiteRtStatus SubgraphOutput(LiteRtSubgraph g, LiteRtParamIndex i,
                            LiteRtTensor* t) {
  if (i >= g->outputs.size()) return kLiteRtStatusErrorIndexOOB;
  *t = g->outputs[i];
  return Ok();
}
LiteRtStatus OpCode(LiteRtOp op, LiteRtOpCode* code) {
  *code = op->code;
  return Ok();
}
LiteRtStatus NumOpInputs(LiteRtOp op, LiteRtParamIndex* n) {
  *n = op->inputs.size();
  return Ok();
}
LiteRtStatus OpInput(LiteRtOp op, LiteRtParamIndex i, LiteRtTensor* t) {
  if (i >= op->inputs.size()) return kLiteRtStatusErrorIndexOOB;
  *t = op->inputs[i];
  return Ok();
}
LiteRtStatus NumOpOutputs(LiteRtOp op, LiteRtParamIndex* n) {
  *n = op->outputs.size();
  return Ok();
}
LiteRtStatus OpOutput(LiteRtOp op, LiteRtParamIndex i, LiteRtTensor* t) {
  if (i >= op->outputs.size()) return kLiteRtStatusErrorIndexOOB;
  *t = op->outputs[i];
  return Ok();
}
LiteRtStatus TensorTypeId(LiteRtTensor, LiteRtTensorTypeId* id) {
  *id = kLiteRtRankedTensorType;
  return Ok();
}
LiteRtStatus RankedTensorType(LiteRtTensor t, LiteRtRankedTensorType* type) {
  *type = t->type;
  return Ok();
}
// Weights are addressed through their tensor; the fake never hands out separate
// objects.
LiteRtStatus TensorWeights(LiteRtTensor t, LiteRtWeights* w) {
  *w = reinterpret_cast<LiteRtWeights>(t);
  return Ok();
}
LiteRtStatus WeightsBytes(LiteRtWeights w, const void** addr, size_t* size) {
  const auto* t = reinterpret_cast<const LiteRtTensorT*>(w);
  *addr = t->weights.empty() ? nullptr : t->weights.data();
  *size = t->weights.size();
  return Ok();
}
LiteRtStatus QuantizationTypeId(LiteRtTensor t, LiteRtQuantizationTypeId* id) {
  *id = t->quantization;
  return Ok();
}
LiteRtStatus PerTensorQuantization(LiteRtTensor t,
                                   LiteRtQuantizationPerTensor* q) {
  if (t->quantization != kLiteRtQuantizationPerTensor || t->scales.empty())
    return kLiteRtStatusErrorInvalidArgument;
  q->scale = t->scales[0];
  q->zero_point = t->zero_points.empty() ? 0 : t->zero_points[0];
  return Ok();
}
LiteRtStatus PerChannelQuantization(LiteRtTensor t,
                                    LiteRtQuantizationPerChannel* q) {
  if (t->quantization != kLiteRtQuantizationPerChannel)
    return kLiteRtStatusErrorInvalidArgument;
  q->quantized_dimension = t->quantized_dimension;
  q->num_channels = t->scales.size();
  q->scales = t->scales.data();
  q->zero_points = t->zero_points.data();
  return Ok();
}
LiteRtStatus BlockWiseQuantization(LiteRtTensor t,
                                   LiteRtQuantizationBlockWise* q) {
  if (t->quantization != kLiteRtQuantizationBlockWise)
    return kLiteRtStatusErrorInvalidArgument;
  q->scales = t->block_scales;
  q->zero_points = t->block_zero_points;
  q->block_size = t->block_size;
  return Ok();
}
LiteRtStatus PushOp(LiteRtOpList list, LiteRtOp op, LiteRtParamIndex) {
  list->ops.push_back(op);
  return Ok();
}
LiteRtStatus FusedActivation(LiteRtOp op, uint32_t* act) {
  *act = op->options.fused_activation;
  return Ok();
}
LiteRtStatus Padding(LiteRtOp op, uint32_t* v) {
  *v = op->options.padding;
  return Ok();
}
LiteRtStatus StrideW(LiteRtOp op, int32_t* v) {
  *v = op->options.stride_w;
  return Ok();
}
LiteRtStatus StrideH(LiteRtOp op, int32_t* v) {
  *v = op->options.stride_h;
  return Ok();
}
LiteRtStatus DilationW(LiteRtOp op, int32_t* v) {
  *v = op->options.dilation_w;
  return Ok();
}
LiteRtStatus DilationH(LiteRtOp op, int32_t* v) {
  *v = op->options.dilation_h;
  return Ok();
}
LiteRtStatus FilterW(LiteRtOp op, int32_t* v) {
  *v = op->options.filter_w;
  return Ok();
}
LiteRtStatus FilterH(LiteRtOp op, int32_t* v) {
  *v = op->options.filter_h;
  return Ok();
}
LiteRtStatus DepthMultiplier(LiteRtOp op, int32_t* v) {
  *v = op->options.depth_multiplier;
  return Ok();
}
LiteRtStatus Axis(LiteRtOp op, int32_t* v) {
  *v = op->options.axis;
  return Ok();
}
LiteRtStatus WeightsFormat(LiteRtOp op, uint32_t* v) {
  *v = op->options.weights_format;
  return Ok();
}
LiteRtStatus KeepDims(LiteRtOp op, bool* v) {
  *v = op->options.keep_dims;
  return Ok();
}
LiteRtStatus PackValuesCount(LiteRtOp op, int32_t* v) {
  *v = static_cast<int32_t>(op->inputs.size());
  return Ok();
}
LiteRtStatus Beta(LiteRtOp op, float* v) {
  *v = op->options.beta;
  return Ok();
}
LiteRtStatus AdjX(LiteRtOp op, bool* v) {
  *v = op->options.adj_x;
  return Ok();
}
LiteRtStatus AdjY(LiteRtOp op, bool* v) {
  *v = op->options.adj_y;
  return Ok();
}
LiteRtStatus Alpha(LiteRtOp op, float* v) {
  *v = op->options.alpha;
  return Ok();
}
LiteRtStatus Num(LiteRtOp op, int32_t* v) {
  *v = op->options.num ? op->options.num
                       : static_cast<int32_t>(op->outputs.size());
  return Ok();
}
LiteRtStatus BatchDims(LiteRtOp op, int32_t* v) {
  *v = op->options.batch_dims;
  return Ok();
}
LiteRtStatus BeginMask(LiteRtOp op, int32_t* v) {
  *v = op->options.begin_mask;
  return Ok();
}
LiteRtStatus EndMask(LiteRtOp op, int32_t* v) {
  *v = op->options.end_mask;
  return Ok();
}
LiteRtStatus ShrinkAxisMask(LiteRtOp op, int32_t* v) {
  *v = op->options.shrink_axis_mask;
  return Ok();
}
LiteRtStatus EllipsisMask(LiteRtOp op, int32_t* v) {
  *v = op->options.ellipsis_mask;
  return Ok();
}
LiteRtStatus NewAxisMask(LiteRtOp op, int32_t* v) {
  *v = op->options.new_axis_mask;
  return Ok();
}
LiteRtStatus Offset(LiteRtOp op, bool* v) {
  *v = op->options.offset;
  return Ok();
}
LiteRtStatus Exclusive(LiteRtOp op, bool* v) {
  *v = op->options.exclusive;
  return Ok();
}
LiteRtStatus Reverse(LiteRtOp op, bool* v) {
  *v = op->options.reverse;
  return Ok();
}
LiteRtStatus Approximate(LiteRtOp op, bool* v) {
  *v = op->options.approximate;
  return Ok();
}
LiteRtStatus MirrorMode(LiteRtOp op, uint32_t* v) {
  *v = op->options.mirror_mode;
  return Ok();
}
LiteRtStatus AlignCorners(LiteRtOp op, bool* v) {
  *v = op->options.align_corners;
  return Ok();
}
LiteRtStatus HalfPixel(LiteRtOp op, bool* v) {
  *v = op->options.half_pixel_centers;
  return Ok();
}
LiteRtStatus BlockSize(LiteRtOp op, int32_t* v) {
  *v = op->options.block_size;
  return Ok();
}
LiteRtStatus StrideD(LiteRtOp op, int32_t* v) {
  *v = op->options.stride_d;
  return Ok();
}
LiteRtStatus DilationD(LiteRtOp op, int32_t* v) {
  *v = op->options.dilation_d;
  return Ok();
}
LiteRtStatus Radius(LiteRtOp op, int32_t* v) {
  *v = op->options.radius;
  return Ok();
}
LiteRtStatus Bias(LiteRtOp op, float* v) {
  *v = op->options.bias;
  return Ok();
}
LiteRtStatus CustomCode(LiteRtOp op, const char** code) {
  if (op->options.custom_code.empty()) return kLiteRtStatusErrorNotFound;
  *code = op->options.custom_code.c_str();
  return Ok();
}
LiteRtStatus CustomOptions(LiteRtOp op, const uint8_t** data, int32_t* size) {
  *data = op->options.custom_options.data();
  *size = static_cast<int32_t>(op->options.custom_options.size());
  return Ok();
}
LiteRtStatus CompositeName(LiteRtOp op, const char** name) {
  if (op->options.composite_name.empty()) return kLiteRtStatusErrorNotFound;
  *name = op->options.composite_name.c_str();
  return Ok();
}
LiteRtStatus CompositeIndex(LiteRtOp op, int32_t* index) {
  (void)op;
  *index = 0;
  return Ok();
}
LiteRtStatus CompositeAttributes(LiteRtOp op, const uint8_t** data,
                                 int32_t* size) {
  *data = op->options.composite_attributes.data();
  *size = static_cast<int32_t>(op->options.composite_attributes.size());
  return Ok();
}
LiteRtStatus CompositeVersion(LiteRtOp op, int32_t* version) {
  (void)op;
  *version = 1;
  return Ok();
}

}  // namespace

const LiteRtRuntimeContext* RuntimeContext() {
  static const LiteRtRuntimeContext ctx = [] {
    LiteRtRuntimeContext c{};
    c.abi_header = {static_cast<uint16_t>(sizeof(LiteRtRuntimeContext)), 1, 3,
                    0};
    c.create_tensor_buffer_requirements = CreateRequirements;
    c.create_tensor_buffer_requirements_with_alignment =
        CreateRequirementsWithAlignment;
    c.get_tensor_buffer_type = GetBufferType;
    c.get_tensor_buffer_packed_size = GetPackedSize;
    c.lock_tensor_buffer = LockBuffer;
    c.unlock_tensor_buffer = UnlockBuffer;
    c.get_tensor_buffer_size = GetSize;
    c.get_tensor_buffer_offset = GetOffset;
    c.get_tensor_buffer_custom_tensor_buffer_handle = GetCustomHandle;
    return c;
  }();
  return &ctx;
}

const LiteRtCompilerContext* CompilerContext() {
  static const LiteRtCompilerContext ctx = [] {
    LiteRtCompilerContext c{};
    c.abi_header = {static_cast<uint16_t>(sizeof(LiteRtCompilerContext)), 1, 6,
                    0};
    c.get_num_model_subgraphs = NumModelSubgraphs;
    c.get_model_subgraph = ModelSubgraph;
    c.get_num_subgraph_ops = NumSubgraphOps;
    c.get_subgraph_op = SubgraphOp;
    c.get_num_subgraph_inputs = NumSubgraphInputs;
    c.get_subgraph_input = SubgraphInput;
    c.get_num_subgraph_outputs = NumSubgraphOutputs;
    c.get_subgraph_output = SubgraphOutput;
    c.get_op_code = OpCode;
    c.get_num_op_inputs = NumOpInputs;
    c.get_op_input = OpInput;
    c.get_num_op_outputs = NumOpOutputs;
    c.get_op_output = OpOutput;
    c.get_tensor_type_id = TensorTypeId;
    c.get_ranked_tensor_type = RankedTensorType;
    c.get_tensor_weights = TensorWeights;
    c.get_weights_bytes = WeightsBytes;
    c.get_quantization_type_id = QuantizationTypeId;
    c.get_per_tensor_quantization = PerTensorQuantization;
    c.get_per_channel_quantization = PerChannelQuantization;
    c.get_block_wise_quantization = BlockWiseQuantization;
    c.push_op = PushOp;
    c.get_add_fused_activation_option = FusedActivation;
    c.get_sub_fused_activation_option = FusedActivation;
    c.get_mul_fused_activation_option = FusedActivation;
    c.get_div_fused_activation_option = FusedActivation;
    c.get_conv_2d_fused_activation_option = FusedActivation;
    c.get_depthwise_conv_2d_fused_activation_option = FusedActivation;
    c.get_fully_connected_fused_activation_option = FusedActivation;
    c.get_average_pool_2d_fused_activation_option = FusedActivation;
    c.get_max_pool_2d_fused_activation_option = FusedActivation;
    c.get_concatenation_fused_activation_option = FusedActivation;
    c.get_conv_2d_padding_option = Padding;
    c.get_depthwise_conv_2d_padding_option = Padding;
    c.get_average_pool_2d_padding_option = Padding;
    c.get_max_pool_2d_padding_option = Padding;
    c.get_conv_2d_stride_w_option = StrideW;
    c.get_depthwise_conv_2d_stride_w_option = StrideW;
    c.get_average_pool_2d_stride_w_option = StrideW;
    c.get_max_pool_2d_stride_w_option = StrideW;
    c.get_conv_2d_stride_h_option = StrideH;
    c.get_depthwise_conv_2d_stride_h_option = StrideH;
    c.get_average_pool_2d_stride_h_option = StrideH;
    c.get_max_pool_2d_stride_h_option = StrideH;
    c.get_conv_2d_dilation_w_option = DilationW;
    c.get_depthwise_conv_2d_dilation_w_option = DilationW;
    c.get_conv_2d_dilation_h_option = DilationH;
    c.get_depthwise_conv_2d_dilation_h_option = DilationH;
    c.get_average_pool_2d_filter_width_option = FilterW;
    c.get_max_pool_2d_filter_width_option = FilterW;
    c.get_average_pool_2d_filter_height_option = FilterH;
    c.get_max_pool_2d_filter_height_option = FilterH;
    c.get_depthwise_conv_2d_depth_multiplier_option = DepthMultiplier;
    c.get_concatenation_axis_option = Axis;
    c.get_fully_connected_weights_format_option = WeightsFormat;
    c.get_fully_connected_keep_num_dims_option = KeepDims;
    c.get_mean_keep_dims_option = KeepDims;
    c.get_sum_keep_dims_option = KeepDims;
    c.get_reduce_all_keep_dims_option = KeepDims;
    c.get_pack_axis_option = Axis;
    c.get_pack_values_count_option = PackValuesCount;
    c.get_batch_matmul_adj_x_option = AdjX;
    c.get_batch_matmul_adj_y_option = AdjY;
    c.get_softmax_beta_option = Beta;
    c.get_l2_pool_2d_fused_activation_option = FusedActivation;
    c.get_l2_pool_2d_padding_option = Padding;
    c.get_l2_pool_2d_stride_w_option = StrideW;
    c.get_l2_pool_2d_stride_h_option = StrideH;
    c.get_l2_pool_2d_filter_width_option = FilterW;
    c.get_l2_pool_2d_filter_height_option = FilterH;
    c.get_transpose_conv_fused_activation_option = FusedActivation;
    c.get_transpose_conv_padding_option = Padding;
    c.get_transpose_conv_stride_w_option = StrideW;
    c.get_transpose_conv_stride_h_option = StrideH;
    c.get_leaky_relu_alpha_option = Alpha;
    c.get_reduce_max_keep_dims_option = KeepDims;
    c.get_reduce_min_keep_dims_option = KeepDims;
    c.get_reduce_any_keep_dims_option = KeepDims;
    c.get_split_num_splits_option = Num;
    c.get_split_v_num_splits_option = Num;
    c.get_unpack_num_option = Num;
    c.get_unpack_axis_option = Axis;
    c.get_gather_axis_option = Axis;
    c.get_gather_batch_dims_option = BatchDims;
    c.get_one_hot_axis_option = Axis;
    c.get_strided_slice_begin_mask_option = BeginMask;
    c.get_strided_slice_end_mask_option = EndMask;
    c.get_strided_slice_shrink_axis_mask_option = ShrinkAxisMask;
    c.get_strided_slice_ellipsis_mask_option = EllipsisMask;
    c.get_strided_slice_new_axis_mask_option = NewAxisMask;
    c.get_strided_slice_offset_option = Offset;
    c.get_cumsum_exclusive_option = Exclusive;
    c.get_cumsum_reverse_option = Reverse;
    c.get_gelu_approximate_option = Approximate;
    c.get_mirror_pad_mode_option = MirrorMode;
    c.get_resize_bilinear_align_corners_option = AlignCorners;
    c.get_resize_bilinear_half_pixel_center_option = HalfPixel;
    c.get_resize_nearest_neighbor_align_corners_option = AlignCorners;
    c.get_resize_nearest_neighbor_half_pixel_center_option = HalfPixel;
    c.get_space_to_depth_block_size_option = BlockSize;
    c.get_depth_to_space_block_size_option = BlockSize;
    c.get_custom_code = CustomCode;
    c.get_custom_options = CustomOptions;
    c.get_shlo_composite_op_name = CompositeName;
    c.get_shlo_composite_op_decomposition_subgraph_index = CompositeIndex;
    c.get_shlo_composite_op_attributes = CompositeAttributes;
    c.get_shlo_composite_op_version = CompositeVersion;
    c.get_local_response_normalization_radius_option = Radius;
    c.get_local_response_normalization_bias_option = Bias;
    c.get_local_response_normalization_alpha_option = Alpha;
    c.get_local_response_normalization_beta_option = Beta;
    c.get_conv_3d_padding_option = Padding;
    c.get_conv_3d_stride_d_option = StrideD;
    c.get_conv_3d_stride_h_option = StrideH;
    c.get_conv_3d_stride_w_option = StrideW;
    c.get_conv_3d_dilation_d_option = DilationD;
    c.get_conv_3d_dilation_h_option = DilationH;
    c.get_conv_3d_dilation_w_option = DilationW;
    c.get_conv_3d_fused_activation_option = FusedActivation;
    c.get_conv_3d_transpose_padding_option = Padding;
    c.get_conv_3d_transpose_stride_d_option = StrideD;
    c.get_conv_3d_transpose_stride_h_option = StrideH;
    c.get_conv_3d_transpose_stride_w_option = StrideW;
    c.get_conv_3d_transpose_dilation_d_option = DilationD;
    c.get_conv_3d_transpose_dilation_h_option = DilationH;
    c.get_conv_3d_transpose_dilation_w_option = DilationW;
    c.get_conv_3d_transpose_fused_activation_option = FusedActivation;
    c.get_opaque_options = GetOpaqueOptions;
    c.find_opaque_options_data = FindOpaqueOptionsData;
    return c;
  }();
  return &ctx;
}

LiteRtRankedTensorType FloatType(const std::vector<int>& dims) {
  LiteRtRankedTensorType t{};
  t.element_type = kLiteRtElementTypeFloat32;
  t.layout.rank = static_cast<unsigned>(dims.size());
  t.layout.has_strides = 0;
  for (size_t i = 0; i < dims.size(); ++i) t.layout.dimensions[i] = dims[i];
  return t;
}

LiteRtTensorBuffer NewBuffer(size_t bytes, LiteRtTensorBufferType type) {
  auto* b = new LiteRtTensorBufferT();
  b->type = type;
  b->data.assign(bytes, 0);
  return b;
}
void* BufferData(LiteRtTensorBuffer b) { return b->data.data(); }
int OutstandingLocks(LiteRtTensorBuffer b) { return b->lock_depth; }
int MaxLockDepth(LiteRtTensorBuffer b) { return b->max_lock_depth; }
void FreeBuffer(LiteRtTensorBuffer b) { delete b; }
const LiteRtTensorBufferRequirementsT& Requirements(
    LiteRtTensorBufferRequirements req) {
  return *req;
}

std::unique_ptr<LiteRtOptionsT> MakeOptions(
    const std::string& amd_options_toml) {
  auto o = std::make_unique<LiteRtOptionsT>();
  o->amd_options_toml = amd_options_toml;
  return o;
}

LiteRtTensor AddTensor(LiteRtSubgraphT& g, const std::vector<int>& dims) {
  g.tensors.push_back(std::make_unique<LiteRtTensorT>());
  g.tensors.back()->type = FloatType(dims);
  return g.tensors.back().get();
}

LiteRtTensor AddConstant(LiteRtSubgraphT& g, const std::vector<int>& dims,
                         const std::vector<float>& values) {
  LiteRtTensor t = AddTensor(g, dims);
  t->weights.resize(values.size() * sizeof(float));
  std::memcpy(t->weights.data(), values.data(), t->weights.size());
  return t;
}

LiteRtTensor AddInt32Constant(LiteRtSubgraphT& g, const std::vector<int>& dims,
                              const std::vector<int32_t>& values) {
  LiteRtTensor t = AddTensor(g, dims);
  t->type.element_type = kLiteRtElementTypeInt32;
  t->weights.resize(values.size() * sizeof(int32_t));
  std::memcpy(t->weights.data(), values.data(), t->weights.size());
  return t;
}

LiteRtTensor AddTypedTensor(LiteRtSubgraphT& g, LiteRtElementType type,
                            const std::vector<int>& dims) {
  LiteRtTensor t = AddTensor(g, dims);
  t->type.element_type = type;
  return t;
}

LiteRtTensor AddTypedConstant(LiteRtSubgraphT& g, LiteRtElementType type,
                              const std::vector<int>& dims, const void* data,
                              size_t bytes) {
  LiteRtTensor t = AddTypedTensor(g, type, dims);
  t->weights.resize(bytes);
  std::memcpy(t->weights.data(), data, bytes);
  return t;
}

void Quantize(LiteRtTensor t, const std::vector<float>& scales,
              const std::vector<int64_t>& zero_points, int32_t axis) {
  t->quantization = scales.size() == 1 ? kLiteRtQuantizationPerTensor
                                       : kLiteRtQuantizationPerChannel;
  t->scales = scales;
  t->zero_points = zero_points;
  t->zero_points.resize(scales.size(), 0);
  t->quantized_dimension = axis;
}

void QuantizeBlockWise(LiteRtTensor t, LiteRtTensor scales,
                       LiteRtTensor zero_points, int32_t block_size) {
  t->quantization = kLiteRtQuantizationBlockWise;
  t->block_scales = scales;
  t->block_zero_points = zero_points;
  t->block_size = block_size;
}

LiteRtOp AddOp(LiteRtSubgraphT& g, LiteRtOpCode code,
               const std::vector<LiteRtTensor>& inputs, LiteRtTensor output,
               const OpOptions& options) {
  g.ops.push_back(std::make_unique<LiteRtOpT>());
  LiteRtOpT& op = *g.ops.back();
  op.code = code;
  op.inputs = inputs;
  op.outputs = {output};
  op.options = options;
  return &op;
}

LiteRtOp AddMultiOutputOp(LiteRtSubgraphT& g, LiteRtOpCode code,
                          const std::vector<LiteRtTensor>& inputs,
                          const std::vector<LiteRtTensor>& outputs,
                          const OpOptions& options) {
  LiteRtOp op = AddOp(g, code, inputs, outputs.front(), options);
  op->outputs = outputs;
  return op;
}

LiteRtOp AddOp(LiteRtSubgraphT& g, LiteRtOpCode code,
               const std::vector<LiteRtTensor>& inputs, LiteRtTensor output,
               uint32_t fused_activation) {
  OpOptions options;
  options.fused_activation = fused_activation;
  return AddOp(g, code, inputs, output, options);
}

std::unique_ptr<LiteRtModelT> ExtractPartitions(
    const LiteRtSubgraphT& graph, const std::vector<LiteRtOp>& selected) {
  const std::set<LiteRtOp> selected_set(selected.begin(), selected.end());

  // Union-find over selected ops connected through a tensor.
  std::map<LiteRtOp, LiteRtOp> parent;
  for (LiteRtOp op : selected) parent[op] = op;
  auto find = [&](LiteRtOp x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  std::map<LiteRtTensor, LiteRtOp> producer;
  for (LiteRtOp op : selected) {
    for (LiteRtTensor t : op->outputs) producer[t] = op;
  }
  for (LiteRtOp op : selected) {
    for (LiteRtTensor t : op->inputs) {
      if (auto it = producer.find(t); it != producer.end())
        parent[find(op)] = find(it->second);
    }
  }

  auto model = std::make_unique<LiteRtModelT>();
  std::set<LiteRtOp> done;
  for (const auto& graph_op : graph.ops) {  // keep original op order
    LiteRtOp first = graph_op.get();
    if (!selected_set.count(first) || done.count(first)) continue;
    std::vector<LiteRtOp> members;
    for (const auto& o : graph.ops) {
      if (selected_set.count(o.get()) && find(o.get()) == find(first))
        members.push_back(o.get());
    }
    for (LiteRtOp m : members) done.insert(m);

    auto sg = std::make_unique<LiteRtSubgraphT>();
    std::map<LiteRtTensor, LiteRtTensor> mapped;
    std::set<LiteRtTensor> produced;
    for (LiteRtOp m : members)
      produced.insert(m->outputs.begin(), m->outputs.end());
    auto copy_tensor = [&](LiteRtTensor src) {
      sg->tensors.push_back(std::make_unique<LiteRtTensorT>(*src));
      return mapped[src] = sg->tensors.back().get();
    };
    for (LiteRtOp m : members) {
      std::vector<LiteRtTensor> new_inputs;
      for (LiteRtTensor in : m->inputs) {
        if (!mapped.count(in)) {
          LiteRtTensor copy = copy_tensor(in);
          if (!produced.count(in) && in->weights.empty())
            sg->inputs.push_back(copy);
        }
        new_inputs.push_back(mapped[in]);
      }
      std::vector<LiteRtTensor> new_outputs;
      for (LiteRtTensor out : m->outputs)
        new_outputs.push_back(copy_tensor(out));
      sg->ops.push_back(std::make_unique<LiteRtOpT>(*m));
      sg->ops.back()->inputs = new_inputs;
      sg->ops.back()->outputs = new_outputs;
    }
    // A produced tensor is a partition output if anything outside the partition
    // reads it.
    for (LiteRtOp m : members) {
      for (LiteRtTensor t : m->outputs) {
        bool external =
            std::count(graph.outputs.begin(), graph.outputs.end(), t) > 0;
        for (const auto& o : graph.ops) {
          if (std::find(members.begin(), members.end(), o.get()) !=
              members.end())
            continue;
          external |= std::count(o->inputs.begin(), o->inputs.end(), t) > 0;
        }
        if (external) sg->outputs.push_back(mapped[t]);
      }
    }
    model->subgraphs.push_back(std::move(sg));
  }
  return model;
}

}  // namespace fake
