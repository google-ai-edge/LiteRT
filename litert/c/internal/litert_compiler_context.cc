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

#include "litert/c/internal/litert_compiler_context.h"

#include <cstdint>

#include "litert/c/litert_builder.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_op_options.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/core/model/subgraph_refs.h"

namespace {

// Kept internal to LiteRtCompilerContext (not exported in libLiteRt.so) so
// compiler-plugin subgraph-ref inspection does not expand the public runtime
// shared library symbol surface.
LiteRtStatus GetNumOpSubgraphRefs(LiteRtOp op, LiteRtParamIndex* num_refs) {
  if (op == nullptr || num_refs == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  *num_refs = litert::internal::SubgraphRefs(*op).size();
  return kLiteRtStatusOk;
}

LiteRtStatus GetOpSubgraphRef(LiteRtOp op, LiteRtParamIndex ref_index,
                              LiteRtParamIndex* subgraph_index) {
  if (op == nullptr || subgraph_index == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  const auto refs = litert::internal::SubgraphRefs(*op);
  if (ref_index >= refs.size()) {
    return kLiteRtStatusErrorIndexOOB;
  }
  const int32_t ref = refs[ref_index];
  if (ref < 0) {
    return kLiteRtStatusErrorInvalidGraphInvariant;
  }
  *subgraph_index = static_cast<LiteRtParamIndex>(ref);
  return kLiteRtStatusOk;
}

}  // namespace

LiteRtCompilerContext* LrtGetCompilerContext() {
  static LiteRtCompilerContext ctx = {
      .abi_header =
          {
              .struct_size = sizeof(LiteRtCompilerContext),
              // LINT.IfChange(compiler_context_version)
              .major_version = 1,
              .minor_version = 9,
              .reserved = 0,
              // LINT.ThenChange(./litert_compiler_context.h:compiler_context_table)
          },
      .get_num_model_subgraphs = LiteRtGetNumModelSubgraphs,
      .get_model_subgraph = LiteRtGetModelSubgraph,
      .get_num_subgraph_ops = LiteRtGetNumSubgraphOps,
      .get_subgraph_op = LiteRtGetSubgraphOp,
      .get_num_subgraph_inputs = LiteRtGetNumSubgraphInputs,
      .get_subgraph_input = LiteRtGetSubgraphInput,
      .get_num_subgraph_outputs = LiteRtGetNumSubgraphOutputs,
      .get_subgraph_output = LiteRtGetSubgraphOutput,
      .get_op_code = LiteRtGetOpCode,
      .get_custom_code = LiteRtGetCustomCode,
      .get_num_op_inputs = LiteRtGetNumOpInputs,
      .get_op_input = LiteRtGetOpInput,
      .get_num_op_outputs = LiteRtGetNumOpOutputs,
      .get_op_output = LiteRtGetOpOutput,
      .get_tensor_name = LiteRtGetTensorName,
      .get_tensor_index = LiteRtGetTensorIndex,
      .get_tensor_type_id = LiteRtGetTensorTypeId,
      .get_ranked_tensor_type = LiteRtGetRankedTensorType,
      .get_unranked_tensor_type = LiteRtGetUnrankedTensorType,
      .get_quantization_type_id = LiteRtGetQuantizationTypeId,
      .get_per_tensor_quantization = LiteRtGetPerTensorQuantization,
      .get_per_channel_quantization = LiteRtGetPerChannelQuantization,
      .get_num_tensor_uses = LiteRtGetNumTensorUses,
      .get_tensor_use = LiteRtGetTensorUse,
      .get_tensor_defining_op = LiteRtGetTensorDefiningOp,
      .get_tensor_weights = LiteRtGetTensorWeights,
      .get_weights_buffer_id = LiteRtGetWeightsBufferId,
      .get_weights_bytes = LiteRtGetWeightsBytes,
      .get_shlo_composite_op_name = LiteRtGetSHLOCompositeOpName,
      .get_shlo_composite_op_decomposition_subgraph_index =
          LiteRtGetSHLOCompositeOpDecompositionSubgraphIndex,
      .get_shlo_composite_op_attributes = LiteRtGetSHLOCompositeOpAttributes,
      .get_shlo_composite_op_version = LiteRtGetSHLOCompositeOpVersion,
      .push_op = LiteRtPushOp,
      .get_opaque_options = LiteRtGetOpaqueOptions,
      .find_opaque_options_data = LiteRtFindOpaqueOptionsData,
      .destroy_options = LiteRtDestroyOptions,
      .get_environment_options_value = LiteRtGetEnvironmentOptionsValue,

      .get_strided_slice_begin_mask_option =
          LiteRtGetStridedSliceBeginMaskOption,
      .get_strided_slice_end_mask_option = LiteRtGetStridedSliceEndMaskOption,
      .get_strided_slice_shrink_axis_mask_option =
          LiteRtGetStridedSliceShrinkAxisMaskOption,
      .get_strided_slice_ellipsis_mask_option =
          LiteRtGetStridedSliceEllipsisMaskOption,
      .get_strided_slice_new_axis_mask_option =
          LiteRtGetStridedSliceNewAxisMaskOption,
      .get_strided_slice_offset_option = LiteRtGetStridedSliceOffsetOption,

      .get_sub_fused_activation_option = LiteRtGetSubFusedActivationOption,

      .get_sum_keep_dims_option = LiteRtGetSumKeepDimsOption,

      .get_conv_2d_padding_option = LiteRtGetConv2dPaddingOption,
      .get_conv_2d_stride_w_option = LiteRtGetConv2dStrideWOption,
      .get_conv_2d_stride_h_option = LiteRtGetConv2dStrideHOption,
      .get_conv_2d_fused_activation_option =
          LiteRtGetConv2dFusedActivationOption,
      .get_conv_2d_dilation_w_option = LiteRtGetConv2dDilationWOption,
      .get_conv_2d_dilation_h_option = LiteRtGetConv2dDilationHOption,

      .get_depthwise_conv_2d_padding_option =
          LiteRtGetDepthwiseConv2dPaddingOption,
      .get_depthwise_conv_2d_stride_w_option =
          LiteRtGetDepthwiseConv2dStrideWOption,
      .get_depthwise_conv_2d_stride_h_option =
          LiteRtGetDepthwiseConv2dStrideHOption,
      .get_depthwise_conv_2d_depth_multiplier_option =
          LiteRtGetDepthwiseConv2dDepthMultiplierOption,
      .get_depthwise_conv_2d_fused_activation_option =
          LiteRtGetDepthwiseConv2dFusedActivationOption,
      .get_depthwise_conv_2d_dilation_w_option =
          LiteRtGetDepthwiseConv2dDilationWOption,
      .get_depthwise_conv_2d_dilation_h_option =
          LiteRtGetDepthwiseConv2dDilationHOption,

      .get_transpose_conv_padding_option = LiteRtGetTransposeConvPaddingOption,
      .get_transpose_conv_stride_w_option = LiteRtGetTransposeConvStrideWOption,
      .get_transpose_conv_stride_h_option = LiteRtGetTransposeConvStrideHOption,
      .get_transpose_conv_fused_activation_option =
          LiteRtGetTransposeConvFusedActivationOption,

      .get_add_fused_activation_option = LiteRtGetAddFusedActivationOption,

      .get_mul_fused_activation_option = LiteRtGetMulFusedActivationOption,

      .get_div_fused_activation_option = LiteRtGetDivFusedActivationOption,

      .get_fully_connected_fused_activation_option =
          LiteRtGetFullyConnectedFusedActivationOption,
      .get_fully_connected_weights_format_option =
          LiteRtGetFullyConnectedWeightsFormatOption,
      .get_fully_connected_keep_num_dims_option =
          LiteRtGetFullyConnectedKeepNumDimsOption,
      .get_fully_connected_quantized_bias_type_option =
          LiteRtFullyConnectedGetQuantizedBiasTypeOption,
      .get_fully_connected_asymmetric_quantize_input_option =
          LiteRtGetFullyConnectedAsymmetricQuantizeInputOption,

      .get_softmax_beta_option = LiteRtGetSoftmaxBetaOption,

      .get_concatenation_axis_option = LiteRtGetConcatenationAxisOption,
      .get_concatenation_fused_activation_option =
          LiteRtGetConcatenationFusedActivationOption,

      .get_split_num_splits_option = LiteRtGetSplitNumSplitsOption,

      .get_mean_keep_dims_option = LiteRtGetMeanKeepDimsOption,

      .get_reduce_max_keep_dims_option = LiteRtGetReduceMaxKeepDimsOption,

      .get_resize_bilinear_align_corners_option =
          LiteRtGetResizeBilinearAlignCornersOption,
      .get_resize_bilinear_half_pixel_center_option =
          LiteRtGetResizeBilinearHalfPixelCenterOption,

      .get_resize_nearest_neighbor_align_corners_option =
          LiteRtGetResizeNearestNeighborAlignCornersOption,
      .get_resize_nearest_neighbor_half_pixel_center_option =
          LiteRtGetResizeNearestNeighborHalfPixelCenterOption,

      .get_batch_matmul_adj_x_option = LiteRtGetBatchMatmulAdjXOption,
      .get_batch_matmul_adj_y_option = LiteRtGetBatchMatmulAdjYOption,
      .get_batch_matmul_asymmetric_quantize_input_option =
          LiteRtGetBatchMatmulAsymmetricQuantizeInputOption,

      .get_average_pool_2d_padding_option = LiteRtGetAveragePool2dPaddingOption,
      .get_average_pool_2d_stride_w_option =
          LiteRtGetAveragePool2dStrideWOption,
      .get_average_pool_2d_stride_h_option =
          LiteRtGetAveragePool2dStrideHOption,
      .get_average_pool_2d_filter_width_option =
          LiteRtGetAveragePool2dFilterWidthOption,
      .get_average_pool_2d_filter_height_option =
          LiteRtGetAveragePool2dFilterHeightOption,
      .get_average_pool_2d_fused_activation_option =
          LiteRtGetAveragePool2dFusedActivationOption,

      .get_max_pool_2d_padding_option = LiteRtGetMaxPool2dPaddingOption,
      .get_max_pool_2d_stride_w_option = LiteRtGetMaxPool2dStrideWOption,
      .get_max_pool_2d_stride_h_option = LiteRtGetMaxPool2dStrideHOption,
      .get_max_pool_2d_filter_width_option =
          LiteRtGetMaxPool2dFilterWidthOption,
      .get_max_pool_2d_filter_height_option =
          LiteRtGetMaxPool2dFilterHeightOption,
      .get_max_pool_2d_fused_activation_option =
          LiteRtGetMaxPool2dFusedActivationOption,

      .get_leaky_relu_alpha_option = LiteRtGetLeakyReluAlphaOption,

      .get_reshape_new_shape_option = LiteRtGetReshapeNewShapeOption,

      .get_reduce_min_keep_dims_option = LiteRtGetReduceMinKeepDimsOption,

      .get_reduce_any_keep_dims_option = LiteRtGetReduceAnyKeepDimsOption,

      .get_reduce_all_keep_dims_option = LiteRtGetReduceAllKeepDimsOption,

      .get_pack_axis_option = LiteRtGetPackAxisOption,
      .get_pack_values_count_option = LiteRtGetPackValuesCountOption,

      .get_one_hot_axis_option = LiteRtGetOneHotAxisOption,

      .get_unpack_axis_option = LiteRtGetUnpackAxisOption,
      .get_unpack_num_option = LiteRtGetUnpackNumOption,

      .get_gather_axis_option = LiteRtGetGatherAxisOption,
      .get_gather_batch_dims_option = LiteRtGetGatherBatchDimsOption,

      .get_conv_3d_padding_option = LiteRtGetConv3dPaddingOption,
      .get_conv_3d_stride_d_option = LiteRtGetConv3dStrideDOption,
      .get_conv_3d_stride_w_option = LiteRtGetConv3dStrideWOption,
      .get_conv_3d_stride_h_option = LiteRtGetConv3dStrideHOption,
      .get_conv_3d_fused_activation_option =
          LiteRtGetConv3dFusedActivationOption,
      .get_conv_3d_dilation_d_option = LiteRtGetConv3dDilationDOption,
      .get_conv_3d_dilation_w_option = LiteRtGetConv3dDilationWOption,
      .get_conv_3d_dilation_h_option = LiteRtGetConv3dDilationHOption,

      .get_l2_pool_2d_padding_option = LiteRtGetL2Pool2dPaddingOption,
      .get_l2_pool_2d_stride_w_option = LiteRtGetL2Pool2dStrideWOption,
      .get_l2_pool_2d_stride_h_option = LiteRtGetL2Pool2dStrideHOption,
      .get_l2_pool_2d_filter_width_option = LiteRtGetL2Pool2dFilterWidthOption,
      .get_l2_pool_2d_filter_height_option =
          LiteRtGetL2Pool2dFilterHeightOption,
      .get_l2_pool_2d_fused_activation_option =
          LiteRtGetL2Pool2dFusedActivationOption,

      .get_depth_to_space_block_size_option =
          LiteRtGetDepthToSpaceBlockSizeOption,

      .get_space_to_depth_block_size_option =
          LiteRtGetSpaceToDepthBlockSizeOption,

      .get_cumsum_exclusive_option = LiteRtGetCumsumExclusiveOption,
      .get_cumsum_reverse_option = LiteRtGetCumsumReverseOption,

      .get_gelu_approximate_option = LiteRtGetGeluApproximateOption,

      .get_mirror_pad_mode_option = LiteRtGetMirrorPadModeOption,

      .get_squeeze_dims_option = LiteRtGetSqueezeDimsOption,

      .get_custom_options = LiteRtGetCustomOptions,
      .serialize_model_with_signatures = LiteRtSerializeModelWithSignatures,

      .build_tensor = LiteRtBuilderBuildTensor,
      .build_weights = LiteRtBuilderBuildWeights,
      .build_op = LiteRtBuilderBuildOp,
      .erase_op = LiteRtBuilderEraseOp,
      .build_add_op_option = LiteRtBuilderBuildAddOpOption,
      .build_batch_matmul_op_option = LiteRtBuilderBuildBatchMatmulOpOption,
      .get_block_wise_quantization = LiteRtGetBlockWiseQuantization,
      .build_shlo_composite_op_option = LiteRtBuilderBuildShloCompositeOpOption,
      .build_average_pool_2d_op_option =
          LiteRtBuilderBuildAveragePool2dOpOption,
      .build_concatenation_op_option = LiteRtBuilderBuildConcatenationOpOption,
      .build_conv_2d_op_option = LiteRtBuilderBuildConv2dOpOption,
      .build_conv_3d_op_option = LiteRtBuilderBuildConv3dOpOption,
      .build_cumsum_op_option = LiteRtBuilderBuildCumsumOpOption,
      .build_depth_to_space_op_option = LiteRtBuilderBuildDepthToSpaceOpOption,
      .build_depthwise_conv_2d_op_option =
          LiteRtBuilderBuildDepthwiseConv2dOpOption,
      .build_div_op_option = LiteRtBuilderBuildDivOpOption,
      .build_fully_connected_op_option =
          LiteRtBuilderBuildFullyConnectedOpOption,
      .build_gather_op_option = LiteRtBuilderBuildGatherOpOption,
      .build_gelu_op_option = LiteRtBuilderBuildGeluOpOption,
      .build_l2_pool_2d_op_option = LiteRtBuilderBuildL2Pool2dOpOption,
      .build_leaky_relu_op_option = LiteRtBuilderBuildLeakyReluOpOption,
      .build_max_pool_2d_op_option = LiteRtBuilderBuildMaxPool2dOpOption,
      .build_mean_op_option = LiteRtBuilderBuildMeanOpOption,
      .build_mirror_pad_op_option = LiteRtBuilderBuildMirrorPadOpOption,
      .build_mul_op_option = LiteRtBuilderBuildMulOpOption,
      .build_one_hot_op_option = LiteRtBuilderBuildOneHotOpOption,
      .build_pack_op_option = LiteRtBuilderBuildPackOpOption,
      .build_reduce_all_op_option = LiteRtBuilderBuildReduceAllOpOption,
      .build_reduce_any_op_option = LiteRtBuilderBuildReduceAnyOpOption,
      .build_reduce_max_op_option = LiteRtBuilderBuildReduceMaxOpOption,
      .build_reduce_min_op_option = LiteRtBuilderBuildReduceMinOpOption,
      .build_reshape_op_option = LiteRtBuilderBuildReshapeOpOption,
      .build_resize_bilinear_op_option =
          LiteRtBuilderBuildResizeBilinearOpOption,
      .build_resize_nearest_neighbor_op_option =
          LiteRtBuilderBuildResizeNearestNeighborOpOption,
      .build_softmax_op_option = LiteRtBuilderBuildSoftmaxOpOption,
      .build_space_to_depth_op_option = LiteRtBuilderBuildSpaceToDepthOpOption,
      .build_split_op_option = LiteRtBuilderBuildSplitOpOption,
      .build_split_v_op_option = LiteRtBuilderBuildSplitVOpOption,
      .build_squeeze_op_option = LiteRtBuilderBuildSqueezeOpOption,
      .build_strided_slice_op_option = LiteRtBuilderBuildStridedSliceOpOption,
      .build_sub_op_option = LiteRtBuilderBuildSubOpOption,
      .build_sum_op_option = LiteRtBuilderBuildSumOpOption,
      .build_transpose_conv_op_option = LiteRtBuilderBuildTransposeConvOpOption,
      .build_unpack_op_option = LiteRtBuilderBuildUnpackOpOption,
      .get_split_v_num_splits_option = LiteRtGetSplitVNumSplitsOption,
      .get_local_response_normalization_radius_option =
          LiteRtGetLocalResponseNormalizationRadiusOption,
      .get_local_response_normalization_bias_option =
          LiteRtGetLocalResponseNormalizationBiasOption,
      .get_local_response_normalization_alpha_option =
          LiteRtGetLocalResponseNormalizationAlphaOption,
      .get_local_response_normalization_beta_option =
          LiteRtGetLocalResponseNormalizationBetaOption,
      .get_conv_3d_transpose_padding_option =
          LiteRtGetConv3dTransposePaddingOption,
      .get_conv_3d_transpose_stride_d_option =
          LiteRtGetConv3dTransposeStrideDOption,
      .get_conv_3d_transpose_stride_w_option =
          LiteRtGetConv3dTransposeStrideWOption,
      .get_conv_3d_transpose_stride_h_option =
          LiteRtGetConv3dTransposeStrideHOption,
      .get_conv_3d_transpose_fused_activation_option =
          LiteRtGetConv3dTransposeFusedActivationOption,
      .get_conv_3d_transpose_dilation_d_option =
          LiteRtGetConv3dTransposeDilationDOption,
      .get_conv_3d_transpose_dilation_w_option =
          LiteRtGetConv3dTransposeDilationWOption,
      .get_conv_3d_transpose_dilation_h_option =
          LiteRtGetConv3dTransposeDilationHOption,
      .build_conv_3d_transpose_op_option =
          LiteRtBuilderBuildConv3dTransposeOpOption,
      .set_op_input = LiteRtBuilderSetOpInput,
      .is_subgraph_output = LiteRtBuilderIsSubgraphOutput,
      .get_subgraph_name = LiteRtGetSubgraphName,
      .get_tensor_subgraph = LiteRtGetTensorSubgraph,
      .get_num_op_subgraph_refs = GetNumOpSubgraphRefs,
      .get_op_subgraph_ref = GetOpSubgraphRef,
  };
  return &ctx;
}
