// Copyright 2026 Amlogic, Inc.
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

#include "litert/vendors/amlogic/compiler/node_binary_info.h"

#include <cstdio>
#include <string>
#include <vector>

#include "litert/c/internal/litert_logging.h"
#include "litert/vendors/amlogic/core/aml_compiler_core_loader.h"

namespace {

LiteRtStatus InitOpts(litert::compiler::OpOptions& opts,
                      const LiteRtCompilerContext* ctx, LiteRtOp op) {
  return opts.InitFromOp(ctx, op);
}

LiteRtStatus SetI(const aml_compiler_core::FuncTable* api, AmlNode node,
                  const char* key, int value) {
  if (api == nullptr ||
      api->AmlNodeSetParamI(node, key, value) != kAmlCompilerStatusOk) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

LiteRtStatus SetF(const aml_compiler_core::FuncTable* api, AmlNode node,
                  const char* key, float value) {
  if (api == nullptr ||
      api->AmlNodeSetParamF(node, key, value) != kAmlCompilerStatusOk) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  return kLiteRtStatusOk;
}

}  // namespace

LiteRtStatus ToLiteRtStatus(AmlCompilerStatus status) {
  switch (status) {
    case kAmlCompilerStatusOk:
      return kLiteRtStatusOk;
    case kAmlCompilerStatusErrorInvalidArgument:
      return kLiteRtStatusErrorInvalidArgument;
    case kAmlCompilerStatusErrorRuntimeFailure:
    default:
      return kLiteRtStatusErrorRuntimeFailure;
  }
}

LiteRtStatus CheckIr(AmlCompilerStatus status, const char* what) {
  if (status == kAmlCompilerStatusOk) {
    return kLiteRtStatusOk;
  }
  LITERT_LOG(LITERT_ERROR, "%s failed status=%d", what,
             static_cast<int>(status));
  return ToLiteRtStatus(status);
}

int ToTfLiteType(litert::ElementType element_type) {
  return static_cast<int>(element_type);
}

LiteRtStatus FillAmlogicTensor(const aml_compiler_core::FuncTable* api,
                               AmlTensor t,
                               const litert::compiler::Tensor& tensor,
                               bool copy_const_weights, int aml_index) {
  if (api == nullptr) {
    return kLiteRtStatusErrorRuntimeFailure;
  }
  LiteRtStatus st =
      CheckIr(api->AmlTensorSetName(t, std::string(tensor.Name()).c_str()),
              "AmlTensorSetName");
  if (st != kLiteRtStatusOk) {
    return st;
  }
  st = CheckIr(api->AmlTensorSetDtype(t, ToTfLiteType(tensor.ElementType())),
               "AmlTensorSetDtype");
  if (st != kLiteRtStatusOk) {
    return st;
  }
  // Do not use LiteRT TensorIndex(): CloneTo copies decomp-local indices
  // (0/1/2) into the inlined main graph, so multiple tensors collide.
  st = CheckIr(api->AmlTensorSetIndex(t, aml_index), "AmlTensorSetIndex");
  if (st != kLiteRtStatusOk) {
    return st;
  }
  auto ranked_type_or = tensor.RankedTensorType();
  if (ranked_type_or) {
    auto dims = ranked_type_or->Layout().Dimensions();
    std::vector<int> dim_vec(dims.begin(), dims.end());
    if (!dim_vec.empty()) {
      st = CheckIr(api->AmlTensorSetDims(t, dim_vec.data(),
                                         static_cast<uint32_t>(dim_vec.size())),
                   "AmlTensorSetDims");
      if (st != kLiteRtStatusOk) {
        return st;
      }
    }
  }
  std::vector<int> zp;
  std::vector<float> scale;
  if (tensor.QTypeId() == kLiteRtQuantizationPerTensor) {
    LiteRtQuantizationPerTensor per_tensor = tensor.PerTensorQuantization();
    zp.push_back(static_cast<int>(per_tensor.zero_point));
    scale.push_back(per_tensor.scale);
  } else if (tensor.QTypeId() == kLiteRtQuantizationPerChannel) {
    LiteRtQuantizationPerChannel per_channel = tensor.PerChannelQuantization();
    for (size_t num = 0; num < per_channel.num_channels; num++) {
      zp.push_back(static_cast<int>(per_channel.zero_points[num]));
      scale.push_back(per_channel.scales[num]);
    }
  }
  if (!zp.empty() || !scale.empty()) {
    st = CheckIr(api->AmlTensorSetQuant(t, zp.empty() ? nullptr : zp.data(),
                                        static_cast<uint32_t>(zp.size()),
                                        scale.empty() ? nullptr : scale.data(),
                                        static_cast<uint32_t>(scale.size())),
                 "AmlTensorSetQuant");
    if (st != kLiteRtStatusOk) {
      return st;
    }
  }
  if (copy_const_weights && !tensor.DefiningOp().has_value() &&
      tensor.HasWeights()) {
    auto bytes = tensor.Weights().Bytes();
    st = CheckIr(api->AmlTensorSetConstData(t, bytes.data(), bytes.size()),
                 "AmlTensorSetConstData");
    if (st != kLiteRtStatusOk) {
      return st;
    }
  }
  return kLiteRtStatusOk;
}

LiteRtStatus ParseOpParams(const LiteRtCompilerContext* ctx, AmlNode node,
                           int op_code, LiteRtOp c_op) {
  return ParseOpParams(ctx, aml_compiler_core::Funcs(true), node, op_code,
                       c_op);
}

LiteRtStatus ParseOpParams(const LiteRtCompilerContext* ctx,
                           const aml_compiler_core::FuncTable* api,
                           AmlNode node, int op_code, LiteRtOp c_op) {
  if (ctx == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  switch (op_code) {
    case kLiteRtOpCodeTflAdd: {
      litert::compiler::AddOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      LiteRtStatus st = SetI(api, node, "activation",
                             static_cast<int>(opts.fused_activation_function));
      if (st != kLiteRtStatusOk) {
        return st;
      }
      // Public op-options API no longer exposes PotScaleInt16.
      return SetI(api, node, "pot_scale_int16", 0);
    }

    case kLiteRtOpCodeTflConcatenation: {
      litert::compiler::ConcatenationOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      LiteRtStatus st = SetI(api, node, "activation",
                             static_cast<int>(opts.fused_activation_function));
      if (st != kLiteRtStatusOk) {
        return st;
      }
      return SetI(api, node, "axis", static_cast<int>(opts.axis));
    }

    case kLiteRtOpCodeTflDiv: {
      litert::compiler::DivOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflFullyConnected: {
      litert::compiler::FullyConnectedOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "activation",
               static_cast<int>(opts.fused_activation_function)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "keep_num_dims",
               static_cast<int>(opts.keep_num_dims)) != kLiteRtStatusOk ||
          SetI(api, node, "asymmetric_quantize_input",
               static_cast<int>(opts.asymmetric_quantize_input)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "quantized_bias_type",
               static_cast<int>(opts.quantized_bias_type)) != kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "weights_format",
                  static_cast<int>(opts.weights_format));
    }

    case kLiteRtOpCodeTflMul: {
      litert::compiler::MulOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflSoftmax: {
      litert::compiler::SoftmaxOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetF(api, node, "beta", static_cast<float>(opts.beta));
    }

    case kLiteRtOpCodeTflStridedSlice: {
      litert::compiler::StridedSliceOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "begin_mask", static_cast<int>(opts.begin_mask)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "end_mask", static_cast<int>(opts.end_mask)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "ellipsis_mask",
               static_cast<int>(opts.ellipsis_mask)) != kLiteRtStatusOk ||
          SetI(api, node, "new_axis_mask",
               static_cast<int>(opts.new_axis_mask)) != kLiteRtStatusOk ||
          SetI(api, node, "shrink_axis_mask",
               static_cast<int>(opts.shrink_axis_mask)) != kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "offset", static_cast<int>(opts.offset));
    }

    case kLiteRtOpCodeTflSub: {
      litert::compiler::SubOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "activation",
               static_cast<int>(opts.fused_activation_function)) !=
          kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      // Public op-options API no longer exposes PotScaleInt16.
      return SetI(api, node, "pot_scale_int16", 0);
    }

    case kLiteRtOpCodeTflSum: {
      litert::compiler::SumOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "keep_dims", static_cast<int>(opts.keep_dims));
    }

    case kLiteRtOpCodeTflReduceMax: {
      litert::compiler::ReduceMaxOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "keep_dims", static_cast<int>(opts.keep_dims));
    }

    case kLiteRtOpCodeTflReduceMin: {
      litert::compiler::ReduceMinOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "keep_dims", static_cast<int>(opts.keep_dims));
    }

    case kLiteRtOpCodeTflReduceAny: {
      litert::compiler::ReduceAnyOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "keep_dims", static_cast<int>(opts.keep_dims));
    }

    case kLiteRtOpCodeTflReduceAll: {
      litert::compiler::ReduceAllOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "keep_dims", static_cast<int>(opts.keep_dims));
    }

    case kLiteRtOpCodeTflPack: {
      litert::compiler::PackOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "axis", static_cast<int>(opts.axis)) !=
          kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      int32_t values_count = 0;
      if (ctx->get_pack_values_count_option != nullptr &&
          ctx->get_pack_values_count_option(c_op, &values_count) ==
              kLiteRtStatusOk) {
        return SetI(api, node, "values_count", static_cast<int>(values_count));
      }
      return kLiteRtStatusOk;
    }

    case kLiteRtOpCodeTflUnpack: {
      litert::compiler::UnpackOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "axis", static_cast<int>(opts.axis)) !=
          kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "num", static_cast<int>(opts.num));
    }

    case kLiteRtOpCodeTflGather: {
      litert::compiler::GatherOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "axis", static_cast<int>(opts.axis)) !=
          kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "batch_dims", static_cast<int>(opts.batch_dims));
    }

    case kLiteRtOpCodeTflMean: {
      litert::compiler::MeanOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "keep_dims", static_cast<int>(opts.keep_dims));
    }

    case kLiteRtOpCodeTflConv2d: {
      litert::compiler::Conv2dOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "padding", static_cast<int>(opts.padding)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_w", static_cast<int>(opts.stride_w)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_h", static_cast<int>(opts.stride_h)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "dilation_w",
               static_cast<int>(opts.dilation_w_factor)) != kLiteRtStatusOk ||
          SetI(api, node, "dilation_h",
               static_cast<int>(opts.dilation_h_factor)) != kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflConv3d: {
      litert::compiler::Conv3dOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "padding", static_cast<int>(opts.padding)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_w", static_cast<int>(opts.stride_w)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_h", static_cast<int>(opts.stride_h)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_d", static_cast<int>(opts.stride_d)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "dilation_w",
               static_cast<int>(opts.dilation_w_factor)) != kLiteRtStatusOk ||
          SetI(api, node, "dilation_h",
               static_cast<int>(opts.dilation_h_factor)) != kLiteRtStatusOk ||
          SetI(api, node, "dilation_d",
               static_cast<int>(opts.dilation_d_factor)) != kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflAveragePool2d: {
      litert::compiler::AveragePool2dOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "padding", static_cast<int>(opts.padding)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_w", static_cast<int>(opts.stride_w)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_h", static_cast<int>(opts.stride_h)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "filter_w", static_cast<int>(opts.filter_width)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "filter_h", static_cast<int>(opts.filter_height)) !=
              kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflDepthwiseConv2d: {
      litert::compiler::DepthwiseConv2dOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "padding", static_cast<int>(opts.padding)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_w", static_cast<int>(opts.stride_w)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_h", static_cast<int>(opts.stride_h)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "dilation_w",
               static_cast<int>(opts.dilation_w_factor)) != kLiteRtStatusOk ||
          SetI(api, node, "dilation_h",
               static_cast<int>(opts.dilation_h_factor)) != kLiteRtStatusOk ||
          SetI(api, node, "multiplier",
               static_cast<int>(opts.depth_multiplier)) != kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflMaxPool2d: {
      litert::compiler::MaxPool2dOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "padding", static_cast<int>(opts.padding)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_w", static_cast<int>(opts.stride_w)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_h", static_cast<int>(opts.stride_h)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "filter_w", static_cast<int>(opts.filter_width)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "filter_h", static_cast<int>(opts.filter_height)) !=
              kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflResizeBilinear: {
      litert::compiler::ResizeBilinearOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "align_corners",
               static_cast<int>(opts.align_corners)) != kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "half_pixel_centers",
                  static_cast<int>(opts.half_pixel_centers));
    }

    case kLiteRtOpCodeTflLeakyRelu: {
      litert::compiler::LeakyReluOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetF(api, node, "alpha", static_cast<float>(opts.alpha));
    }

    case kLiteRtOpCodeTflSpaceToDepth: {
      litert::compiler::SpaceToDepthOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "block_size", static_cast<int>(opts.block_size));
    }

    case kLiteRtOpCodeTflDepthToSpace: {
      litert::compiler::DepthToSpaceOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "block_size", static_cast<int>(opts.block_size));
    }

    case kLiteRtOpCodeTflResizeNearestNeighbor: {
      litert::compiler::ResizeNearestNeighborOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "align_corners",
               static_cast<int>(opts.align_corners)) != kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "half_pixel_centers",
                  static_cast<int>(opts.half_pixel_centers));
    }

    case kLiteRtOpCodeTflCumsum: {
      litert::compiler::CumSumOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "exclusive", static_cast<int>(opts.exclusive)) !=
          kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "reverse", static_cast<int>(opts.reverse));
    }

    case kLiteRtOpCodeTflGelu: {
      litert::compiler::GeluOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "approximate", static_cast<int>(opts.approximate));
    }

    case kLiteRtOpCodeTflMirrorPad: {
      litert::compiler::MirrorPadOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "mode", static_cast<int>(opts.mode));
    }

    case kLiteRtOpCodeTflSplit: {
      litert::compiler::SplitOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "num_split", static_cast<int>(opts.num_splits));
    }

    case kLiteRtOpCodeTflTransposeConv: {
      litert::compiler::TransposeConvOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "padding", static_cast<int>(opts.padding)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_w", static_cast<int>(opts.stride_w)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_h", static_cast<int>(opts.stride_h)) !=
              kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflBatchMatmul: {
      litert::compiler::BatchMatmulOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "adj_x", static_cast<int>(opts.adj_x)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "adj_y", static_cast<int>(opts.adj_y)) !=
              kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "asymmetric_quantize_inputs",
                  static_cast<int>(opts.asymmetric_quantize_input));
    }

    case kLiteRtOpCodeTflL2Pool2d: {
      litert::compiler::L2Pool2dOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "padding", static_cast<int>(opts.padding)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_w", static_cast<int>(opts.stride_w)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "stride_h", static_cast<int>(opts.stride_h)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "filter_w", static_cast<int>(opts.filter_width)) !=
              kLiteRtStatusOk ||
          SetI(api, node, "filter_h", static_cast<int>(opts.filter_height)) !=
              kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetI(api, node, "activation",
                  static_cast<int>(opts.fused_activation_function));
    }

    case kLiteRtOpCodeTflSqueeze: {
      litert::compiler::SqueezeOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "num", static_cast<int>(opts.squeeze_dims.size())) !=
          kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      for (size_t i = 0; i < opts.squeeze_dims.size(); ++i) {
        char key[32];
        std::snprintf(key, sizeof(key), "squeeze_dim_%zu", i);
        if (SetI(api, node, key, static_cast<int>(opts.squeeze_dims[i])) !=
            kLiteRtStatusOk) {
          return kLiteRtStatusErrorRuntimeFailure;
        }
      }
      return kLiteRtStatusOk;
    }

    // No compiler-context option getters upstream yet for these opcodes;
    // they are rejected in Partition (kAmlogicRejectedOpcodes) until the
    // getters land. Fail loudly here in case one ever reaches the node
    // builder anyway. Cast, ArgMax, ArgMin, Shape, Unique and
    // L2Normalization are handled below without getters: their option
    // fields are tensor types, derived from the tensors.
    case kLiteRtOpCodeTflReduceProd:
    case kLiteRtOpCodeTflLstm:
    case kLiteRtOpCodeTflRnn:
    case kLiteRtOpCodeTflUnidirectionalSequenceRnn:
    case kLiteRtOpCodeTflBidirectionalSequenceRnn:
    case kLiteRtOpCodeTflUnidirectionalSequenceLstm:
    case kLiteRtOpCodeTflBidirectionalSequenceLstm:
      return kLiteRtStatusErrorInvalidArgument;

    case kLiteRtOpCodeTflLocalResponseNormalization: {
      litert::compiler::LocalResponseNormalizationOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      if (SetI(api, node, "radius", static_cast<int>(opts.radius)) !=
              kLiteRtStatusOk ||
          SetF(api, node, "bias", opts.bias) != kLiteRtStatusOk ||
          SetF(api, node, "alpha", opts.alpha) != kLiteRtStatusOk) {
        return kLiteRtStatusErrorRuntimeFailure;
      }
      return SetF(api, node, "beta", opts.beta);
    }

    // L2NormalizationOptions is empty; nothing to forward.
    case kLiteRtOpCodeTflL2Normalization:
      return kLiteRtStatusOk;

    // The remaining op options here are TensorType fields only, so they are
    // derived from the tensor element types through the litert::compiler
    // wrappers instead of compiler-context getters (none exist upstream).
    case kLiteRtOpCodeTflShape: {
      const litert::compiler::Op op(ctx, c_op);
      if (op.Outputs().size() != 1) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      return SetI(api, node, "out_type",
                  ToTfLiteType(op.Outputs()[0].ElementType()));
    }

    case kLiteRtOpCodeTflUnique: {
      const litert::compiler::Op op(ctx, c_op);
      // Outputs: {unique values, indices}; idx_out_type is the indices type.
      if (op.Outputs().size() != 2) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      return SetI(api, node, "idx_out_type",
                  ToTfLiteType(op.Outputs()[1].ElementType()));
    }

    case kLiteRtOpCodeTflArgMax:
    case kLiteRtOpCodeTflArgMin: {
      const litert::compiler::Op op(ctx, c_op);
      if (op.Outputs().size() != 1) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      return SetI(api, node, "output_type",
                  ToTfLiteType(op.Outputs()[0].ElementType()));
    }

    case kLiteRtOpCodeTflOneHot: {
      litert::compiler::OneHotOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "axis", static_cast<int>(opts.axis));
    }

    case kLiteRtOpCodeTflCast: {
      const litert::compiler::Op op(ctx, c_op);
      if (op.Inputs().size() != 1 || op.Outputs().size() != 1) {
        return kLiteRtStatusErrorInvalidArgument;
      }
      if (LiteRtStatus st = SetI(api, node, "in_data_type",
                                 ToTfLiteType(op.Inputs()[0].ElementType()));
          st != kLiteRtStatusOk) {
        return st;
      }
      return SetI(api, node, "out_data_type",
                  ToTfLiteType(op.Outputs()[0].ElementType()));
    }

    case kLiteRtOpCodeTflSplitV: {
      litert::compiler::SplitVOptions opts;
      if (const LiteRtStatus init_status = InitOpts(opts, ctx, c_op);
          init_status != kLiteRtStatusOk) {
        return init_status;
      }
      return SetI(api, node, "num_splits", static_cast<int>(opts.num_splits));
    }

    // Builtin options carry no scalar fields. TOPK k, GATHER_ND indices, and
    // NMS boxes/scores/iou are tensors, so there is nothing to SetParam.
    case kLiteRtOpCodeTflTopkV2:
    case kLiteRtOpCodeTflGatherNd:
    case kLiteRtOpCodeTflHardSwish:
    case kLiteRtOpCodeTflLogSoftmax:
    case kLiteRtOpCodeTflNonMaxSuppressionV4:
    case kLiteRtOpCodeTflNonMaxSuppressionV5:
      return kLiteRtStatusOk;

    case kLiteRtOpCodeTflDynamicUpdateSlice:
    case kLiteRtOpCodeShloDynamicUpdateSlice:
    case kLiteRtOpCodeTflReshape:
    default:
      break;
  }

  return kLiteRtStatusOk;
}
