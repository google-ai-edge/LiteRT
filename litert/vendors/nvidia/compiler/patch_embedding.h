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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PATCH_EMBEDDING_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PATCH_EMBEDDING_H_

#include <cstdint>

#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_tfl_types.h"
#include "litert/cc/litert_element_type.h"
#include "litert/compiler/cc/litert_model.h"

// Recognizes the patch embedding of a vision transformer: the CONV_2D that
// cuts an image, a graph input, into non-overlapping patches and projects each
// of them with constant float weights (kernel == stride, VALID padding, an
// image that is a whole number of patches). It is the first op of such a
// graph; left on the CPU it is one more boundary in front of the engine.
//
// A plain predicate over the graph, without TensorRT or CUDA, so that a host
// test holds it.
namespace litert::nvidia {

namespace patch_embedding_internal {

// FLOAT32 without quantization parameters.
inline bool IsPlainFloat32(const litert::compiler::Tensor& tensor) {
  return tensor.ElementType() == litert::ElementType::Float32 &&
         tensor.QTypeId() == kLiteRtQuantizationNone;
}

}  // namespace patch_embedding_internal

// Whether `op` is a CONV_2D over non-overlapping patches of a graph input:
//  - 2 or 3 inputs and 1 output; the image is a graph input, the filter and
//    the bias (if any) are constants; all of them and the output are FLOAT32
//    and unquantized;
//  - static shapes: image [N, H, W, C], filter [O, KH, KW, C] with KH >= 2
//    and KW >= 2, H and W multiples of KH and KW, output
//    [N, H / KH, W / KW, O];
//  - VALID padding, strides equal to the kernel, no dilation and no fused
//    activation.
inline bool IsPatchEmbeddingConv2d(const litert::compiler::Op& op) {
  using patch_embedding_internal::IsPlainFloat32;
  if (op.Code() != kLiteRtOpCodeTflConv2d) {
    return false;
  }
  const auto inputs = op.Inputs();
  const auto outputs = op.Outputs();
  if (inputs.size() < 2 || inputs.size() > 3 || outputs.size() != 1) {
    return false;
  }
  const auto& image = inputs[0];
  const auto& filter = inputs[1];
  const auto& patches = outputs[0];
  if (!image.IsSubgraphInput() || !IsPlainFloat32(image) ||
      !filter.HasWeights() || !IsPlainFloat32(filter) ||
      !IsPlainFloat32(patches)) {
    return false;
  }
  if (inputs.size() == 3 &&
      (!inputs[2].HasWeights() || !IsPlainFloat32(inputs[2]))) {
    return false;
  }

  // The types stay in locals: the dimensions below are views into them.
  const auto image_type = image.RankedTensorType();
  const auto filter_type = filter.RankedTensorType();
  const auto patches_type = patches.RankedTensorType();
  if (!image_type || !filter_type || !patches_type) {
    return false;
  }
  const auto in = image_type->Layout().Dimensions();       // [N, H, W, C]
  const auto kernel = filter_type->Layout().Dimensions();  // [O, KH, KW, C]
  const auto out = patches_type->Layout().Dimensions();    // [N, OH, OW, O]
  if (in.size() != 4 || kernel.size() != 4 || out.size() != 4) {
    return false;
  }
  for (const auto& dims : {in, kernel, out}) {
    for (const int32_t dim : dims) {
      if (dim <= 0) {
        return false;
      }
    }
  }
  const int32_t kernel_h = kernel[1];
  const int32_t kernel_w = kernel[2];
  if (kernel_h < 2 || kernel_w < 2 || kernel[3] != in[3] ||
      in[1] % kernel_h != 0 || in[2] % kernel_w != 0 || out[0] != in[0] ||
      out[1] != in[1] / kernel_h || out[2] != in[2] / kernel_w ||
      out[3] != kernel[0]) {
    return false;
  }

  const LiteRtCompilerContext* ctx = op.ctx();
  if (ctx == nullptr) {
    return false;
  }
  uint32_t padding = litert::kPaddingSame;
  uint32_t activation = litert::kActivationFunctionTypeRelu;
  int32_t stride_h = 0;
  int32_t stride_w = 0;
  int32_t dilation_h = 0;
  int32_t dilation_w = 0;
  if (ctx->get_conv_2d_padding_option(op.Get(), &padding) != kLiteRtStatusOk ||
      ctx->get_conv_2d_stride_h_option(op.Get(), &stride_h) !=
          kLiteRtStatusOk ||
      ctx->get_conv_2d_stride_w_option(op.Get(), &stride_w) !=
          kLiteRtStatusOk ||
      ctx->get_conv_2d_dilation_h_option(op.Get(), &dilation_h) !=
          kLiteRtStatusOk ||
      ctx->get_conv_2d_dilation_w_option(op.Get(), &dilation_w) !=
          kLiteRtStatusOk ||
      ctx->get_conv_2d_fused_activation_option(op.Get(), &activation) !=
          kLiteRtStatusOk) {
    return false;
  }
  return padding == litert::kPaddingValid &&
         activation == litert::kActivationFunctionTypeNone &&
         stride_h == kernel_h && stride_w == kernel_w && dilation_h == 1 &&
         dilation_w == 1;
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_PATCH_EMBEDDING_H_
