// Copyright 2024 Google LLC.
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
//
// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef ODML_LITERT_LITERT_VENDORS_QUALCOMM_COMPILER_QUANT_APPLY_H_
#define ODML_LITERT_LITERT_VENDORS_QUALCOMM_COMPILER_QUANT_APPLY_H_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_op_code.h"
#include "litert/vendors/qualcomm/compiler/quant_override_loader.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

namespace litert::qnn {

// Uniform affine quantization per the QNN fixed-point convention.
//   out[i] = clamp(round(in[i] / scale + zero_point), T_min, T_max)
template <typename T>
inline std::vector<T> QuantizeFloats(absl::Span<const float> floats,
                                     float scale,
                                     std::int32_t zero_point = 0) {
  const float lo = static_cast<float>(std::numeric_limits<T>::min());
  const float hi = static_cast<float>(std::numeric_limits<T>::max());
  std::vector<T> out(floats.size());
  for (std::size_t i = 0; i < floats.size(); ++i) {
    float v = std::round(floats[i] / scale + static_cast<float>(zero_point));
    // float(T::max()) may round up (e.g. int32 → 2^31); guard before cast.
    out[i] = v >= hi ? std::numeric_limits<T>::max()
                     : static_cast<T>(std::clamp(v, lo, hi));
  }
  return out;
}

// Per-channel variant: each element gets its own scale (zero_point = 0).
//   out[i] = clamp(round(in[i] / scales[i]), INT32_MIN, INT32_MAX)
inline std::vector<std::int32_t> QuantizeFloats(
    absl::Span<const float> floats, absl::Span<const float> scales) {
  const float lo =
      static_cast<float>(std::numeric_limits<std::int32_t>::min());
  const float hi =
      static_cast<float>(std::numeric_limits<std::int32_t>::max());
  std::vector<std::int32_t> out(floats.size());
  for (std::size_t i = 0; i < floats.size(); ++i) {
    float v = std::round(floats[i] / scales[i]);
    // float(INT32_MAX) rounds up to 2^31; guard before cast to avoid UB.
    out[i] = v >= hi ? std::numeric_limits<std::int32_t>::max()
                     : static_cast<std::int32_t>(std::clamp(v, lo, hi));
  }
  return out;
}

// Ops for which we derive bias quantization from act_scale * weight_scale when
// no explicit bias override is present. Input index conventions:
//   Conv2d / DepthwiseConv2d / FullyConnected: act=0, weight=1, bias=2
//   TransposeConv:                              weight=1, act=2, bias=3
struct BiasOpInfo {
  LiteRtOpCode op_code;
  size_t act_idx;
  size_t weight_idx;
  size_t bias_idx;
};
constexpr std::array<BiasOpInfo, 4> kBiasOps{{
    {kLiteRtOpCodeTflConv2d, 0, 1, 2},
    {kLiteRtOpCodeTflDepthwiseConv2d, 0, 1, 2},
    {kLiteRtOpCodeTflFullyConnected, 0, 1, 2},
    {kLiteRtOpCodeTflTransposeConv, 2, 1, 3},
}};

// Looks up tensor_name in enc_map and applies the encoding to wrapper.
// Must be called before ConvertOp; returns false if no match or null wrapper.
bool ApplyQuantOverride(
    const absl::flat_hash_map<std::string, QuantEncoding>& enc_map,
    absl::string_view tensor_name, ::qnn::TensorWrapper* wrapper);

// Derives bias_scale = act_scale * weight_scale and quantizes the bias buffer
// in-place, mirroring IrQuantizer's float-fallback when no explicit override.
void DeriveAndApplyBiasQuant(
    const std::vector<::qnn::TensorWrapperRef>& input_tensors, size_t act_idx,
    size_t weight_idx, size_t bias_idx);

}  // namespace litert::qnn

#endif  // ODML_LITERT_LITERT_VENDORS_QUALCOMM_COMPILER_QUANT_APPLY_H_
