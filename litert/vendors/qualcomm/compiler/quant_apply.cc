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

#include "litert/vendors/qualcomm/compiler/quant_apply.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "QnnTypes.h"  // from @qairt
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_logging.h"
#include "litert/vendors/qualcomm/compiler/quant_override_loader.h"
#include "litert/vendors/qualcomm/core/wrappers/quantize_params_wrapper.h"
#include "litert/vendors/qualcomm/core/wrappers/tensor_wrapper.h"

namespace litert::qnn {

bool ApplyQuantOverride(
    const absl::flat_hash_map<std::string, QuantEncoding>& enc_map,
    absl::string_view tensor_name, ::qnn::TensorWrapper* wrapper) {
  if (wrapper == nullptr) return false;
  auto it = enc_map.find(tensor_name);
  if (it == enc_map.end()) return false;

  const QuantEncoding& enc = it->second;
  wrapper->GetQuantParams() =
      ::qnn::ScaleOffsetQuantizeParamsWrapper(enc.scale, enc.zero_point);

  // For static float32 weight tensors, quantize the buffer in-place before
  // calling SetDataType so that clientBuf.dataSize stays consistent.
  if (wrapper->IsTensorStatic() && wrapper->IsF32()) {
    auto float_data = wrapper->GetTensorData<float>();
    if (float_data.has_value()) {
      if (enc.data_type == QNN_DATATYPE_SFIXED_POINT_8) {
        auto q = QuantizeFloats<std::int8_t>(*float_data, enc.scale,
                                             enc.zero_point);
        wrapper->SetDataType(enc.data_type);
        wrapper->SetTensorData<std::int8_t>(absl::MakeSpan(q));
      } else if (enc.data_type == QNN_DATATYPE_SFIXED_POINT_16) {
        auto q = QuantizeFloats<std::int16_t>(*float_data, enc.scale,
                                              enc.zero_point);
        wrapper->SetDataType(enc.data_type);
        wrapper->SetTensorData<std::int16_t>(absl::MakeSpan(q));
      } else if (enc.data_type == QNN_DATATYPE_UFIXED_POINT_8) {
        auto q = QuantizeFloats<std::uint8_t>(*float_data, enc.scale,
                                              enc.zero_point);
        wrapper->SetDataType(enc.data_type);
        wrapper->SetTensorData<std::uint8_t>(absl::MakeSpan(q));
      } else if (enc.data_type == QNN_DATATYPE_UFIXED_POINT_16) {
        auto q = QuantizeFloats<std::uint16_t>(*float_data, enc.scale,
                                               enc.zero_point);
        wrapper->SetDataType(enc.data_type);
        wrapper->SetTensorData<std::uint16_t>(absl::MakeSpan(q));
      } else if (enc.data_type == QNN_DATATYPE_SFIXED_POINT_32) {
        auto q = QuantizeFloats<std::int32_t>(*float_data, enc.scale,
                                              enc.zero_point);
        wrapper->SetDataType(enc.data_type);
        wrapper->SetTensorData<std::int32_t>(absl::MakeSpan(q));
      }
    }
  } else {
    // Activations carry no embedded weight buffer — QNN owns the memory.
    wrapper->SetDataType(enc.data_type);
  }
  // Flush the updated quantize_params_ into the underlying QNN tensor struct.
  // GetQuantParams() returns a mutable reference but does not auto-sync.
  wrapper->SyncQuantParams();
  return true;
}

void DeriveAndApplyBiasQuant(
    const std::vector<::qnn::TensorWrapperRef>& input_tensors, size_t act_idx,
    size_t weight_idx, size_t bias_idx) {
  if (bias_idx >= input_tensors.size()) return;

  ::qnn::TensorWrapper& act_tensor = input_tensors[act_idx].get();
  ::qnn::TensorWrapper& weight_tensor = input_tensors[weight_idx].get();
  ::qnn::TensorWrapper& bias_tensor = input_tensors[bias_idx].get();

  // Bias must be static float32 and not yet quantized.
  if (!bias_tensor.IsTensorStatic() || !bias_tensor.IsF32()) return;
  // Activation must have a per-tensor quant encoding (scale known).
  if (!act_tensor.IsPerTensorQuant()) {
    LITERT_LOG(LITERT_INFO,
               "DeriveAndApplyBiasQuant: skipping '%s' — act tensor '%s' "
               "IsPerTensorQuant=%d IsQuant=%d dtype=%d",
               bias_tensor.GetName().c_str(), act_tensor.GetName().c_str(),
               (int)act_tensor.IsPerTensorQuant(), (int)act_tensor.IsQuant(),
               (int)act_tensor.GetDataType());
    return;
  }
  // Weight must be quantized (per-tensor or per-channel).
  if (!weight_tensor.IsQuant()) return;

  const float act_scale =
      std::get<::qnn::ScaleOffsetQuantizeParamsWrapper>(
          act_tensor.GetQuantParams())
          .GetScale();

  auto fd = bias_tensor.GetTensorData<float>();
  if (!fd.has_value()) return;
  const std::vector<float> float_vals(fd->begin(), fd->end());
  const size_t n = float_vals.size();

  std::vector<std::int32_t> q32(n);

  if (weight_tensor.IsPerChannelQuant()) {
    // Per-channel: bias_scale[i] = act_scale * weight_scale[i]
    const std::vector<float> weight_scales =
        std::get<::qnn::AxisScaleOffsetQuantizeParamsWrapper>(
            weight_tensor.GetQuantParams())
            .GetScales();
    if (weight_scales.size() != n) {
      LITERT_LOG(LITERT_WARNING,
                 "DeriveAndApplyBiasQuant: weight per-channel count (%zu) != "
                 "bias elements (%zu), skipping '%s'",
                 weight_scales.size(), n, bias_tensor.GetName().c_str());
      return;
    }
    std::vector<float> bias_scales(n);
    std::vector<std::int32_t> bias_zero_points(n, 0);
    for (size_t i = 0; i < n; ++i) bias_scales[i] = act_scale * weight_scales[i];
    q32 = QuantizeFloats(absl::MakeSpan(float_vals), absl::MakeSpan(bias_scales));
    bias_tensor.GetQuantParams() = ::qnn::AxisScaleOffsetQuantizeParamsWrapper(
        0, absl::MakeSpan(bias_scales), absl::MakeSpan(bias_zero_points));
  } else {
    // Per-tensor: bias_scale = act_scale * weight_scale
    const float weight_scale =
        std::get<::qnn::ScaleOffsetQuantizeParamsWrapper>(
            weight_tensor.GetQuantParams())
            .GetScale();
    const float bias_scale = act_scale * weight_scale;
    q32 = QuantizeFloats<std::int32_t>(absl::MakeSpan(float_vals), bias_scale);
    bias_tensor.GetQuantParams() =
        ::qnn::ScaleOffsetQuantizeParamsWrapper(bias_scale, /*zero_point=*/0);
  }

  bias_tensor.SetDataType(QNN_DATATYPE_SFIXED_POINT_32);
  bias_tensor.SetTensorData<std::int32_t>(absl::MakeSpan(q32));
  bias_tensor.SyncQuantParams();
  LITERT_LOG(LITERT_INFO,
             "DeriveAndApplyBiasQuant: derived int32 bias encoding for '%s'",
             bias_tensor.GetName().c_str());
}

}  // namespace litert::qnn
