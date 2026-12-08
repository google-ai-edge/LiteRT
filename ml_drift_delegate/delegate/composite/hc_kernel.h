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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_KERNEL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_KERNEL_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift

namespace litert::ml_drift {

// Hyper-connection (HC) fused residual mixer ops produced by `FuseHcOps`.
//
//   odml.hc_norm(h)                  -> grouped RMSNorm(h) * weight -> flat
//   odml.hc_scaled_swish_slice(x)    -> silu(x[..., :size] * scale)
//   odml.hc_mix_mean(up, normed)     -> mean_c sigmoid(up_c) * normed_c
//   odml.hc_inject_add(h, sub, src)  -> h + sub * gate_scale *
//                                       sigmoid(src[off+c] * scale)
//   odml.hc_inject_add_norm(h, sub, src) -> (h_next, grouped RMSNorm(h_next)*w)
inline constexpr char kHcNormType[] = "odml.hc_norm";
inline constexpr char kHcScaledSwishSliceType[] = "odml.hc_scaled_swish_slice";
inline constexpr char kHcMixMeanType[] = "odml.hc_mix_mean";
inline constexpr char kHcInjectAddType[] = "odml.hc_inject_add";
inline constexpr char kHcInjectAddNormType[] = "odml.hc_inject_add_norm";

bool IsHcOpName(absl::string_view name);

struct HcAttributes {
  int32_t hc_count = 0;
  float epsilon = 1e-6f;
  // `odml.hc_scaled_swish_slice`: number of leading channels kept.
  int32_t size = 0;
  // Logit scale of `odml.hc_scaled_swish_slice` and `odml.hc_inject_add*`.
  float scale = 1.0f;
  // `odml.hc_inject_add*`: first inject logit channel in `inject_src`, and
  // multiplier applied to sigmoid(logit * scale) (2.0f in Qwen4).
  int32_t inject_offset = 0;
  float gate_scale = 2.0f;
  // Effective per-stream RMSNorm scale weight of length `hc_count * D` for
  // `odml.hc_norm` and `odml.hc_inject_add_norm`.
  std::vector<float> weight;
};

// Grouped RMSNorm:
//   src:    BHWC(S, 1, hc_count, D) (grouped) or BHWC(1, 1, S, hc_count * D)
//   weight: BHWC(1, 1, 1, hc_count * D)
//   dst:    BHWC(1, 1, S, hc_count * D)
// One workgroup per (token, stream).
std::unique_ptr<::ml_drift::GPUOperation> CreateHcNormOp(
    const ::ml_drift::TensorDescriptor& src_desc,
    const ::ml_drift::TensorDescriptor& weight_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int hc_count, float epsilon);

// `dst = silu(src[..., :dst_channels] * scale)`.
//   src: BHWC(1, 1, S, K), dst: BHWC(1, 1, S, M) with M <= K and M % 4 == 0.
std::unique_ptr<::ml_drift::GPUOperation> CreateHcScaledSwishSliceOp(
    const ::ml_drift::TensorDescriptor& src_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, float scale);

// `dst[t, d] = mean_c sigmoid(up[t, c*D + d]) * normed[t, c*D + d]`.
//   up, normed: BHWC(1, 1, S, hc_count * D), dst: BHWC(1, 1, S, D).
std::unique_ptr<::ml_drift::GPUOperation> CreateHcMixMeanOp(
    const ::ml_drift::TensorDescriptor& up_desc,
    const ::ml_drift::TensorDescriptor& normed_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int hc_count);

// `dst[t, c, d] = h[t, c, d] + sub[t, d] * gate_scale *
//                 sigmoid(inject_src[t, inject_offset + c] * scale)`.
//   h, dst:     BHWC(S, 1, hc_count, D)
//   sub:        BHWC(1, 1, S, D)
//   inject_src: BHWC(1, 1, S, K)
std::unique_ptr<::ml_drift::GPUOperation> CreateHcInjectAddOp(
    const ::ml_drift::TensorDescriptor& h_desc,
    const ::ml_drift::TensorDescriptor& sub_desc,
    const ::ml_drift::TensorDescriptor& inject_src_desc,
    const ::ml_drift::TensorDescriptor& dst_desc, int hc_count,
    int inject_offset, float scale, float gate_scale);

// Fused `hc_inject_add` + `hc_norm`:
//   h_next[t, c, d] = h[t, c, d] + sub[t, d] * gate_scale *
//                     sigmoid(inject_src[t, inject_offset + c] * scale)
//   norm_out[t, c*D + d] = RMSNorm_d(h_next[t, c, :]) * weight[c*D + d]
//   h, h_next:  BHWC(S, 1, hc_count, D)
//   sub:        BHWC(1, 1, S, D)
//   inject_src: BHWC(1, 1, S, K)
//   weight:     BHWC(1, 1, 1, hc_count * D)
//   norm_out:   BHWC(1, 1, S, hc_count * D)
std::unique_ptr<::ml_drift::GPUOperation> CreateHcInjectAddNormOp(
    const ::ml_drift::TensorDescriptor& h_desc,
    const ::ml_drift::TensorDescriptor& sub_desc,
    const ::ml_drift::TensorDescriptor& inject_src_desc,
    const ::ml_drift::TensorDescriptor& weight_desc,
    const ::ml_drift::TensorDescriptor& h_next_desc,
    const ::ml_drift::TensorDescriptor& norm_out_desc, int hc_count,
    int inject_offset, float scale, float gate_scale, float epsilon);

absl::Status CreateHcFromNode(const std::vector<::ml_drift::Value*>& inputs,
                              const std::vector<::ml_drift::Value*>& outputs,
                              const ::ml_drift::Node& node,
                              ::ml_drift::GpuModelBuilder* model_builder);

absl::Status CreateHcFromIrOp(
    const std::vector<const ::ml_drift::ir::IrTensor*>& inputs,
    const std::vector<const ::ml_drift::ir::IrTensor*>& outputs,
    const ::ml_drift::ir::IrOp& node,
    ::ml_drift::GpuModelBuilder* model_builder);

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_HC_KERNEL_H_
