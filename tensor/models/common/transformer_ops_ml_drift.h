/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// IWYU pragma: always_keep

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_OPS_ML_DRIFT_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_OPS_ML_DRIFT_H_

// Shared ML Drift GPU lowerings and shader utilities for the composite
// transformer operations in `transformer_ops_graph.h` (`SwiGluMlpGateUp`,
// `GqaQkvPrep`, `GqaSdpaGate`).

#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/backends/ml_drift/ml_drift_helpers.h"
#include "tensor/examples/ops/transformer/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/internal/graph.h"
#include "tensor/internal/mixin.h"
#include "tensor/models/common/transformer_ops_graph.h"

namespace litert::tensor::graph {

// Generic fixed-workgroup GPU operation with explicit grid and workgroup sizes.
//
// Kernels write their first destination tensor from a named variable
// (`args.out::type lrt_wv = ...; args.out.Write(lrt_wv, ...)`): ML Drift links
// elementwise consumers into that write by renaming its value to
// `<value>_final`, which does not compile for an expression value.
class FixedWorkgroupOp : public ::ml_drift::GPUOperation {
 public:
  FixedWorkgroupOp(::ml_drift::int3 grid_size, ::ml_drift::int3 wg_size)
      : fixed_grid_size_(grid_size), wg_size_(wg_size) {
    work_group_size_ = wg_size;
  }

  ::ml_drift::int3 GetGridSize() const override { return fixed_grid_size_; }

  std::vector<::ml_drift::int3> GetPossibleKernelWorkGroups(
      ::ml_drift::TuningType /*tuning_type*/,
      const ::ml_drift::GpuInfo& /*gpu_info*/,
      const ::ml_drift::KernelInfo& /*kernel_info*/) const override {
    return {wg_size_};
  }

  FixedWorkgroupOp(FixedWorkgroupOp&&) = default;
  FixedWorkgroupOp& operator=(FixedWorkgroupOp&&) = default;
  FixedWorkgroupOp(const FixedWorkgroupOp&) = delete;
  FixedWorkgroupOp& operator=(const FixedWorkgroupOp&) = delete;

 private:
  ::ml_drift::int3 fixed_grid_size_;
  ::ml_drift::int3 wg_size_;
};

// Rewrites `ucl::Wave*` intrinsics and `#pragma OPENCL EXTENSION ucl_wave_simd`
// to the target GPU API's subgroup/SIMD intrinsics (OpenCL, Metal, WebGPU,
// GLSL).
void ResolveWaveSimd(const ::ml_drift::GpuInfo& gpu_info, std::string* code);

// Returns true when `gpu_info` supports 32-lane wave/subgroup shuffles on
// `float4` / `half4` vectors.
bool SupportsWave32Vec4Shuffle(const ::ml_drift::GpuInfo& gpu_info);

// Returns true when `AddDecodeSdpaHead128` is safe on `gpu_info` (disabled on
// Qualcomm Adreno 7xx and Adreno 840/850 OpenCL where the compiler miscompiles
// the high-register 2-head-per-WG kernel).
bool SupportsDecodeSdpaHead128(const ::ml_drift::GpuInfo& gpu_info);

// Returns true when a kernel binding `num_storage_buffers` storage buffers
// exceeds the WebGPU per-shader-stage limit (the spec minimum is 8), so the
// caller must split it into several dispatches. Always false on non-WebGPU
// APIs.
bool ExceedsWebGpuStorageBufferLimit(const ::ml_drift::GpuInfo& gpu_info,
                                     int num_storage_buffers);

// Kernels of the token-grouped Sparse MoE expert projections (prefill).
struct GroupedMoeKernels {
  // Apple M5+ MetalPerformancePrimitives kernels for both projections.
  bool mpp = false;
  // Apple SIMD-group matrix kernels for the gate / up and down projections.
  bool wave_up = false;
  bool wave_down = false;
  // (token, slot) pairs per tile.
  int tile = 8;
};

// Chooses the token-grouped Sparse MoE kernels for `gpu_info` and the expert
// shapes; `int4_gate_up` / `int4_down` tell whether the gate / up and down
// experts are `kInt4Block32`. `LRT_MOE_WAVE=0` / `LRT_MOE_MPP=0` disable the
// Apple SIMD-group matrix / MetalPerformancePrimitives kernels.
GroupedMoeKernels SelectGroupedMoeKernels(const ::ml_drift::GpuInfo& gpu_info,
                                          bool int4_gate_up, bool int4_down,
                                          int hidden_size, int moe_inter);

#define LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(OpType) \
  template <>                                            \
  class OpMixin<OpType, MlDriftMixinTag>                 \
      : public MlDriftOperation {                        \
   public:                                               \
    absl::Status ToMlDrift(                              \
        const graph::Operation& op,                      \
        MlDriftBuildContext& ctx) const override;        \
  };

LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(SwiGluMlpGateUpOperation)
LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(GqaQkvPrepOperation)
LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(GqaSdpaGateOperation)
LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(CausalConv1dSiLUOperation)
LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(SparseMoeGatedMlpOperation)
LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(PerLayerInputPrepOperation)
LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(PleGateSliceMulOperation)
LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN(RmsNormResidualRmsNormOperation)

#undef LRT_TENSOR_DECLARE_COMMON_ML_DRIFT_MIXIN

}  // namespace litert::tensor::graph

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TRANSFORMER_OPS_ML_DRIFT_H_
