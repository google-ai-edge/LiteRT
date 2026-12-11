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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_PREFILL_TILED_QUANTIZED_FC_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_PREFILL_TILED_QUANTIZED_FC_H_

#include <optional>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift

namespace litert::tensor {

// Adds a 2D `__local` shared-memory outer-product tiled quantized
// `FullyConnected` operation (`INT2`, `INT4`, or `INT8`, per-channel or
// blockwise, linear buffer or 2D texture weights) for multi-token prefill
// (`total_spatial >= 32`) on GPUs (skipping Apple FP16 and Adreno in auto
// mode) where ML Drift otherwise falls back to runtime
// `weights_convert_*_to_float` + `conv_generic`.
//
// Fuses weight dequantization into cooperative `__local` staging (zero
// intermediate weight buffer and single dispatch per projection) while
// preserving ML Drift's elementwise epilogue fusion contract (`res_value` ->
// `dst_tensor.Write`). Controlled by `LRT_PREFILL_TILED_FC=0|1`.
// Returns `std::nullopt` if the op is not eligible or disabled.
std::optional<::ml_drift::GpuModelBuilder::TensorHandle>
TryAddPrefillTiledQuantizedFullyConnected(
    ::ml_drift::GpuModelBuilder* builder,
    const ::ml_drift::GpuModelBuilder::TensorHandle& src,
    const ::ml_drift::GpuModelBuilder::Weights& weights,
    const ::ml_drift::GpuModelBuilder::TensorHandle* biases,
    absl::string_view op_name);

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_BACKENDS_ML_DRIFT_PREFILL_TILED_QUANTIZED_FC_H_
