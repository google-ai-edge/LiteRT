// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_CUSTOM_TRANSFORMATIONS_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_CUSTOM_TRANSFORMATIONS_H_

#include <cstdint>
#include <functional>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/ir_model.h"  // from @ml_drift
#include "ml_drift/common/model.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/delegate_options.h"
#include "ml_drift_delegate/tflite/shared_const_tensor_map.h"
#include "tflite/c/common.h"

namespace litert::ml_drift {

// Optional target-device and tensor-storage context passed to
// `ApplyCustomTransformations` so backend- and storage-sensitive fusions only
// fire when supported.
struct CustomTransformationsContext {
  // Target GPU device info. When null, backend-specific guards are skipped.
  const ::ml_drift::GpuInfo* gpu_info = nullptr;
  // Reports whether the TFLite tensor at `tflite_tensor_idx` will be allocated
  // with `TensorStorageType::kBuffer`. When null, buffer-storage guards are
  // skipped.
  std::function<bool(int tflite_tensor_idx)> is_buffer_storage_tensor = nullptr;
  // Optional TFLite context, shared-constant map, and external-weight host
  // byte reader for graph passes that need to read (and release when orphaned)
  // shared or externalized constant weight tensors.
  TfLiteContext* tflite_context = nullptr;
  SharedConstTensorsMap* shared_tensors = nullptr;
  std::function<absl::Span<const uint8_t>(int tflite_tensor_idx)>
      read_external_weight_bytes = nullptr;
};

// Applies custom graph transformations and fusions for the LiteRT delegate,
// controlled by delegate options and target backend/storage context.
absl::Status ApplyCustomTransformations(
    ::ml_drift::GraphFloat32* graph, const MlDriftDelegateOptions& options,
    const CustomTransformationsContext& context = {});

// Applies custom graph transformations and fusions for the LiteRT delegate
// (`IrModel` path), controlled by delegate options and target backend/storage
// context.
absl::Status ApplyCustomTransformations(
    ::ml_drift::ir::IrModel* ir_model, const MlDriftDelegateOptions& options,
    const CustomTransformationsContext& context = {});

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_COMPOSITE_CUSTOM_TRANSFORMATIONS_H_
