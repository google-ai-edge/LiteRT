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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PERSISTENT_WEIGHT_CACHE_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PERSISTENT_WEIGHT_CACHE_H_

// Shared `PersistentWeightCache` configuration and model-token helpers for ML
// Drift GPU runtime backends (OpenCL and Apple Metal).

#include <optional>
#include <string>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common::ml_drift_cache_internal {

// How ML Drift runtime backends load cached weights from
// `PersistentWeightCache`.
struct WeightCacheLoadMode {
  // Memory-maps the cached weights instead of reading them into host memory
  // (`LRT_WEIGHT_CACHE_MMAP=0`: read them).
  bool map_data = true;
  // Creates the GPU weight tensors over the mapped weights
  // (`LRT_WEIGHT_CACHE_ZERO_COPY=0` / `1`; default: GPUs where zero-copy
  // unified memory doesn't slow down inference — Apple, PowerVR, and Intel).
  bool zero_copy = false;
  // Checks the CRC32C of every byte of mapped weights, not just their ends
  // (`LRT_WEIGHT_CACHE_VERIFY=1`). Always on when not mapping.
  bool verify_all_bytes = false;
};

WeightCacheLoadMode GetWeightCacheLoadMode(const ml_drift::GpuInfo& gpu_info);

// Resolves the model identity token for `WeightCacheIdentifier`: uses
// `explicit_token` if non-empty, otherwise hashes `layout` and constant weights
// reachable from `output_handles` via
// `weight_cache_internal::HashDecoderLayoutAndWeights` (without materializing
// lazy buffers that expose `HasDeterministicRawHash()`).
std::string ResolveMlDriftWeightCacheModelToken(
    absl::string_view explicit_token, const DecoderLayout& layout,
    absl::Span<const TensorHandle> output_handles);

// Parsed base tensor identity of a `SparseMoeGatedMlp` packed weight descriptor
// key (`<base>:moe_q4_w:<RxC>`, `<base>:moe_q8b32_w:<RxC>`,
// `<base>:moe_i8_w:<RxC>`, or `<base>:moe_f_w:<dtype>:<RxC>`).
struct ParsedMoeWeightCacheKey {
  std::string base_name;
  bool is_quantized = true;
};

// If `key` is a `SparseMoeGatedMlp` packed weight descriptor key whose
// companion scale descriptor (for quantized modes) or dtype tag (for float
// mode) matches `expected_scale_type` according to `has_key`, returns its base
// tensor name and whether it is quantized; otherwise returns `std::nullopt`.
std::optional<ParsedMoeWeightCacheKey> ExtractCompleteMoeWeightBaseName(
    absl::string_view key, ml_drift::DataType expected_scale_type,
    absl::FunctionRef<bool(absl::string_view)> has_key);

// Process memory summary (`/proc/self/status` on Linux, empty elsewhere).
std::string ProcessMemorySummary();

}  // namespace litert::tensor::models::common::ml_drift_cache_internal

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_PERSISTENT_WEIGHT_CACHE_H_
