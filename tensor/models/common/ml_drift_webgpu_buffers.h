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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_WEBGPU_BUFFERS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_WEBGPU_BUFFERS_H_

// Checked creation of the WebGPU buffers and bind groups of the ML Drift
// WebGPU runtime backend's helper kernels.
//
// Under native Dawn, `wgpu::Device::CreateBuffer` (without
// `mappedAtCreation`) and `wgpu::Device::CreateBindGroup` don't return null
// when they fail (out of memory, a size above the device limits, a
// validation error): they return error objects and report the error to the
// device's uncaptured error callback. These helpers check the device limits
// up front and the device's error count after creating the objects.

#include <cstdint>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/webgpu/environment.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift

namespace litert::tensor::models::common::ml_drift_webgpu_internal {

// A buffer to create; `size` is rounded up to a multiple of 4 (at least 4).
struct BufferSpec {
  wgpu::BufferUsage usage = wgpu::BufferUsage::None;
  uint64_t size = 0;
};

// Creates one buffer per `specs[i]` and moves it into `*targets[i]`, all or
// nothing: when a size exceeds the device's limits, or the device reports an
// error while creating the buffers, returns `ResourceExhaustedError` and
// leaves every `*targets[i]` unchanged.
absl::Status ReplaceBuffers(const ml_drift::webgpu::Environment& env,
                            absl::Span<const BufferSpec> specs,
                            absl::Span<wgpu::Buffer* const> targets);

// Creates a single buffer, like `ReplaceBuffers`.
absl::StatusOr<wgpu::Buffer> CreateCheckedBuffer(
    const ml_drift::webgpu::Environment& env, const BufferSpec& spec);

// A bind group of whole `buffers`, at bindings 0..n-1 of group 0 of
// `pipeline`. Fails for a null buffer, or when the device reports an error
// while creating it.
absl::StatusOr<wgpu::BindGroup> MakeBindGroup(
    const ml_drift::webgpu::Environment& env,
    const wgpu::ComputePipeline& pipeline,
    absl::Span<const wgpu::Buffer> buffers);

}  // namespace litert::tensor::models::common::ml_drift_webgpu_internal

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_ML_DRIFT_WEBGPU_BUFFERS_H_
