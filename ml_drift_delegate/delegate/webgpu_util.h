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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_UTIL_H_

#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift

namespace litert::ml_drift {

// Ticks a native Dawn WebGPU device to flush pending callbacks and reclaim
// deferred GPU memory. No-op on Emscripten or when `device` is null.
inline void TickDevice(const wgpu::Device& device) {
#if !defined(__EMSCRIPTEN__)
  if (device) {
    device.Tick();
  }
#else
  (void)device;
#endif
}

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_UTIL_H_
