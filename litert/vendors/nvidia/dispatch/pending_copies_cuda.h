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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_COPIES_CUDA_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_COPIES_CUDA_H_

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/dispatch/pending_copies.h"

namespace litert::nvidia {

// The device calls of PendingCopies with CUDA. Kept apart from the dispatch
// library so that a test without TensorRT runs the calls the library makes.
inline PendingCopies::Ops CudaPendingCopyOps() {
  PendingCopies::Ops ops;
  ops.get_device = [](int* device) -> int { return cudaGetDevice(device); };
  ops.set_device = [](int device) -> int { return cudaSetDevice(device); };
  ops.synchronize_null_stream = []() -> int {
    return cudaStreamSynchronize(nullptr);
  };
  ops.null_stream_busy = []() -> bool {
    const cudaError_t status = cudaStreamQuery(nullptr);
    if (status != cudaSuccess) {
      // cudaErrorNotReady is the answer, not an error to leave behind.
      static_cast<void>(cudaGetLastError());
    }
    return status == cudaErrorNotReady;
  };
  ops.submit_null_stream = []() {
    // Under WDDM, launches wait in a batch until a call like this one.
    if (cudaStreamQuery(nullptr) != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
    }
  };
  return ops;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PENDING_COPIES_CUDA_H_
