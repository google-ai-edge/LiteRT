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
//
// Device-to-device copy between NVIDIA CUDA tensor buffers through the NVIDIA
// dispatch library.

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TENSOR_BUFFER_COPY_C_API_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TENSOR_BUFFER_COPY_C_API_H_

#include <stddef.h>

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Runtimes built from another LiteRT version look this function up by name in
// the dispatch library and fall back when they do not find it. A change that
// breaks the function's arguments or the struct's layout gives the function a
// new name.

typedef struct {
  LiteRtTensorBuffer src;  // not owned
  size_t src_offset;       // bytes of the packed host representation
  LiteRtTensorBuffer dst;  // not owned
  size_t dst_offset;
  size_t size;             // bytes, > 0
} LiteRtDispatchNvidiaTensorBufferCopy;

// Copies each entry in array order from `src + src_offset` to
// `dst + dst_offset` on the device, without creating a host copy of any
// buffer. Ordered after earlier runs on the calling thread's session and
// before any work started after it returns. Any pending host write on a source
// or destination buffer is uploaded first, and the device copy of every
// destination becomes authoritative afterwards.
//
// Everything is validated before anything is written. On
// kLiteRtStatusErrorInvalidArgument or kLiteRtStatusErrorUnsupported nothing
// is modified. Returns kLiteRtStatusOk when `num_copies == 0`.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaCopyTensorBuffers(
    const LiteRtDispatchNvidiaTensorBufferCopy* copies, size_t num_copies);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TENSOR_BUFFER_COPY_C_API_H_
