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
#include <stdint.h>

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

// As LiteRtDispatchNvidiaCopyTensorBuffers: the same checks, the same errors,
// the same order. Returns once the copies are queued on the device, without
// waiting for them. Every later call into the dispatch library that can
// observe or change the contents of a buffer, free one, or queue work on the
// device waits for them first, so the copies are done wherever they can be
// seen. A device error of a queued copy is returned by the call that waits for
// it.
//
// Copies of a batch in which a buffer has a host write that has not reached
// the device yet are waited for, as by LiteRtDispatchNvidiaCopyTensorBuffers.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaCopyTensorBuffersAsync(
    const LiteRtDispatchNvidiaTensorBufferCopy* copies, size_t num_copies);

// Waits for every copy that LiteRtDispatchNvidiaCopyTensorBuffersAsync queued.
// Returns kLiteRtStatusOk when nothing is queued.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchNvidiaJoinTensorBufferCopies(void);

// What LiteRtDispatchNvidiaCopyTensorBuffersAsync did in this process so far.
typedef struct {
  uint64_t queued_calls;        // calls that returned without waiting
  uint64_t queued_copies;       // the entries of those calls
  uint64_t queued_bytes;        // the bytes of those entries
  uint64_t joins;               // waits for queued copies
  uint64_t joins_that_waited;   // of those, the copies were still running
  uint64_t blocking_fallbacks;  // calls that waited for their copies
} LiteRtDispatchNvidiaTensorBufferCopyStats;

// Returns kLiteRtStatusErrorInvalidArgument when `stats` is null.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaGetTensorBufferCopyStats(
    LiteRtDispatchNvidiaTensorBufferCopyStats* stats);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TENSOR_BUFFER_COPY_C_API_H_
