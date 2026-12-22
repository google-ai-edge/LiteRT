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

// Invocations of the NVIDIA dispatch library that return before they
// complete.

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DEFERRED_RUN_C_API_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DEFERRED_RUN_C_API_H_

#include <stdint.h>

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Runtimes built from another LiteRT version look these functions up by name
// in the dispatch library and fall back when they do not find them. A change
// that breaks a function's arguments or the struct's layout gives the function
// a new name.

// Opens a scope on the calling thread. Until
// LiteRtDispatchNvidiaDeferEnd(), an invocation that the thread makes may
// return once its work is queued on the device, without waiting for it. Every
// later call into the dispatch library that can observe or change the
// contents of a buffer that such an invocation reads or writes, free one, or
// queue work on the device waits for the invocation first, so its outputs are
// complete wherever they can be seen. A device error of such an invocation is
// returned by the call that waits for it.
//
// Which invocations return early is the library's choice: one that does not
// qualify (e.g. with a host-memory input or output, or among the first of its
// context) completes before it returns, as without a scope.
//
// Returns kLiteRtStatusErrorRuntimeFailure, and opens nothing, if the thread
// has a scope open.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaDeferBegin(void);

// Waits for every invocation that returned early, and closes the calling
// thread's scope. Returns the first failure of such an invocation, or
// kLiteRtStatusErrorRuntimeFailure if the thread has no scope open.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaDeferEnd(void);

// What the scopes did in this process so far.
typedef struct {
  uint64_t scopes;                 // scopes opened
  uint64_t deferred_runs;          // invocations that returned early
  uint64_t joins;                  // waits asked for while one was pending,
                                   // and ends of scopes
  uint64_t joins_that_found_runs;  // of those, the ones that waited for one
} LiteRtDispatchNvidiaDeferStats;

// Returns kLiteRtStatusErrorInvalidArgument when `stats` is null.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchNvidiaGetDeferStats(LiteRtDispatchNvidiaDeferStats* stats);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DEFERRED_RUN_C_API_H_
