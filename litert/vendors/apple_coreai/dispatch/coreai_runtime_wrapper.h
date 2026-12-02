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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_COREAI_RUNTIME_WRAPPER_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_COREAI_RUNTIME_WRAPPER_H_

#include <stddef.h>

// C ABI between the C++ LiteRT dispatch layer and the Swift CoreAI runtime
// wrapper (`coreai_runtime_wrapper.swift`).
//
// Ownership and error contract:
//   * Opaque handles (`CoreAiModelHandle`, `CoreAiFunctionHandle`,
//     `CoreAiBufferHandle`) returned by `CoreAi*Load*` / `CoreAi*Create` /
//     `CoreAiOwnedBufferView` are owned by the caller and must be released with
//     the corresponding `CoreAi*Destroy` function. Passing null to a destroy
//     function is a no-op.
//   * Whenever a function fails (returns null or a non-zero status) and
//     `error_msg` is non-null, `*error_msg` is set to a `malloc`-allocated,
//     NUL-terminated UTF-8 string that the caller must release with `free()`.
//     On success, `*error_msg` is set to null. Passing a null `error_msg` is
//     permitted when the caller does not need the message.
//
// Threading contract:
//   * The dispatch layer calls these functions concurrently from several
//     threads, sharing model and buffer handles between calls, but never uses
//     one function handle in two calls at once and never destroys a handle
//     while another call uses it.
//   * `CoreAiModelLoad` and `CoreAiFunctionRunBuffers` wait for asynchronous
//     CoreAI work and block the calling thread until it finishes. The Swift
//     wrapper runs that work on a dedicated dispatch queue rather than on the
//     Swift cooperative thread pool, so blocked callers never starve it. Do not
//     call these two functions from Swift concurrency code (an `async`
//     function, a task or an actor): the blocked cooperative thread would be
//     unavailable to every other task for the duration of the call.
#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef void* CoreAiModelHandle;
typedef void* CoreAiFunctionHandle;
typedef void* CoreAiBufferHandle;

// Loads the bundle at `path_utf8`: a portable `.aimodel` or a `.aimodelc`
// compiled by `coreai-build` for this device. `compute_unit`
// is a `LiteRtAppleCoreAiComputeUnit` value: `0` (Auto) specializes with
// CoreAI's default options, `1` (CPU) restricts execution to the CPU, `2`
// (GPU) and `3` (NeuralEngine) set the preferred compute unit.
// When `keep_model_cache` is `0`, `CoreAiModelDestroy` evicts the specialized
// `.aimodelx` entry from `AIModelCache.default`; when non-zero, the entry is
// retained in `AIModelCache.default` for subsequent loads.
CoreAiModelHandle CoreAiModelLoad(const char* path_utf8, int compute_unit,
                                  int keep_model_cache, const char** error_msg);
void CoreAiModelDestroy(CoreAiModelHandle model);

// Loads a stateless inference function named `function_name` from `model`.
CoreAiFunctionHandle CoreAiModelLoadFunction(CoreAiModelHandle model,
                                             const char* function_name,
                                             const char** error_msg);
void CoreAiFunctionDestroy(CoreAiFunctionHandle function);

// Reflection queries over the loaded CoreAI function descriptor. Note that
// CoreAI function descriptors do not preserve TFLite positional port order;
// the C++ dispatch layer uses the LCAI manifest's `LcaiFunctionSpec` for
// positional ordering when present and uses these queries to cross-check port
// names and counts.
int CoreAiFunctionGetNumInputs(CoreAiFunctionHandle function);
int CoreAiFunctionGetInputName(CoreAiFunctionHandle function, int index,
                               char* name_buf, int max_len);
int CoreAiFunctionGetNumOutputs(CoreAiFunctionHandle function);
int CoreAiFunctionGetOutputName(CoreAiFunctionHandle function, int index,
                                char* name_buf, int max_len);

// Creates a descriptor over caller-owned dense host memory. `rank == 0`
// denotes a scalar; a shape containing `0` requires no storage. The caller
// must keep `data_ptr` alive for the lifetime of the descriptor.
CoreAiBufferHandle CoreAiBufferCreate(const int* shape, int rank,
                                      const char* dtype, void* data_ptr,
                                      size_t capacity, const char** error_msg);
void CoreAiBufferDestroy(CoreAiBufferHandle buffer);

// Creates a descriptor backed by runtime-owned storage (`IOSurface` on Apple
// platforms, falling back to 64-byte aligned host memory). Views created via
// `CoreAiOwnedBufferView` independently retain the underlying storage.
CoreAiBufferHandle CoreAiOwnedBufferCreate(const int* shape, int rank,
                                           const char* dtype, size_t capacity,
                                           const char** error_msg);
CoreAiBufferHandle CoreAiOwnedBufferView(CoreAiBufferHandle buffer,
                                         const int* shape, int rank,
                                         const char* dtype, size_t byte_offset,
                                         size_t capacity,
                                         const char** error_msg);

// CPU lock/unlock pairs may nest. Inference and `CoreAiOwnedBufferClear`
// reject CPU-locked storage; CPU locking rejects storage that is in use by an
// in-flight inference. `mode` uses `LiteRtTensorBufferLockMode` values.
int CoreAiOwnedBufferLock(CoreAiBufferHandle buffer, int mode, void** pointer,
                          const char** error_msg);
int CoreAiOwnedBufferUnlock(CoreAiBufferHandle buffer, const char** error_msg);
int CoreAiOwnedBufferClear(CoreAiBufferHandle buffer, const char** error_msg);

// Returns `1` for `IOSurface`-backed owned storage, `0` for aligned host
// fallback owned storage, and `-1` for a borrowed buffer handle.
int CoreAiOwnedBufferStorageKind(CoreAiBufferHandle buffer);

// Synchronously executes `function` with the named input and output buffers.
// When `use_borrowed_io` is non-zero and no output buffer overlaps an input or
// another output buffer, the wrapper binds zero-copy `NDArray.RawView` /
// `NDArray.MutableRawView` views (preserving `IOSurface` identity when
// backed by `IOSurface`); otherwise inputs are copied before execution and
// outputs are copied back after completion.
int CoreAiFunctionRunBuffers(CoreAiFunctionHandle function,
                             const char* const* input_names,
                             const CoreAiBufferHandle* inputs, int num_inputs,
                             const char* const* output_names,
                             const CoreAiBufferHandle* outputs, int num_outputs,
                             int use_borrowed_io, const char** error_msg);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_APPLE_COREAI_DISPATCH_COREAI_RUNTIME_WRAPPER_H_
