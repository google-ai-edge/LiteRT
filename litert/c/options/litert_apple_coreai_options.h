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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_APPLE_COREAI_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_APPLE_COREAI_OPTIONS_H_

#include <stdbool.h>  // NOLINT: To use bool type in C

#include "litert/c/litert_common.h"

// C API for the opaque options consumed by the Apple CoreAI integration
// (vendors/apple_coreai). The options are attached to `LiteRtOptions` as an
// opaque options item whose identifier is
// `LrtAppleCoreAiOptionsGetIdentifier()` and whose payload is a flat `key =
// value` TOML document, like every other vendor options type in this directory.
//
// Payload format (version 1):
//   compute_unit = <int>              // LiteRtAppleCoreAiComputeUnit value.
//   model_cache_directory = "<path>"  // Absolute or relative directory path.
//   keep_model_cache = <bool>
//   use_runtime_owned_buffers = <bool>
//   use_borrowed_io = <bool>
// Only explicitly set fields are serialized. Readers ignore unknown keys, so
// later versions can add keys to the payload without breaking older readers
// (the payload is additive; new runtime knobs must be appended, never
// renumbered or renamed).
//
// Contract shared by all functions below:
//   * Ownership: an `LrtAppleCoreAiOptions` created by `LrtCreate*` must be
//     released with `LrtDestroyAppleCoreAiOptions`. Strings returned through
//     out-parameters are owned by the options object and stay valid until the
//     same field is set again or the object is destroyed. Payloads returned by
//     `LrtGetOpaqueAppleCoreAiOptionsData` are owned by the caller and must be
//     released with the returned deleter.
//   * Thread-safety: an options object is not synchronized; concurrent access
//     from multiple threads requires external synchronization.
//   * Status codes: functions return `kLiteRtStatusOk` on success and
//     `kLiteRtStatusErrorInvalidArgument` when a required pointer argument is
//     null, when an enum argument is out of range, or when a TOML payload
//     cannot be parsed. No other status codes are returned.
#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

LITERT_DEFINE_HANDLE(LrtAppleCoreAiOptions);

// Compute unit the CoreAI runtime should prefer when it specializes (compiles)
// a model for the current device. Mirrors `coreai.runtime.ComputeUnitKind`
// plus an `Auto` value that leaves the choice to the runtime.
//
// The numeric values are part of the serialized payload and must never be
// changed or reused.
typedef enum LiteRtAppleCoreAiComputeUnit {
  // Let the CoreAI runtime decide: the model is specialized with
  // `SpecializationOptions.default`, without a preferred compute unit.
  kLiteRtAppleCoreAiComputeUnitAuto = 0,
  // Prefer the CPU (`ComputeUnitKind.cpu()`).
  kLiteRtAppleCoreAiComputeUnitCpu = 1,
  // Prefer the GPU (`ComputeUnitKind.gpu()`).
  kLiteRtAppleCoreAiComputeUnitGpu = 2,
  // Prefer the Apple Neural Engine (`ComputeUnitKind.neural_engine()`).
  kLiteRtAppleCoreAiComputeUnitNeuralEngine = 3,
} LiteRtAppleCoreAiComputeUnit;

// The string identifier that discriminates Apple CoreAI options in an opaque
// options chain. The returned pointer has static storage duration.
const char* LrtAppleCoreAiOptionsGetIdentifier();

// Creates an options object with every field unset (defaults apply).
LiteRtStatus LrtCreateAppleCoreAiOptions(LrtAppleCoreAiOptions* options);

// Creates an options object from a TOML payload previously produced by
// `LrtGetOpaqueAppleCoreAiOptionsData`. A null or empty payload yields an
// options object with every field unset. Unknown keys are ignored. On a parse
// error no object is created and `*options` is set to null.
LiteRtStatus LrtCreateAppleCoreAiOptionsFromToml(
    const char* toml_payload, LrtAppleCoreAiOptions* options);

// Destroys an options object. Passing null is a no-op.
void LrtDestroyAppleCoreAiOptions(LrtAppleCoreAiOptions options);

// Serializes the options into the (identifier, payload, deleter) triple that
// `LiteRtCreateOpaqueOptions` expects. The payload is a NUL-terminated TOML
// string; see the payload format above.
LiteRtStatus LrtGetOpaqueAppleCoreAiOptionsData(
    LrtAppleCoreAiOptions options, const char** identifier, void** payload,
    void (**payload_deleter)(void*));

// RUNTIME OPTIONS /////////////////////////////////////////////////////////////

// Sets the preferred compute unit. Returns
// `kLiteRtStatusErrorInvalidArgument` for values outside the enum.
LiteRtStatus LrtAppleCoreAiOptionsSetComputeUnit(
    LrtAppleCoreAiOptions options, LiteRtAppleCoreAiComputeUnit compute_unit);

// Gets the preferred compute unit. Defaults to
// `kLiteRtAppleCoreAiComputeUnitAuto` when unset.
LiteRtStatus LrtAppleCoreAiOptionsGetComputeUnit(
    LrtAppleCoreAiOptions options, LiteRtAppleCoreAiComputeUnit* compute_unit);

// Sets the scratch directory under which the runtime extracts the CoreAI model
// bundles embedded in a LiteRT model. Despite its name, the directory is not a
// persistent cache: every model load writes a full copy of the bundle (the
// size of its weights) into a new `litert_coreai_XXXXXX` subdirectory, which
// is removed when the model is released. Subdirectories of a process that
// crashed or was killed stay behind and are not cleaned up by the runtime.
// The string is copied. A null pointer leaves the field unchanged; an empty
// string restores the default (the system temporary directory, which honors
// `TMPDIR`). Because the payload is a line-based TOML document, paths
// containing newline characters are rejected with
// `kLiteRtStatusErrorInvalidArgument`.
LiteRtStatus LrtAppleCoreAiOptionsSetModelCacheDirectory(
    LrtAppleCoreAiOptions options, const char* model_cache_directory);

// Gets the model cache directory. Yields an empty string when unset, meaning
// the runtime uses the system temporary directory. The returned pointer is
// owned by `options` (see the ownership contract above).
LiteRtStatus LrtAppleCoreAiOptionsGetModelCacheDirectory(
    LrtAppleCoreAiOptions options, const char** model_cache_directory);

// Sets whether the runtime retains the extracted `.aimodel` bundle on disk and
// keeps its specialized `.aimodelx` entry in `AIModelCache.default` after the
// model is released. When false (the default), the runtime removes the
// extracted bundle directory and evicts the specialized entry from
// `AIModelCache.default` when the model is destroyed. When true, the runtime
// extracts into a deterministic content-addressed subdirectory under
// `model_cache_directory` (or the system temporary directory) and preserves
// both the extracted bundle and the `AIModelCache.default` entry across process
// invocations.
// The runtime never deletes kept bundles; the app owns their cleanup and
// should clear the directory after upgrading LiteRT, since a new release may
// name its extractions differently and never reuse the old ones.
LiteRtStatus LrtAppleCoreAiOptionsSetKeepModelCache(
    LrtAppleCoreAiOptions options, bool keep_model_cache);

// Gets whether the extracted `.aimodel` bundle and `AIModelCache.default`
// specialization entry are retained after model destruction. Defaults to false
// when unset.
LiteRtStatus LrtAppleCoreAiOptionsGetKeepModelCache(
    LrtAppleCoreAiOptions options, bool* keep_model_cache);

// Sets whether the runtime advertises its own tensor buffer type
// (`kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer`, `IOSurface`-backed
// storage that CoreAI binds without a copy) ahead of host memory in the
// buffer requirements of every dispatch op. When true (the default), buffers
// created from the requirements are `IOSurface`-backed. When false, only host
// memory is advertised; buffers of the runtime's type are still accepted.
// Binding host memory makes CoreAI stage the tensor for the Neural Engine on
// every inference, which is slower and, for large tensors, grows the process
// memory footprint with every inference.
LiteRtStatus LrtAppleCoreAiOptionsSetUseRuntimeOwnedBuffers(
    LrtAppleCoreAiOptions options, bool use_runtime_owned_buffers);

// Gets whether runtime-owned buffers are advertised. Defaults to true when
// unset.
LiteRtStatus LrtAppleCoreAiOptionsGetUseRuntimeOwnedBuffers(
    LrtAppleCoreAiOptions options, bool* use_runtime_owned_buffers);

// Sets whether the runtime binds the input and output buffers of an inference
// directly (zero-copy views). When false, inputs are copied into
// runtime-allocated arrays before an inference and outputs are copied back
// after it. Even when true, the runtime falls back to copying when an output
// buffer overlaps an input or another output buffer.
LiteRtStatus LrtAppleCoreAiOptionsSetUseBorrowedIo(
    LrtAppleCoreAiOptions options, bool use_borrowed_io);

// Gets whether input and output buffers are bound directly. Defaults to true
// when unset.
LiteRtStatus LrtAppleCoreAiOptionsGetUseBorrowedIo(
    LrtAppleCoreAiOptions options, bool* use_borrowed_io);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_APPLE_COREAI_OPTIONS_H_
