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

// The C API of the weight streaming options: how a compiled model streams the
// weights that it does not keep resident (banks of expert records that a
// backend reads from storage while the model runs).
//
// The options travel to the runtime and to accelerators as opaque options:
//
//   LrtWeightStreamingOptions* options = nullptr;
//   LITERT_ASSERT_OK(LrtCreateWeightStreamingOptions(&options));
//   LITERT_ASSERT_OK(LrtSetWeightStreamingOptionsIoThreads(options, 2));
//   const char* identifier;
//   void* payload;
//   void (*payload_deleter)(void*);
//   LITERT_ASSERT_OK(LrtGetOpaqueWeightStreamingOptionsData(
//       options, &identifier, &payload, &payload_deleter));
//   // ... LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter, ...)
//   LrtDestroyWeightStreamingOptions(options);
//
// A consumer parses the payload with LrtCreateWeightStreamingOptionsFromToml.
//
// These are runtime settings: they do not change what a model compiles to, so
// they are not part of a compilation cache key.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_WEIGHT_STREAMING_OPTIONS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_WEIGHT_STREAMING_OPTIONS_H_

#include <stdbool.h>
#include <stdint.h>

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LrtWeightStreamingOptions LrtWeightStreamingOptions;

// Whether streamed weights are read with direct I/O, which bypasses the page
// cache of the operating system.
typedef enum {
  // Direct I/O when the file and its offsets allow, buffered reads otherwise.
  kLrtWeightStreamingDirectIoAuto = 0,
  // Fail model creation if direct I/O is not available.
  kLrtWeightStreamingDirectIoRequired = 1,
  // Always buffered positional reads.
  kLrtWeightStreamingDirectIoOff = 2,
} LrtWeightStreamingDirectIo;

// Creates a weight streaming options object with every field unset. The
// caller frees it with `LrtDestroyWeightStreamingOptions`.
LiteRtStatus LrtCreateWeightStreamingOptions(
    LrtWeightStreamingOptions** options);

// Creates a weight streaming options object from a TOML payload, as
// `LrtGetOpaqueWeightStreamingOptionsData` writes it. Fields that the payload
// does not name stay unset.
LiteRtStatus LrtCreateWeightStreamingOptionsFromToml(
    const char* toml_payload, LrtWeightStreamingOptions** options);

// Destroys a weight streaming options object.
void LrtDestroyWeightStreamingOptions(LrtWeightStreamingOptions* options);

// Serializes the options and returns what `LiteRtCreateOpaqueOptions` needs.
// The caller frees the payload with `payload_deleter`.
LiteRtStatus LrtGetOpaqueWeightStreamingOptionsData(
    const LrtWeightStreamingOptions* options, const char** identifier,
    void** payload, void (**payload_deleter)(void*));

// The identifier of weight streaming options stored in opaque options:
// "weight_streaming_options_string".
const char* LrtGetWeightStreamingOptionsIdentifier();

// Every getter below returns kLiteRtStatusErrorNotFound when the field was
// never set; what a backend does then is described at the setter.

// Device memory for resident experts, in bytes. 0: none, experts are read from
// host memory. Unset: sized by the backend. Must not be negative.
LiteRtStatus LrtSetWeightStreamingOptionsDeviceCacheBytes(
    LrtWeightStreamingOptions* options, int64_t device_cache_bytes);
LiteRtStatus LrtGetWeightStreamingOptionsDeviceCacheBytes(
    const LrtWeightStreamingOptions* options, int64_t* device_cache_bytes);

// Host memory in which records are staged for the device, in bytes. Unset:
// sized by the backend. Must not be negative.
LiteRtStatus LrtSetWeightStreamingOptionsHostStagingBytes(
    LrtWeightStreamingOptions* options, int64_t host_staging_bytes);
LiteRtStatus LrtGetWeightStreamingOptionsHostStagingBytes(
    const LrtWeightStreamingOptions* options, int64_t* host_staging_bytes);

// Threads that read from storage, 1 to 64. Unset: min(16, hardware threads).
LiteRtStatus LrtSetWeightStreamingOptionsIoThreads(
    LrtWeightStreamingOptions* options, int32_t io_threads);
LiteRtStatus LrtGetWeightStreamingOptionsIoThreads(
    const LrtWeightStreamingOptions* options, int32_t* io_threads);

// Direct I/O. Unset: kLrtWeightStreamingDirectIoAuto.
LiteRtStatus LrtSetWeightStreamingOptionsDirectIo(
    LrtWeightStreamingOptions* options, LrtWeightStreamingDirectIo direct_io);
LiteRtStatus LrtGetWeightStreamingOptionsDirectIo(
    const LrtWeightStreamingOptions* options,
    LrtWeightStreamingDirectIo* direct_io);

// The longest that a device may wait for a record before the step fails, in
// milliseconds; positive. Unset: 5000.
LiteRtStatus LrtSetWeightStreamingOptionsWatchdogTimeoutMs(
    LrtWeightStreamingOptions* options, int32_t watchdog_timeout_ms);
LiteRtStatus LrtGetWeightStreamingOptionsWatchdogTimeoutMs(
    const LrtWeightStreamingOptions* options, int32_t* watchdog_timeout_ms);

// The period of the heartbeat by which the host tells a waiting device that
// it is alive, in microseconds; positive. Unset: 1000.
LiteRtStatus LrtSetWeightStreamingOptionsHeartbeatPeriodUs(
    LrtWeightStreamingOptions* options, int32_t heartbeat_period_us);
LiteRtStatus LrtGetWeightStreamingOptionsHeartbeatPeriodUs(
    const LrtWeightStreamingOptions* options, int32_t* heartbeat_period_us);

// Whether the initial window of every routed group is loaded when the model
// is created, instead of at the first step. Unset: true.
LiteRtStatus LrtSetWeightStreamingOptionsPrefetchInitialWindow(
    LrtWeightStreamingOptions* options, bool prefetch_initial_window);
LiteRtStatus LrtGetWeightStreamingOptionsPrefetchInitialWindow(
    const LrtWeightStreamingOptions* options, bool* prefetch_initial_window);

// Bank descriptors: where the external buffer group named `group_name` is, for
// a bank that the model's weight loader cannot locate, or to override it. The
// group is bytes [offset, offset + length) of the file `path`; length 0 means
// to the end of the file. Adding a group again replaces its descriptor. The
// strings are copied.
LiteRtStatus LrtAddWeightStreamingOptionsBank(
    LrtWeightStreamingOptions* options, const char* group_name,
    const char* path, uint64_t offset, uint64_t length);

LiteRtStatus LrtGetNumWeightStreamingOptionsBanks(
    const LrtWeightStreamingOptions* options, int* num_banks);

// Bank `index`, in the order the groups were first added. The strings belong
// to `options` and are valid until it changes or is destroyed. Returns
// kLiteRtStatusErrorIndexOOB for an index that is out of range.
LiteRtStatus LrtGetWeightStreamingOptionsBank(
    const LrtWeightStreamingOptions* options, int index,
    const char** group_name, const char** path, uint64_t* offset,
    uint64_t* length);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_C_OPTIONS_LITERT_WEIGHT_STREAMING_OPTIONS_H_
