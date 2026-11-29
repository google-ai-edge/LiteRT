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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TOKEN_TABLE_C_API_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TOKEN_TABLE_C_API_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/litert_common.h"

#ifdef __cplusplus
extern "C" {
#endif

// Runtimes built from another LiteRT version look these functions up by name
// in the dispatch library and skip the ones they do not find. So a change that
// breaks a function's arguments or a struct's layout gives the function a new
// name.

// The text embedder's token table, for a decode step that feeds itself
// (bytecode.h, TensorRtStepFeed) when the step's bytecode carries no table of
// its own. The host's embedding of a token is the token's INT4 row times its
// scale, then times the multiplier, each product rounded to float32.
typedef struct {
  uint32_t vocab;
  uint32_t dim;
  // INT4 (bits 4) or INT2 (bits 2) row-major [vocab, dim], the low bits
  // first: vocab * dim * bits / 8 bytes, in memory (table), or in a file
  // (table null): read from the open descriptor table_fd at table_offset
  // during the call.
  uint32_t bits;
  const void* table;
  size_t table_bytes;
  int32_t table_fd;
  uint64_t table_offset;
  // With scale_block 0, FP32 [vocab]: one scale per row. Otherwise FP16
  // [vocab, dim / scale_block]: one per block of scale_block columns.
  const void* scales;
  size_t scales_bytes;
  uint32_t scale_block;
  float multiplier;
} LiteRtDispatchNvidiaTokenTable;

// Registers a token table for the decode steps that await one of its vocab
// and dim in the model the calling thread created last: a runtime registers a
// model's tables on the thread that created the model, right after creating
// it and before it creates another. Nothing is copied to the device during
// the call. Such a step has its registrations copied, all or none, once every
// table it awaits is registered and it runs in a long decode loop (32
// invocations of its context in a row): speculative decoding runs the decode
// step once per response, and plainly only for a few steps at the end of the
// context window or an adaptive policy's bootstrap, so the table takes no
// device memory there. A thread of the dispatch's makes the copy while the
// loop goes on, and the step feeds itself from the invocation that finds the
// tables on the device. The caller's
// table and scales memory must stay valid as long as that model (a runtime
// passes its model resources' memory, which outlives the model; a copy in
// flight is stopped when the step's context is destroyed); a table
// given by descriptor is read during the call into the dispatch's memory, and
// the descriptor is not read afterwards. A copy that fails leaves that step
// without its feed and is not tried again for it. The device copy lives as
// long as the process; the first copy of a vocab and dim serves every decode
// step that awaits one. Returns kLiteRtStatusErrorNotFound when no decode step
// of that model wants such a table (none awaits one, one is registered for it
// already, its copy failed, or such a table is on the device: nothing is
// kept), kLiteRtStatusErrorMemoryAllocationFailure when the host has no memory
// to read the table, kLiteRtStatusErrorRuntimeFailure when it cannot be read,
// kLiteRtStatusErrorInvalidArgument for a malformed record,
// kLiteRtStatusErrorUnsupported before the dispatch is initialized.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaRegisterTokenTable(
    const LiteRtDispatchNvidiaTokenTable* table);

// The per-layer embedder's tables (the Gemma E models): `layers` tables
// [vocab, width] of `bits` bits, each with one FP32 scale per row, whose
// lookups of a token, concatenated and times the multiplier, are the decode
// step's per-layer embeddings [layers, width].
typedef struct {
  uint32_t vocab;
  uint32_t width;
  uint32_t layers;
  uint32_t bits;
  const void* const* tables;       // layers pointers, table_bytes each
  size_t table_bytes;              // vocab * width * bits / 8
  const float* const* row_scales;  // layers pointers, vocab floats each
  float multiplier;
} LiteRtDispatchNvidiaPerLayerTokenTables;

// Registers the per-layer tables for the decode steps that await them, as
// LiteRtDispatchNvidiaRegisterTokenTable registers a token table: for the
// decode steps of the model the calling thread created last, copied to the
// device (one buffer of the tables, one of the scales) in a long decode loop,
// the caller's memory valid as long as that model, kept as long as the
// process; kLiteRtStatusErrorNotFound when no such step wants them.
LITERT_CAPI_EXPORT LiteRtStatus LiteRtDispatchNvidiaRegisterPerLayerTokenTables(
    const LiteRtDispatchNvidiaPerLayerTokenTables* tables);

// The local attention's sliding window (keys a position reads), for the
// masks the decode steps ahead fill, when the model's bytecode does not say:
// told before the first decode step, the feed's first mask past the window
// is right; otherwise the feed learns it from the host's masks, one step
// late. Process-wide; 0 forgets it.
LITERT_CAPI_EXPORT LiteRtStatus
LiteRtDispatchNvidiaStepFeedSetLocalWindow(uint32_t window);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TOKEN_TABLE_C_API_H_
