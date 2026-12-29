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

// The weight stream source table: where the streamed external buffers of a
// model are in files.
//
// A streamed external buffer (one whose packing is a streamed packing, see
// weight_loader/streaming/stream_packing.h) is not mapped into memory for a
// compiled model. Instead the runtime tells the compiler plugin and the
// dispatch library where the buffer is, with this table, attached to the
// model's options as opaque options with the identifier below while the model
// is created. A consumer finds the node with LiteRtFindOpaqueOptionsData() and
// reads its payload as a `const LiteRtWeightStreamSources*`.
//
// The table is not present when a model has no streamed buffer. It is not part
// of a compilation cache key.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_WEIGHT_STREAM_SOURCES_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_WEIGHT_STREAM_SOURCES_H_

#include <stddef.h>
#include <stdint.h>

#include "litert/c/internal/litert_abi_header.h"

#ifdef __cplusplus
extern "C" {
#endif

#define LITERT_WEIGHT_STREAM_SOURCES_OPTIONS_ID \
  "litert.weight_stream_sources.v1"

// The version of both structs below. A consumer checks it with
// LITERT_ABI_IS_COMPATIBLE(table, LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR, 0)
// and a field added later with LITERT_ABI_HAS_MEMBER.
#define LITERT_WEIGHT_STREAM_SOURCES_ABI_MAJOR 1
#define LITERT_WEIGHT_STREAM_SOURCES_ABI_MINOR 0

// LiteRtWeightStreamSource.flags: `file_offset` is a multiple of 4096, so
// records at multiples of 4096 in the buffer can be read with direct I/O.
#define LITERT_WEIGHT_STREAM_SOURCE_FLAG_FILE_OFFSET_ALIGNED 0x1u

// One streamed external buffer.
//
// The file fields are valid only during the call that receives the options. A
// consumer that keeps reading after it returns duplicates the descriptor or
// the handle, or reopens the path, before it returns. It never closes the
// descriptor or the handle that it was given, and never changes their state
// (file position, caching mode).
typedef struct LiteRtWeightStreamSource {
  // struct_size, major version 1, minor version 0.
  LiteRtAbiHeader abi_header;
  // The id of the buffer in the model's external buffers.
  uint32_t external_buffer_id;
  // LiteRtGetWeightsBufferId() of the constant that the buffer backs in the
  // model being compiled: how a compiler plugin recognizes the operand, whose
  // bytes are empty. -1 once the model is compiled.
  int32_t model_buffer_id;
  // The packing of the buffer. Never null.
  const char* packing;
  // The name of the external buffer group of the buffer. Never null.
  const char* group_name;
  // The offset of the buffer inside its group, bytes.
  uint64_t group_offset;
  // The size of the buffer, bytes.
  uint64_t length;
  // POSIX: a descriptor of the file, -1 if there is none. Always -1 on
  // Windows.
  int32_t fd;
  // LITERT_WEIGHT_STREAM_SOURCE_FLAG_* bits.
  uint32_t flags;
  // Windows: a HANDLE of the file. NULL elsewhere, and when there is none.
  void* os_file_handle;
  // The path of the file, UTF-8. "" if it is not known. Never null.
  const char* path;
  // The absolute offset in the file of byte 0 of the buffer.
  uint64_t file_offset;
} LiteRtWeightStreamSource;

// The streamed external buffers of one model.
typedef struct LiteRtWeightStreamSources {
  // struct_size, major version 1, minor version 0.
  LiteRtAbiHeader abi_header;
  uint32_t num_sources;
  // Bytes from one element of `sources` to the next: sizeof the struct as the
  // runtime that made the table knows it.
  uint32_t source_struct_size;
  const LiteRtWeightStreamSource* sources;
} LiteRtWeightStreamSources;

// Source `index` of the table, which must be below `num_sources`. Steps by
// `source_struct_size`, so it is right also for a table made by a runtime that
// knows a larger struct.
static inline const LiteRtWeightStreamSource* LiteRtGetWeightStreamSource(
    const LiteRtWeightStreamSources* table, uint32_t index) {
  return (const LiteRtWeightStreamSource*)((const char*)table->sources +
                                           (size_t)index *
                                               table->source_struct_size);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_C_INTERNAL_LITERT_WEIGHT_STREAM_SOURCES_H_
