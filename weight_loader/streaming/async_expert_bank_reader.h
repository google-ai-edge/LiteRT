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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_ASYNC_EXPERT_BANK_READER_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_ASYNC_EXPERT_BANK_READER_H_

#include <memory>

#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {

// Opens the bank of expert records at `range` of a file as a record source:
// record e of the bank is the `layout.record_stride` bytes at
// `range.offset + layout.record_offset(e)` of the file. For record format 2,
// ReadScaleTable() reads region 0 (`[0, layout.weights_base_offset())`).
//
// The source reads with its own descriptor or handle (direct_io_file.h); the
// one in `range` is left as it is and can be closed once this returns, unless
// the source had to fall back to sharing it (a POSIX platform that cannot
// reopen a file from its descriptor), in which case it has its own duplicate.
// A record is read straight into the caller's memory: with direct I/O
// (`options.direct_io`) it does not pass through the page cache either. Direct
// I/O needs `range.offset` to be a multiple of 4096; with kAuto a bank that is
// not, or a file system without it, is read with buffered reads instead
// (`direct_io()` tells), and with kRequired opening fails.
//
// Every read checks its arguments, reads all of the record or fails, and, with
// `options.validate_scales`, fails for a record whose scales are not all
// finite. ReadRecordAsync() runs the read on `options.executor`.
//
// Errors:
//   kLiteRtStatusErrorInvalidArgument  `layout` is not valid, `range.length`
//                                      is not `layout.bank_bytes()`, or `range`
//                                      names no file or ends beyond 2^64.
//   kLiteRtStatusErrorFileIO           the file cannot be opened, is shorter
//                                      than the range (a truncated bank fails
//                                      here, not at the first read of its
//                                      tail), or direct I/O is required and
//                                      not available.
litert::Expected<std::unique_ptr<ExpertRecordSource>>
OpenFileExpertRecordSource(const WeightFileRange& range,
                           const ExpertRecordLayout& layout,
                           const FileSourceOptions& options);

// Opens the bank at `range` of a file as a record source by its geometry
// alone: for a bank whose records are not those of the windowed MoE op
// (lut_moe_record_layout.h). Record r of the bank is the
// `geometry.record_stride` bytes at `range.offset + geometry.record_offset(r)`
// of the file, a read takes at least `geometry.read_bytes` of it, and
// ReadRegionZero() reads the bytes before record 0. The file is opened and
// read as OpenFileExpertRecordSource() does, with these differences: nothing
// is checked of what a record holds (`options.validate_scales` is ignored: the
// consumer knows the layout and checks), layout() is
// PlaceholderLayoutOf(geometry), and ReadScaleTable() is not supported.
//
// Errors: those of OpenFileExpertRecordSource(), with `geometry` not valid
// (ValidateRecordGeometry()) or `range.length` not `geometry.bank_bytes()` as
// kLiteRtStatusErrorInvalidArgument.
litert::Expected<std::unique_ptr<ExpertRecordSource>> OpenFileRecordSource(
    const WeightFileRange& range, const RecordGeometry& geometry,
    const FileSourceOptions& options);

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_ASYNC_EXPERT_BANK_READER_H_
