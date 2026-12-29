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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_OVERLAPPED_EXPERT_RECORD_SOURCE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_OVERLAPPED_EXPERT_RECORD_SOURCE_H_

#include <cstdint>
#include <memory>

#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/weight_file_range.h"

namespace weight_loader::streaming {

// Opens a Windows bank by geometry, with the direct I/O modes and blocking
// reads of OpenFileRecordSource(). Other platforms return Unsupported.
//
// PollCompletions() submits queued reads and polls a private I/O completion
// port without waiting. Up to queue_depth reads (clamped to [1, 512]) may be
// submitted at once. Callbacks run outside the lock, in PollCompletions() or
// while draining the source at destruction; invalid arguments fail inline.
// options.executor and options.validate_scales are unused.
litert::Expected<std::unique_ptr<ExpertRecordSource>>
OpenOverlappedRecordSource(const WeightFileRange& range,
                           const RecordGeometry& geometry,
                           const FileSourceOptions& options,
                           uint32_t queue_depth = 128);

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_OVERLAPPED_EXPERT_RECORD_SOURCE_H_
