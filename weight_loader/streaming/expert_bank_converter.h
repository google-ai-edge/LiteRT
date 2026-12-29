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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_BANK_CONVERTER_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_BANK_CONVERTER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "litert/c/litert_common.h"
#include "weight_loader/streaming/expert_record_layout.h"

// Converts an expert bank from "odml.expert_records.v1" (record_format = 1,
// scales embedded in each record) to "odml.expert_records.v2" (record_format =
// 2, resident scale table in region 0 followed by weight-only records in
// region 1), and materializes v1 records from v2 components for testing and
// reference evaluation.

namespace weight_loader::streaming {

// Reads exactly `size` bytes at bank-relative `offset` of the v1 bank into
// `dst`. Returns kLiteRtStatusOk on full read, or an error status (e.g.
// kLiteRtStatusErrorFileIO).
using ExpertBankReadFn =
    std::function<LiteRtStatus(uint64_t offset, void* dst, size_t size)>;

// Writes exactly `size` bytes from `src` at bank-relative `offset` of the v2
// bank (pwrite semantics: offsets may be non-monotonic). Returns
// kLiteRtStatusOk on full write, or an error status.
using ExpertBankWriteFn =
    std::function<LiteRtStatus(uint64_t offset, const void* src, size_t size)>;

struct ExpertBankConvertOptions {
  // When true, fails with kLiteRtStatusErrorInvalidArgument if any expert's
  // gate or down binary16 scale is non-finite (+/-inf or NaN).
  bool validate_scales = true;
};

// Returns the canonical v2 layout corresponding to `v1`: same num_experts,
// ffw_dim, latent_dim, weight_bits, weight_zero_point_offset, and
// record_alignment, with canonical v2 offsets and stride.
ExpertRecordLayout ExpertRecordLayoutV2From(const ExpertRecordLayout& v1);

// Converts a v1 bank described by `v1` into a canonical v2 bank in one pass:
// for each expert e, reads the v1 record, writes the weight-only v2 record at
// `v2->record_offset(e)` with zeroed padding, appends its scales to an
// in-memory scale table, and finally writes region 0 (the scale table plus zero
// padding up to `weights_base_offset()`) at offset 0.
//
// Works for any valid v1 layout (including non-canonical / reordered fields).
// Fails with kLiteRtStatusErrorInvalidArgument on an invalid layout, null
// callbacks, or (when `options.validate_scales` is true) a non-finite scale,
// and propagates any error returned by `read` or `write`.
LiteRtStatus ConvertExpertBankV1ToV2(const ExpertRecordLayout& v1,
                                     const ExpertBankReadFn& read,
                                     const ExpertBankWriteFn& write,
                                     const ExpertBankConvertOptions& options,
                                     ExpertRecordLayout* v2,
                                     std::string* error);

// Reconstructs the v1 record of one expert into `v1_record`
// (`v1.record_stride` bytes, with zeroed gaps/padding) from its v2 scale entry
// (`v2.scale_entry_bytes()` bytes) and v2 weight record (`v2.record_stride`
// bytes). Both layouts must describe the same expert dimensions and bit-width.
void MaterializeExpertRecordV1(const ExpertRecordLayout& v2,
                               const ExpertRecordLayout& v1,
                               const uint8_t* scale_entry,
                               const uint8_t* weight_record,
                               uint8_t* v1_record);

// Formats the JSON manifest describing a converted v2 bank (fields for
// ExternalBuffer metadata and odml.windowed_moe op attributes).
std::string FormatExpertBankV2ManifestJson(const ExpertRecordLayout& v2);

// Entry point for the `convert_expert_bank_v1_to_v2` CLI. Captures standard
// output in `*stdout_out` (if non-null) and diagnostics in `*stderr_out` (if
// non-null).
//
// Exit codes:
//   0  success
//   1  usage / argument error (including overlapping input/output ranges)
//   2  file I/O error
//   3  invalid layout or non-finite scale
int RunConvertExpertBankV1ToV2Cli(int argc, const char* const* argv,
                                  std::string* stdout_out,
                                  std::string* stderr_out);

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_EXPERT_BANK_CONVERTER_H_
