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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_STREAM_PACKING_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_STREAM_PACKING_H_

#include <cstdint>
#include <cstring>

namespace weight_loader::streaming {

// Values of `ExternalBuffer.packing` that mark an external buffer as a bank of
// fixed-size records that a backend reads from storage one record at a time,
// instead of mapping all of it.

// Records of the windowed MoE op (expert_record_layout.h).
inline constexpr char kExpertRecordsPackingV1[] = "odml.expert_records.v1";
// Records of the windowed MoE op without their scales, after one table of the
// scales of every expert (record format 2 of expert_record_layout.h).
inline constexpr char kExpertRecordsPackingV2[] = "odml.expert_records.v2";
// Records of the general `moe` custom op: per expert, its rows of the op's
// expert inputs concatenated in input order.
inline constexpr char kMoeExpertRecordsPackingV1[] =
    "odml.moe_expert_records.v1";
// Kernel-layout records of the ML Drift MoE kernels.
inline constexpr char kMlDriftMoeExpertRecordsPacking[] =
    "mldrift_moe_expert_records";
// Records of an MoE layer whose experts are block-scaled lookup-table codes,
// after a header that says their layout (lut_moe_record_layout.h).
inline constexpr char kLutMoeRecordsPackingV1[] = "odml.lut_moe_records.v1";

// Whether an external buffer with this packing is streamed. Null and "" (a
// plain buffer) are not.
inline bool IsStreamedPacking(const char* packing) {
  if (packing == nullptr || packing[0] == '\0') {
    return false;
  }
  return std::strcmp(packing, kExpertRecordsPackingV1) == 0 ||
         std::strcmp(packing, kExpertRecordsPackingV2) == 0 ||
         std::strcmp(packing, kMoeExpertRecordsPackingV1) == 0 ||
         std::strcmp(packing, kMlDriftMoeExpertRecordsPacking) == 0 ||
         std::strcmp(packing, kLutMoeRecordsPackingV1) == 0;
}

// The record format (ExpertRecordLayout::record_format) of the banks of the
// windowed MoE op with this packing: 1 for kExpertRecordsPackingV1, 2 for
// kExpertRecordsPackingV2, and 0 for every other packing, null and "".
inline uint32_t ExpertRecordFormatOfPacking(const char* packing) {
  if (packing == nullptr) {
    return 0;
  }
  if (std::strcmp(packing, kExpertRecordsPackingV1) == 0) {
    return 1;
  }
  if (std::strcmp(packing, kExpertRecordsPackingV2) == 0) {
    return 2;
  }
  return 0;
}

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_STREAM_PACKING_H_
