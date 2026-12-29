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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_CACHE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_CACHE_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

#include "litert/cc/litert_expected.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/weight_file_range.h"

namespace litert::nvidia {

// One layer's external buffer, packing odml.lut_moe_records.v1.
struct MoeStreamCacheBank {
  uint32_t external_buffer_id = 0;
  uint64_t bank_length = 0;
};

// An executor of nullptr is a synchronous header probe only. The direct I/O
// policy can differ between reads into the host cache and the staging ring.
using MoeStreamCacheSourceFactory = std::function<
    Expected<std::unique_ptr<weight_loader::streaming::ExpertRecordSource>>(
        uint32_t external_buffer_id,
        const weight_loader::streaming::RecordGeometry& geometry,
        uint64_t bank_length, weight_loader::streaming::IoExecutor* executor,
        weight_loader::streaming::DirectIoMode direct_io)>;

// For dispatch to group banks by geometry before the first invocation.
Expected<weight_loader::streaming::LutMoeRecordLayout> ReadCacheBankLayout(
    const MoeStreamCacheBank& bank, const MoeStreamCacheSourceFactory& factory);

// Geometry a layer expects from an offered sidecar LUT bank. Zero leaves a
// field unconstrained.
struct LutBankLayerExpectation {
  uint32_t experts = 0;
  uint32_t record_stride = 0;
  uint32_t model_dim = 0;
  uint32_t hidden_dim = 0;
  uint32_t code_format = 0;
  uint32_t scale_format = 0;
  uint32_t block = 0;
};

// Probes a sidecar LUT bank offered to a layer with `expected` geometry.
// Returns the parsed layout when the header matches every non-zero field of
// `expected` (including experts and record_stride) and `bank.bank_length`
// (when non-zero). When the file has a valid LUT bank header for a different
// geometry (such as a group-name-only sidecar override cloned onto a drafter),
// logs a warning describing the mismatch and returns std::nullopt so the
// caller ignores the sidecar instead of using it.
Expected<std::optional<weight_loader::streaming::LutMoeRecordLayout>>
ProbeSidecarCacheBank(const MoeStreamCacheBank& bank,
                      const MoeStreamCacheSourceFactory& factory,
                      const LutBankLayerExpectation& expected,
                      const char* group_name = nullptr);

// Uses asynchronous file I/O when supported; the fallback reads on the
// session's executor. An actual I/O error is not a request for fallback.
Expected<std::unique_ptr<weight_loader::streaming::ExpertRecordSource>>
OpenCacheRecordSource(
    const weight_loader::WeightFileRange& range,
    const weight_loader::streaming::RecordGeometry& geometry,
    const weight_loader::streaming::FileSourceOptions& options,
    bool use_io_uring, bool* used_io_uring = nullptr);

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_CACHE_H_
