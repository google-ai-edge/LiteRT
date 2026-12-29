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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_MEMORY_AVAILABILITY_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_MEMORY_AVAILABILITY_H_

#include <cstdint>
#include <optional>
#include <string_view>

#include "weight_loader/streaming/expert_record_source.h"

namespace weight_loader::streaming {

struct MemoryAvailability {
  uint64_t total_bytes = 0;
  uint64_t available_bytes = 0;
};

// Parses Linux /proc/meminfo, capped by a cgroup's limit and remaining
// headroom. The cgroup fields are byte counts; a limit of "max" is unbounded.
MemoryAvailability ParseMemoryAvailability(std::string_view meminfo,
                                           std::string_view limit = {},
                                           std::string_view current = {});

// Physical memory on Windows or Linux, including process cgroup limits on
// Linux. Unknown values are zero. This query can perform file I/O.
MemoryAvailability QueryMemoryAvailability();

// The bank is more than 1.2 times the available memory. Such a bank uses an
// evicting host tier; otherwise the host tier is write-once.
bool IsRamPoor(uint64_t bank_bytes, uint64_t available_bytes);

// Auto bypasses the page cache for reads into the host tier and, on a
// memory-poor host, for ring reads too. Explicit modes always win.
DirectIoMode CacheDirectIoMode(DirectIoMode mode, bool ram_poor,
                               bool to_host_tier);

uint64_t PinCapBytes(uint64_t total_bytes);

// An explicit budget of zero uses the ring alone. Otherwise grow the tier
// on demand up to its budget, subject to CanGrowHostTier() at each growth.
uint64_t HostTierBudgetBytes(
    uint64_t bank_bytes, MemoryAvailability memory,
    std::optional<uint64_t> host_staging_bytes = std::nullopt);

bool CanGrowHostTier(uint64_t available_bytes);

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_MEMORY_AVAILABILITY_H_
