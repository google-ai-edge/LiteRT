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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

struct StubRailSpec {
  uint32_t index;
  const char* rail_name;
  const char* subsys_name;
  uint32_t sampling_rate;
  uint64_t base_energy_uws;
  uint64_t energy_step_uws;
};

// Uses non-contiguous AIDL-style channel IDs (e.g. index 10 at slot 2).
constexpr StubRailSpec kStubRails[] = {
    {0, "S1M_VDD_TPU", "TPU", 250, 1000, 300},
    {5, "S3M_VDD_CPU_MID", "CPU(MID)", 250, 2000, 100},
    {10, "S2M_VDD_TPU_MEM", "TPU", 250, 500, 200},
};

// Returned in a different order than kStubRails to catch positional indexing.
constexpr size_t kEnergyOrder[] = {1, 2, 0};

constexpr size_t kNumStubRails = sizeof(kStubRails) / sizeof(kStubRails[0]);
constexpr size_t kExcessRailCount = 64;

std::atomic<uint64_t> g_energy_read_count{0};

bool IsMode(const char* expected) {
  const char* mode = std::getenv("ODPM_TEST_MODE");
  return mode != nullptr && std::strcmp(mode, expected) == 0;
}

void CopyFixedString(char (&dst)[64], const char* src) {
  std::memset(dst, 0, sizeof(dst));
  std::strncpy(dst, src, sizeof(dst) - 1);
}

}  // namespace

extern "C" {

struct RailDescriptor {
  uint32_t index;
  char rail_name[64];
  char subsys_name[64];
  uint32_t sampling_rate;
};

struct RailEnergyData {
  uint32_t index;
  uint64_t timestamp;
  uint64_t energy;
};

__attribute__((visibility("default"))) bool GetAvailableRails(
    RailDescriptor* rail_descriptors, size_t* num_rails) {
  if (rail_descriptors == nullptr || num_rails == nullptr ||
      IsMode("fail_get_rails")) {
    return false;
  }
  g_energy_read_count.store(0, std::memory_order_relaxed);
  if (IsMode("excess_rails")) {
    *num_rails = kExcessRailCount;
    return true;
  }
  if (IsMode("no_tpu_rail")) {
    if (*num_rails == 0) return true;
    rail_descriptors[0].index = kStubRails[1].index;
    CopyFixedString(rail_descriptors[0].rail_name, kStubRails[1].rail_name);
    CopyFixedString(rail_descriptors[0].subsys_name, kStubRails[1].subsys_name);
    rail_descriptors[0].sampling_rate = kStubRails[1].sampling_rate;
    *num_rails = 1;
    return true;
  }

  const size_t count = std::min(*num_rails, kNumStubRails);
  for (size_t i = 0; i < count; ++i) {
    rail_descriptors[i].index = kStubRails[i].index;
    CopyFixedString(rail_descriptors[i].rail_name, kStubRails[i].rail_name);
    CopyFixedString(rail_descriptors[i].subsys_name, kStubRails[i].subsys_name);
    rail_descriptors[i].sampling_rate = kStubRails[i].sampling_rate;
  }
  *num_rails = count;
  return true;
}

__attribute__((visibility("default"))) bool GetRailEnergyData(
    RailEnergyData* rail_energy_data, size_t* num_rails) {
  if (rail_energy_data == nullptr || num_rails == nullptr ||
      IsMode("fail_get_energy")) {
    return false;
  }
  const uint64_t call_index =
      g_energy_read_count.fetch_add(1, std::memory_order_relaxed);
  if (IsMode("fail_second_energy") && call_index >= 1) {
    return false;
  }
  if (IsMode("excess_energy_rails")) {
    *num_rails = kExcessRailCount;
    return true;
  }

  const bool omit_rail_10 = IsMode("missing_rail");
  const bool decreasing = IsMode("decreasing_energy") && call_index >= 1;
  size_t out_index = 0;
  for (size_t i = 0; i < kNumStubRails && out_index < *num_rails; ++i) {
    const StubRailSpec& rail = kStubRails[kEnergyOrder[i]];
    if (omit_rail_10 && rail.index == 10) {
      continue;
    }
    rail_energy_data[out_index].index = rail.index;
    rail_energy_data[out_index].timestamp = 1000 + call_index * 100;
    rail_energy_data[out_index].energy =
        decreasing ? rail.base_energy_uws - rail.energy_step_uws
                   : rail.base_energy_uws + call_index * rail.energy_step_uws;
    ++out_index;
  }
  *num_rails = out_index;
  return true;
}

}  // extern "C"
