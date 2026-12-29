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

#ifndef ODML_LITERT_LITERT_RUNTIME_ACCELERATORS_XNNPACK_WINDOWS_CPU_TOPOLOGY_H_
#define ODML_LITERT_LITERT_RUNTIME_ACCELERATORS_XNNPACK_WINDOWS_CPU_TOPOLOGY_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace litert::internal {

// Platform-neutral projection of a Win32 SYSTEM_CPU_SET_INFORMATION entry.
struct CpuSetDescriptor {
  uint32_t id = 0;
  uint16_t group = 0;
  uint8_t logical_processor_index = 0;
  uint8_t core_index = 0;
  uint8_t efficiency_class = 0;
};

// Primary logical processor representing a single physical core.
struct PhysicalCoreSlot {
  uint16_t group = 0;
  uint8_t logical_processor_index = 0;
  uint8_t core_index = 0;
  uint8_t efficiency_class = 0;
};

// Placement plan derived from Windows CPU set topology for XNNPACK worker
// threads.
struct WindowsCpuTopologyPlan {
  // One primary logical processor per distinct physical core, ordered by
  // descending efficiency_class, then (group, core_index,
  // logical_processor_index). Spreading pool threads across distinct slots
  // avoids SMT sibling co-scheduling on homogeneous CPUs and prioritizes
  // P-cores on hybrid CPUs.
  std::vector<PhysicalCoreSlot> physical_cores;

  // Non-empty only on hybrid CPUs (min_efficiency_class <
  // max_efficiency_class): all CPU set IDs belonging to the highest efficiency
  // class.
  std::vector<uint32_t> p_core_cpu_set_ids;
  size_t physical_p_cores = 0;

  bool HasHybridPCores() const {
    return !p_core_cpu_set_ids.empty() && physical_p_cores > 0;
  }
};

inline WindowsCpuTopologyPlan BuildWindowsCpuTopologyPlan(
    const std::vector<CpuSetDescriptor>& cpu_sets) {
  WindowsCpuTopologyPlan plan;
  if (cpu_sets.empty()) {
    return plan;
  }

  uint8_t min_eff = 255;
  uint8_t max_eff = 0;
  // Deduplicate SMT siblings by (group, core_index), retaining the entry with
  // the lowest logical_processor_index (and highest efficiency_class if they
  // ever differ) as the primary slot for each physical core.
  std::unordered_map<uint32_t, PhysicalCoreSlot> core_to_slot;
  core_to_slot.reserve(cpu_sets.size());

  for (const CpuSetDescriptor& entry : cpu_sets) {
    min_eff = std::min(min_eff, entry.efficiency_class);
    max_eff = std::max(max_eff, entry.efficiency_class);
    const uint32_t core_key =
        (static_cast<uint32_t>(entry.group) << 8) | entry.core_index;
    auto it = core_to_slot.find(core_key);
    if (it == core_to_slot.end() ||
        entry.efficiency_class > it->second.efficiency_class ||
        (entry.efficiency_class == it->second.efficiency_class &&
         entry.logical_processor_index < it->second.logical_processor_index)) {
      core_to_slot[core_key] = PhysicalCoreSlot{
          entry.group,
          entry.logical_processor_index,
          entry.core_index,
          entry.efficiency_class,
      };
    }
  }

  plan.physical_cores.reserve(core_to_slot.size());
  for (const auto& [unused_key, slot] : core_to_slot) {
    plan.physical_cores.push_back(slot);
  }
  std::sort(plan.physical_cores.begin(), plan.physical_cores.end(),
            [](const PhysicalCoreSlot& a, const PhysicalCoreSlot& b) {
              if (a.efficiency_class != b.efficiency_class) {
                return a.efficiency_class > b.efficiency_class;
              }
              return std::tie(a.group, a.core_index,
                              a.logical_processor_index) <
                     std::tie(b.group, b.core_index, b.logical_processor_index);
            });

  if (min_eff < max_eff) {
    for (const CpuSetDescriptor& entry : cpu_sets) {
      if (entry.efficiency_class == max_eff) {
        plan.p_core_cpu_set_ids.push_back(entry.id);
      }
    }
    for (const PhysicalCoreSlot& slot : plan.physical_cores) {
      if (slot.efficiency_class == max_eff) {
        ++plan.physical_p_cores;
      }
    }
  }

  return plan;
}

}  // namespace litert::internal

#endif  // ODML_LITERT_LITERT_RUNTIME_ACCELERATORS_XNNPACK_WINDOWS_CPU_TOPOLOGY_H_
