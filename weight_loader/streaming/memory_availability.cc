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

#include "weight_loader/streaming/memory_availability.h"

#if defined(_WIN32)
#include <windows.h>
#endif

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "weight_loader/streaming/expert_record_source.h"

namespace weight_loader::streaming {
namespace {

constexpr uint64_t kGiB = uint64_t{1} << 30;

uint64_t Remaining(uint64_t bytes, uint64_t used) {
  return bytes > used ? bytes - used : 0;
}

uint64_t ParseKiB(std::string_view value) {
  value = absl::StripAsciiWhitespace(value);
  if (!absl::EndsWith(value, "kB")) {
    return 0;
  }
  value.remove_suffix(2);
  uint64_t kib;
  if (!absl::SimpleAtoi(value, &kib) ||
      kib > std::numeric_limits<uint64_t>::max() / 1024) {
    return 0;
  }
  return kib * 1024;
}

void ApplyLimit(std::string_view limit, std::string_view current,
                MemoryAvailability* memory) {
  uint64_t bytes;
  if (!absl::SimpleAtoi(limit, &bytes)) {
    return;  // No limit file or "max".
  }
  memory->total_bytes = std::min(memory->total_bytes, bytes);
  uint64_t used = 0;
  if (!absl::SimpleAtoi(current, &used)) {
    used = 0;  // The limit alone still bounds available memory.
  }
  memory->available_bytes =
      std::min(memory->available_bytes, Remaining(bytes, used));
}

#if defined(__linux__)
std::string ReadFile(const std::string& path) {
  std::ifstream file(path);
  return std::string(std::istreambuf_iterator<char>(file), {});
}

// Limits apply hierarchically. Check the process's cgroup and its ancestors,
// including the mount root (often the only visible level in a container).
void ApplyCgroupLimits(std::string path, bool v2, MemoryAvailability* memory) {
  const std::string root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
  for (;;) {
    const std::string dir = root + path;
    ApplyLimit(ReadFile(dir + (v2 ? "/memory.max" : "/memory.limit_in_bytes")),
               ReadFile(dir + (v2 ? "/memory.current"
                                  : "/memory.usage_in_bytes")),
               memory);
    if (path.empty()) {
      return;
    }
    path.resize(path.rfind('/'));
  }
}

std::string CgroupPath(std::string_view groups, bool v2) {
  for (std::string_view line : absl::StrSplit(groups, '\n')) {
    const size_t first = line.find(':');
    const size_t last = line.find(":/");
    if (first >= last || last == std::string_view::npos) {
      continue;
    }
    const auto controllers = line.substr(first + 1, last - first - 1);
    const auto path = line.substr(last + 1);
    if (path == "/" || absl::StrContains(path, "/../") ||
        absl::EndsWith(path, "/..")) {
      continue;
    }
    if (v2 && controllers.empty()) {
      return std::string(path);
    }
    for (std::string_view name : absl::StrSplit(controllers, ',')) {
      if (!v2 && name == "memory") {
        return std::string(path);
      }
    }
  }
  return {};
}
#endif  // defined(__linux__)

}  // namespace

MemoryAvailability ParseMemoryAvailability(std::string_view meminfo,
                                           std::string_view limit,
                                           std::string_view current) {
  MemoryAvailability memory;
  for (std::string_view line : absl::StrSplit(meminfo, '\n')) {
    const size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
      continue;
    }
    if (line.substr(0, colon) == "MemTotal") {
      memory.total_bytes = ParseKiB(line.substr(colon + 1));
    } else if (line.substr(0, colon) == "MemAvailable") {
      memory.available_bytes = ParseKiB(line.substr(colon + 1));
    }
  }
  ApplyLimit(limit, current, &memory);
  return memory;
}

MemoryAvailability QueryMemoryAvailability() {
#if defined(_WIN32)
  MEMORYSTATUSEX status = {};
  status.dwLength = sizeof(status);
  if (GlobalMemoryStatusEx(&status)) {
    return {status.ullTotalPhys, status.ullAvailPhys};
  }
  return {};
#elif defined(__linux__)
  auto memory = ParseMemoryAvailability(ReadFile("/proc/meminfo"));
  const std::string groups = ReadFile("/proc/self/cgroup");
  ApplyCgroupLimits(CgroupPath(groups, true), true, &memory);
  ApplyCgroupLimits(CgroupPath(groups, false), false, &memory);
  return memory;
#else
  return {};
#endif
}

bool IsRamPoor(uint64_t bank_bytes, uint64_t available_bytes) {
  // Subtract before comparing so neither side of 5 * bank > 6 * available
  // can overflow, and equality still selects buffered ring reads.
  return Remaining(bank_bytes, available_bytes) > available_bytes / 5;
}

DirectIoMode CacheDirectIoMode(DirectIoMode mode, bool ram_poor,
                               bool to_host_tier) {
  if (mode == DirectIoMode::kAuto && !ram_poor && !to_host_tier) {
    return DirectIoMode::kOff;
  }
  return mode;
}

uint64_t PinCapBytes(uint64_t total_bytes) {
  return Remaining(total_bytes / 2, 4 * kGiB);
}

uint64_t HostTierBudgetBytes(uint64_t bank_bytes, MemoryAvailability memory,
                             std::optional<uint64_t> host_staging_bytes) {
  if (host_staging_bytes.has_value()) {
    return *host_staging_bytes;
  }
  const uint64_t target = IsRamPoor(bank_bytes, memory.available_bytes)
                              ? Remaining(memory.available_bytes, 8 * kGiB)
                              : bank_bytes;
  return std::min(PinCapBytes(memory.total_bytes), target);
}

bool CanGrowHostTier(uint64_t available_bytes) {
  return available_bytes >= 4 * kGiB;
}

}  // namespace weight_loader::streaming
