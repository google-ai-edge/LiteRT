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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DUMP_OUTPUTS_SPEC_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DUMP_OUTPUTS_SPEC_H_

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace litert::nvidia {

inline constexpr int kDefaultDumpOutputsMaxSteps = 8;
inline constexpr size_t kDefaultDumpOutputsMaxBytes = size_t{16} << 20;

// Parsed value of LITERT_NVIDIA_DISPATCH_DUMP_OUTPUTS:
//   <dir>[:<max_steps>[:<max_mb>]]
// A leading Windows drive-letter prefix ("C:\...", "C:/...", or "\\?\C:\...")
// is treated as part of <dir> rather than as a field separator.
struct DumpOutputsConfig {
  std::string dir;
  int max_steps = kDefaultDumpOutputsMaxSteps;
  size_t max_bytes = kDefaultDumpOutputsMaxBytes;
};

namespace dump_outputs_spec_internal {

inline bool IsAsciiAlpha(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool IsPathSeparator(char c) { return c == '\\' || c == '/'; }

// Byte offset at which to begin searching for the ':' field delimiter in a
// non-null, NUL-terminated spec string.
inline size_t ColonSearchOffset(const char* spec) {
  size_t drive_pos = 0;
  if (IsPathSeparator(spec[0]) && IsPathSeparator(spec[1]) && spec[2] == '?' &&
      IsPathSeparator(spec[3])) {
    drive_pos = 4;
  }
  if (IsAsciiAlpha(spec[drive_pos]) && spec[drive_pos + 1] == ':' &&
      IsPathSeparator(spec[drive_pos + 2])) {
    return drive_pos + 2;
  }
  return 0;
}

}  // namespace dump_outputs_spec_internal

inline DumpOutputsConfig ParseDumpOutputsSpec(const char* spec) {
  DumpOutputsConfig config;
  if (spec == nullptr || spec[0] == '\0') {
    return config;
  }
  const size_t search_offset =
      dump_outputs_spec_internal::ColonSearchOffset(spec);
  const char* colon = std::strchr(spec + search_offset, ':');
  if (colon == nullptr) {
    config.dir = spec;
    return config;
  }
  config.dir.assign(spec, colon);

  const int steps = std::atoi(colon + 1);
  if (steps > 0) {
    config.max_steps = steps;
  }

  const char* second = std::strchr(colon + 1, ':');
  if (second != nullptr) {
    char* end = nullptr;
    const long long mb = std::strtoll(second + 1, &end, 10);
    constexpr size_t kMaxMb = std::numeric_limits<size_t>::max() >> 20;
    if (end != second + 1 && mb > 0 && static_cast<size_t>(mb) <= kMaxMb) {
      config.max_bytes = static_cast<size_t>(mb) << 20;
    }
  }
  return config;
}

// Formats the per-context file tag shared by CUDA graph autopsy, timeline,
// DOT, and engine-info dumps. The first context for a given sanitized function
// name (`function_ordinal == 0`) keeps the bare name so single-model captures
// match existing tooling; later contexts sharing the same function name (such
// as a drafter beside a base model in one process) append ".c<context_id>"
// using '.' rather than '_' so "<tag>_" DOT prefix matching never collides.
inline std::string FormatGraphDebugTag(const std::string& sanitized_function,
                                       int function_ordinal, int context_id) {
  if (function_ordinal <= 0) {
    return sanitized_function;
  }
  return sanitized_function + ".c" + std::to_string(context_id);
}

// Extracts the trailing filename component from a POSIX or Windows path, or
// returns an empty string when empty.
inline std::string PathBasename(const std::string& path) {
  if (path.empty()) {
    return {};
  }
  size_t end = path.size();
  while (end > 0 &&
         dump_outputs_spec_internal::IsPathSeparator(path[end - 1])) {
    --end;
  }
  if (end == 0) {
    return {};
  }
  size_t start = end;
  while (start > 0 &&
         !dump_outputs_spec_internal::IsPathSeparator(path[start - 1])) {
    --start;
  }
  return path.substr(start, end - start);
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_DUMP_OUTPUTS_SPEC_H_
