// Copyright 2026 Amlogic, Inc.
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

#include "litert/vendors/amlogic/core/amlogic_dispatch_info.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

bool ParseAmlogicPartitionCallInfo(const char* call_info, int* subgraph_idx) {
  if (call_info == nullptr || subgraph_idx == nullptr) {
    return false;
  }
  constexpr char kPrefix[] = "aml_partition_";
  constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
  if (std::strncmp(call_info, kPrefix, kPrefixLen) != 0) {
    return false;
  }
  const char* digits = call_info + kPrefixLen;
  if (*digits == '\0') {
    return false;
  }
  int value = 0;
  for (const char* cursor = digits; *cursor != '\0'; ++cursor) {
    if (*cursor < '0' || *cursor > '9') {
      return false;
    }
    const int digit = *cursor - '0';
    if (value > (std::numeric_limits<int>::max() - digit) / 10) {
      return false;
    }
    value = value * 10 + digit;
  }
  *subgraph_idx = value;
  return true;
}
