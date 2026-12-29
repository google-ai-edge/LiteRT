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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_WEIGHT_FILE_RANGE_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_WEIGHT_FILE_RANGE_H_

#include <cstdint>

namespace weight_loader {

// Where the bytes of an external buffer are in a file.
//
// A plain struct that crosses the boundary to dynamically loaded accelerators,
// so fields are only ever appended.
struct WeightFileRange {
  // sizeof(WeightFileRange) as the caller knows it. The loader fills only the
  // fields that fit, so fields can be appended later.
  uint32_t struct_size = sizeof(WeightFileRange);
  // POSIX: an open descriptor that the loader keeps, or -1. Always -1 on
  // Windows.
  int fd = -1;
  // Windows: the file HANDLE that the loader keeps, or nullptr. nullptr
  // elsewhere.
  void* os_file_handle = nullptr;
  // Path of the file, "" when the loader only has a descriptor or handle.
  // NUL-terminated UTF-8, never null.
  const char* path = "";
  // Absolute offset of the first byte in the file.
  uint64_t offset = 0;
  // Number of bytes.
  uint64_t length = 0;
};

}  // namespace weight_loader

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_WEIGHT_FILE_RANGE_H_
