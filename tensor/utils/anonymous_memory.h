/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_UTILS_ANONYMOUS_MEMORY_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_UTILS_ANONYMOUS_MEMORY_H_

#include <cstddef>

namespace litert::tensor {

// Portable wrappers for anonymous (not file-backed), zero-filled, read/write
// memory mapped directly from the OS: `mmap(MAP_ANONYMOUS)` on POSIX and
// `VirtualAlloc` on Windows. The memory lives outside the `malloc` heap, so
// freeing it returns it to the OS right away.

// The OS page size, or 4096 if it is unknown.
size_t SystemPageSize();

// Maps at least `size` bytes whose address is a multiple of `alignment` (a
// power of two; values up to the page size, including 0, need no extra
// alignment). Returns nullptr if `size` is 0, if mapping fails, if the platform
// has no such API, or if it can't provide `alignment` (Windows only provides
// its allocation granularity, typically 64 KiB).
void* AllocateAnonymousMemory(size_t size, size_t alignment = 0);

// Unmaps memory returned by `AllocateAnonymousMemory(size, ...)`. No-op for
// nullptr.
void FreeAnonymousMemory(void* ptr, size_t size);

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_UTILS_ANONYMOUS_MEMORY_H_
