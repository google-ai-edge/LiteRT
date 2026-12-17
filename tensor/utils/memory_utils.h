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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_UTILS_MEMORY_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_UTILS_MEMORY_UTILS_H_

#include <cstddef>

namespace litert::tensor {

// The virtual memory page size of the OS (e.g. 4 KiB on x86-64 Linux and
// Windows, 16 KiB on Apple silicon); 4096 if it cannot be queried.
size_t GetOsPageSize();

// Pages in `[data, data + size)` (typically a memory-mapped checkpoint region
// about to be copied by one thread): asks the OS to read the range ahead
// (`MADV_WILLNEED` / `PrefetchVirtualMemory`) and touches one byte of every
// page, including the last partial one, from up to `max_threads` workers of
// the shared `ParallelFor` pool, so cold pages fault in concurrently instead
// of one at a time. Ranges smaller than `min_bytes` are left alone. Only reads
// the range.
void PrefaultPagesInParallel(const void* data, size_t size,
                             size_t min_bytes = size_t{64} << 20,
                             size_t max_threads = 8);

}  // namespace litert::tensor

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_UTILS_MEMORY_UTILS_H_
