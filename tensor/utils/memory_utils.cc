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

#include "tensor/utils/memory_utils.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "tensor/utils/parallel.h"

namespace litert::tensor {

size_t GetOsPageSize() {
  constexpr size_t kFallback = 4096;
#if defined(_WIN32)
  SYSTEM_INFO info = {};
  GetSystemInfo(&info);
  const size_t page = info.dwPageSize;
  return page > 0 && (page & (page - 1)) == 0 ? page : kFallback;
#else
  const int64_t page = sysconf(_SC_PAGESIZE);
  // The page size is a power of two; anything else falls back.
  return page > 0 && (page & (page - 1)) == 0 ? static_cast<size_t>(page)
                                              : kFallback;
#endif
}

void PrefaultPagesInParallel(const void* data, size_t size, size_t min_bytes,
                             size_t max_threads) {
  if (data == nullptr || size == 0 || size < min_bytes) return;
  const size_t page = GetOsPageSize();
  const uintptr_t begin = reinterpret_cast<uintptr_t>(data);
  const uintptr_t aligned_begin = begin & ~(static_cast<uintptr_t>(page) - 1);
#if defined(_WIN32)
  // `PrefetchVirtualMemory` (Windows 8+), resolved at run time because the
  // toolchain's `_WIN32_WINNT` may predate it.
  struct MemoryRange {
    void* address;
    size_t bytes;
  };
  using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, MemoryRange*, ULONG);
  static const PrefetchFn prefetch = []() -> PrefetchFn {
    HMODULE kernel32 = GetModuleHandleW(L"kernel32.dll");
    if (kernel32 == nullptr) return nullptr;
    // Cast through `void*` to avoid `-Wcast-function-type`.
    return reinterpret_cast<PrefetchFn>(reinterpret_cast<void*>(
        GetProcAddress(kernel32, "PrefetchVirtualMemory")));
  }();
  if (prefetch != nullptr) {
    MemoryRange range{reinterpret_cast<void*>(aligned_begin),
                      begin + size - aligned_begin};
    prefetch(GetCurrentProcess(), 1, &range, 0);
  }
#elif (defined(__linux__) || defined(__APPLE__)) && defined(MADV_WILLNEED)
  madvise(reinterpret_cast<void*>(aligned_begin), begin + size - aligned_begin,
          MADV_WILLNEED);
#endif
  // Page `p` covers `[aligned_begin + p * page, ...)`; touch its first byte
  // inside the range (the first page starts at `data`).
  const size_t pages = (begin + size - aligned_begin + page - 1) / page;
  const auto* bytes = static_cast<const volatile uint8_t*>(data);
  // `ParallelFor` treats `max_threads <= 1` (including 0) as serial.
  const size_t threads = std::max<size_t>(1, max_threads);
  ParallelFor(
      pages, /*min_grain=*/std::max<size_t>(1, pages / threads),
      [&](size_t first, size_t last) {
        uint8_t sink = 0;
        for (size_t p = first; p < last; ++p) {
          const uintptr_t addr = std::max(aligned_begin + p * page, begin);
          sink ^= bytes[addr - begin];
        }
        (void)sink;
      },
      max_threads);
}

}  // namespace litert::tensor
