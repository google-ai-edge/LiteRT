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

#include "tensor/utils/anonymous_memory.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cstddef>
#include <cstdint>
#include <limits>

namespace litert::tensor {

size_t SystemPageSize() {
#if defined(_WIN32)
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  return info.dwPageSize > 0 ? static_cast<size_t>(info.dwPageSize) : 4096;
#elif defined(__linux__) || defined(__APPLE__)
  const int64_t page_size = sysconf(_SC_PAGESIZE);
  return page_size > 0 ? static_cast<size_t>(page_size) : 4096;
#else
  return 4096;
#endif
}

void* AllocateAnonymousMemory(size_t size, size_t alignment) {
  if (size == 0 || (alignment & (alignment - 1)) != 0) return nullptr;
#if defined(_WIN32)
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  if (alignment > info.dwAllocationGranularity) return nullptr;
  return VirtualAlloc(/*lpAddress=*/nullptr, size, MEM_RESERVE | MEM_COMMIT,
                      PAGE_READWRITE);
#elif defined(__linux__) || defined(__APPLE__)
  const size_t page_size = SystemPageSize();
  if (alignment <= page_size) {
    void* ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, /*fd=*/-1, /*offset=*/0);
    return ptr == MAP_FAILED ? nullptr : ptr;
  }
  // Over-maps by `alignment - page_size` (the mapping is page-aligned) and
  // unmaps the unaligned head and the tail. Every size is a whole number of
  // pages, since `munmap` needs a page-aligned address.
  if (size > std::numeric_limits<size_t>::max() - (page_size - 1)) {
    return nullptr;
  }
  const size_t rounded_size = (size + page_size - 1) / page_size * page_size;
  const size_t extra = alignment - page_size;
  if (rounded_size > std::numeric_limits<size_t>::max() - extra) {
    return nullptr;
  }
  const size_t mapped_size = rounded_size + extra;
  void* raw = mmap(nullptr, mapped_size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, /*fd=*/-1, /*offset=*/0);
  if (raw == MAP_FAILED) return nullptr;
  const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
  const uintptr_t aligned_addr =
      (raw_addr + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1);
  const size_t head = static_cast<size_t>(aligned_addr - raw_addr);
  const size_t tail = mapped_size - head - rounded_size;
  if (head > 0) (void)munmap(raw, head);
  if (tail > 0) {
    (void)munmap(reinterpret_cast<void*>(aligned_addr + rounded_size), tail);
  }
  return reinterpret_cast<void*>(aligned_addr);
#else
  (void)alignment;
  return nullptr;
#endif
}

void FreeAnonymousMemory(void* ptr, size_t size) {
  if (ptr == nullptr) return;
#if defined(_WIN32)
  (void)size;
  (void)VirtualFree(ptr, /*dwSize=*/0, MEM_RELEASE);
#elif defined(__linux__) || defined(__APPLE__)
  (void)munmap(ptr, size);
#else
  (void)size;
#endif
}

}  // namespace litert::tensor
