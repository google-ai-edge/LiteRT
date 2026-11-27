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

#include <cstddef>
#include <cstdint>
#include <cstring>

#include <gtest/gtest.h>

namespace litert::tensor {
namespace {

TEST(AnonymousMemoryTest, PageSizeIsAPowerOfTwo) {
  const size_t page_size = SystemPageSize();
  EXPECT_GT(page_size, 0);
  EXPECT_EQ(page_size & (page_size - 1), 0);
}

TEST(AnonymousMemoryTest, AllocatesZeroFilledWritableMemory) {
  constexpr size_t kSize = 3 * 4096 + 17;
  auto* ptr = static_cast<uint8_t*>(AllocateAnonymousMemory(kSize));
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % SystemPageSize(), 0);
  for (size_t i = 0; i < kSize; ++i) {
    ASSERT_EQ(ptr[i], 0) << i;
  }
  std::memset(ptr, 0xAB, kSize);
  EXPECT_EQ(ptr[kSize - 1], 0xAB);
  FreeAnonymousMemory(ptr, kSize);
}

TEST(AnonymousMemoryTest, HonorsLargeAlignment) {
  constexpr size_t kTwoMiB = size_t{2} << 20;
  constexpr size_t kSize = 3 * kTwoMiB;
  void* ptr = AllocateAnonymousMemory(kSize, kTwoMiB);
#if defined(_WIN32)
  // Windows only aligns to its allocation granularity.
  EXPECT_EQ(ptr, nullptr);
#else
  ASSERT_NE(ptr, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % kTwoMiB, 0);
  std::memset(ptr, 1, kSize);
#endif
  FreeAnonymousMemory(ptr, kSize);
}

TEST(AnonymousMemoryTest, HonorsLargeAlignmentForPartialPageSizes) {
  constexpr size_t kTwoMiB = size_t{2} << 20;
  constexpr size_t kSize = 3 * 4096 + 17;
  for (int i = 0; i < 64; ++i) {
    auto* ptr = static_cast<uint8_t*>(AllocateAnonymousMemory(kSize, kTwoMiB));
#if defined(_WIN32)
    EXPECT_EQ(ptr, nullptr);
#else
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % kTwoMiB, 0);
    std::memset(ptr, 1, kSize);
#endif
    FreeAnonymousMemory(ptr, kSize);
  }
}

TEST(AnonymousMemoryTest, RejectsInvalidRequests) {
  EXPECT_EQ(AllocateAnonymousMemory(0), nullptr);
  EXPECT_EQ(AllocateAnonymousMemory(4096, /*alignment=*/3 * 4096), nullptr);
  FreeAnonymousMemory(nullptr, 4096);
}

}  // namespace
}  // namespace litert::tensor
