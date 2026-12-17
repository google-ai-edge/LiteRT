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

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

namespace litert::tensor {
namespace {

TEST(MemoryUtilsTest, OsPageSizeIsAPowerOfTwo) {
  const size_t page = GetOsPageSize();
  EXPECT_GE(page, 4096u);
  EXPECT_EQ(page & (page - 1), 0u);
}

TEST(MemoryUtilsTest, PrefaultReadsUnalignedRangesWithoutChangingThem) {
  // Odd offset and length (partial first and last pages), above the
  // threshold so the parallel path runs.
  std::vector<uint8_t> data(3 * GetOsPageSize() * 8 + 123);
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i);
  const std::vector<uint8_t> before = data;
  PrefaultPagesInParallel(data.data() + 7, data.size() - 7 - 5,
                          /*min_bytes=*/1, /*max_threads=*/4);
  EXPECT_EQ(data, before);
}

TEST(MemoryUtilsTest, PrefaultIgnoresEmptyAndSmallRanges) {
  std::vector<uint8_t> data(16, 1);
  PrefaultPagesInParallel(nullptr, 1 << 20, /*min_bytes=*/1);
  PrefaultPagesInParallel(data.data(), 0, /*min_bytes=*/0);
  PrefaultPagesInParallel(data.data(), data.size());  // Below 64 MiB.
  PrefaultPagesInParallel(data.data(), data.size(), /*min_bytes=*/1,
                          /*max_threads=*/1);
  EXPECT_EQ(data, std::vector<uint8_t>(16, 1));
}

TEST(MemoryUtilsTest, PrefaultWithZeroThreadsRunsSerially) {
  std::vector<uint8_t> data(3 * GetOsPageSize() + 11, 2);
  PrefaultPagesInParallel(data.data(), data.size(), /*min_bytes=*/0,
                          /*max_threads=*/0);
  EXPECT_EQ(data, std::vector<uint8_t>(data.size(), 2));
}

}  // namespace
}  // namespace litert::tensor
