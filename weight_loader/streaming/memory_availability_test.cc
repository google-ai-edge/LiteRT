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

#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

#include <gtest/gtest.h>
#include "weight_loader/streaming/expert_record_source.h"

namespace weight_loader::streaming {
namespace {

constexpr uint64_t kGiB = uint64_t{1} << 30;

TEST(MemoryAvailabilityTest, ParsesMemAvailableAndCgroupLimit) {
  constexpr std::string_view kInfo =
      "MemTotal:        32768 kB\nMemFree: 100 kB\nMemAvailable: 16384 kB\n";
  auto memory = ParseMemoryAvailability(kInfo, "max\n", "5000");
  EXPECT_EQ(memory.total_bytes, 32 << 20);
  EXPECT_EQ(memory.available_bytes, 16 << 20);
  memory = ParseMemoryAvailability(kInfo, "20000000\n", "12000000\n");
  EXPECT_EQ(memory.total_bytes, 20000000);
  EXPECT_EQ(memory.available_bytes, 8000000);
  memory = ParseMemoryAvailability(kInfo, "16000", "17000");
  EXPECT_EQ(memory.available_bytes, 0);
  memory = ParseMemoryAvailability(kInfo, "9223372036854771712", "4000");
  EXPECT_EQ(memory.available_bytes, 16 << 20);
  EXPECT_EQ(memory.total_bytes, 32 << 20);
}

TEST(MemoryAvailabilityTest, MissingAndMalformedFieldsAreUnknown) {
  auto memory = ParseMemoryAvailability("MemFree: 1000 kB\n");
  EXPECT_EQ(memory.total_bytes, 0);
  EXPECT_EQ(memory.available_bytes, 0);
  memory = ParseMemoryAvailability(
      "MemTotal: 18446744073709551615 kB\nMemAvailable: -10 kB\n");
  EXPECT_EQ(memory.total_bytes, 0);
  EXPECT_EQ(memory.available_bytes, 0);
}

TEST(MemoryAvailabilityTest, DirectIoAutoIsOnAbove1Point2TimesAvailable) {
  EXPECT_FALSE(IsRamPoor(119, 100));
  EXPECT_FALSE(IsRamPoor(120, 100));
  EXPECT_TRUE(IsRamPoor(121, 100));
  EXPECT_FALSE(IsRamPoor(121, 101));
  EXPECT_TRUE(IsRamPoor(122, 101));
  EXPECT_TRUE(IsRamPoor(1, 0));
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  EXPECT_FALSE(IsRamPoor(kMax, kMax - 1));
  EXPECT_TRUE(IsRamPoor(kMax, kMax / 2));
  EXPECT_EQ(CacheDirectIoMode(DirectIoMode::kAuto, IsRamPoor(120, 100), false),
            DirectIoMode::kOff);
  EXPECT_EQ(CacheDirectIoMode(DirectIoMode::kAuto, IsRamPoor(121, 100), false),
            DirectIoMode::kAuto);
  EXPECT_EQ(CacheDirectIoMode(DirectIoMode::kAuto, false, true),
            DirectIoMode::kAuto);
  EXPECT_EQ(CacheDirectIoMode(DirectIoMode::kOff, true, true),
            DirectIoMode::kOff);
  EXPECT_EQ(CacheDirectIoMode(DirectIoMode::kRequired, false, false),
            DirectIoMode::kRequired);
}

TEST(MemoryAvailabilityTest, PinCapIsHalfOfRamMinus4GiB) {
  EXPECT_EQ(PinCapBytes(7 * kGiB), 0);
  EXPECT_EQ(PinCapBytes(8 * kGiB), 0);
  EXPECT_EQ(PinCapBytes(32 * kGiB), 12 * kGiB);
}

TEST(MemoryAvailabilityTest, HostBudgetFollowsThePolicyTable) {
  constexpr MemoryAvailability kLarge{125'000'000'000, 96 * kGiB};
  constexpr MemoryAvailability kSmall{32'000'000'000, 24 * kGiB};
  constexpr uint64_t kSmallerBank = 49'630'000'000;
  constexpr uint64_t kLargerBank = 63'420'000'000;
  struct Row {
    MemoryAvailability memory;
    uint64_t bank;
    std::optional<uint64_t> override_bytes;
    uint64_t expected;
  };
  const Row rows[] = {
      {kLarge, kSmallerBank, std::nullopt, kSmallerBank},
      {kLarge, kLargerBank, std::nullopt, 62'500'000'000 - 4 * kGiB},
      {kSmall, kSmallerBank, std::nullopt, 16'000'000'000 - 4 * kGiB},
      {kSmall, kLargerBank, std::nullopt, 16'000'000'000 - 4 * kGiB},
      {{32 * kGiB, 12 * kGiB}, kSmallerBank, std::nullopt, 4 * kGiB},
      {{32 * kGiB, 7 * kGiB}, kSmallerBank, std::nullopt, 0},
      {kLarge, kSmallerBank, 0, 0},
      {kSmall, kLargerBank, 16 * kGiB, 16 * kGiB},
  };
  for (const auto& row : rows) {
    EXPECT_EQ(HostTierBudgetBytes(row.bank, row.memory, row.override_bytes),
              row.expected)
        << row.memory.available_bytes << " available for " << row.bank;
  }
}

TEST(MemoryAvailabilityTest, GrowthStopsBelowReserve) {
  EXPECT_TRUE(CanGrowHostTier(4 * kGiB));
  EXPECT_FALSE(CanGrowHostTier(4 * kGiB - 1));
  EXPECT_FALSE(CanGrowHostTier(0));
}

}  // namespace
}  // namespace weight_loader::streaming
