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

#include "weight_loader/streaming/stream_packing.h"

#include <set>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "weight_loader/streaming/stream_metrics.h"

namespace weight_loader::streaming {
namespace {

TEST(StreamPackingTest, KnownPackingsAreStreamed) {
  EXPECT_TRUE(IsStreamedPacking("odml.expert_records.v1"));
  EXPECT_TRUE(IsStreamedPacking("odml.expert_records.v2"));
  EXPECT_TRUE(IsStreamedPacking("odml.moe_expert_records.v1"));
  EXPECT_TRUE(IsStreamedPacking("mldrift_moe_expert_records"));
  EXPECT_TRUE(IsStreamedPacking(kExpertRecordsPackingV1));
  EXPECT_TRUE(IsStreamedPacking(kExpertRecordsPackingV2));
  EXPECT_TRUE(IsStreamedPacking(kMoeExpertRecordsPackingV1));
  EXPECT_TRUE(IsStreamedPacking(kMlDriftMoeExpertRecordsPacking));
}

TEST(StreamPackingTest, EverythingElseIsNot) {
  EXPECT_FALSE(IsStreamedPacking(nullptr));
  EXPECT_FALSE(IsStreamedPacking(""));
  EXPECT_FALSE(IsStreamedPacking("odml.expert_records"));
  EXPECT_FALSE(IsStreamedPacking("odml.expert_records.v3"));
  EXPECT_FALSE(IsStreamedPacking("odml.expert_records.v1 "));
  EXPECT_FALSE(IsStreamedPacking("odml.expert_records.v2 "));
  EXPECT_FALSE(IsStreamedPacking("ODML.EXPERT_RECORDS.V1"));
  EXPECT_FALSE(IsStreamedPacking("some_other_packing"));
}

// The banks of lookup-table experts are streamed, under their own packing.
TEST(StreamPackingTest, LutMoeRecordsAreStreamed) {
  EXPECT_STREQ(kLutMoeRecordsPackingV1, "odml.lut_moe_records.v1");
  EXPECT_TRUE(IsStreamedPacking(kLutMoeRecordsPackingV1));
  EXPECT_TRUE(IsStreamedPacking("odml.lut_moe_records.v1"));
  // They are not records of the windowed MoE op.
  EXPECT_EQ(ExpertRecordFormatOfPacking(kLutMoeRecordsPackingV1), 0);
  // Nothing that only looks like the packing is it.
  EXPECT_FALSE(IsStreamedPacking("odml.lut_moe_records"));
  EXPECT_FALSE(IsStreamedPacking("odml.lut_moe_records.v2"));
  EXPECT_FALSE(IsStreamedPacking("odml.lut_moe_records.v1 "));
  EXPECT_FALSE(IsStreamedPacking("ODML.LUT_MOE_RECORDS.V1"));
}

// The new packing changes nothing about the others: their names, that they
// are streamed, and the record format that the two windowed ones say.
TEST(StreamPackingTest, OtherPackingsKeepTheirMeaning) {
  EXPECT_STREQ(kExpertRecordsPackingV1, "odml.expert_records.v1");
  EXPECT_STREQ(kExpertRecordsPackingV2, "odml.expert_records.v2");
  EXPECT_STREQ(kMoeExpertRecordsPackingV1, "odml.moe_expert_records.v1");
  EXPECT_STREQ(kMlDriftMoeExpertRecordsPacking, "mldrift_moe_expert_records");
  const char* const others[] = {
      kExpertRecordsPackingV1, kExpertRecordsPackingV2,
      kMoeExpertRecordsPackingV1, kMlDriftMoeExpertRecordsPacking};
  for (const char* packing : others) {
    EXPECT_TRUE(IsStreamedPacking(packing)) << packing;
    EXPECT_STRNE(packing, kLutMoeRecordsPackingV1);
  }
  EXPECT_EQ(ExpertRecordFormatOfPacking(kExpertRecordsPackingV1), 1);
  EXPECT_EQ(ExpertRecordFormatOfPacking(kExpertRecordsPackingV2), 2);
  EXPECT_EQ(ExpertRecordFormatOfPacking(kMoeExpertRecordsPackingV1), 0);
  EXPECT_EQ(ExpertRecordFormatOfPacking(kMlDriftMoeExpertRecordsPacking), 0);
}

// The two packings of the windowed MoE op say the format of their records.
TEST(StreamPackingTest, RecordFormatOfPacking) {
  EXPECT_STREQ(kExpertRecordsPackingV1, "odml.expert_records.v1");
  EXPECT_STREQ(kExpertRecordsPackingV2, "odml.expert_records.v2");
  EXPECT_EQ(ExpertRecordFormatOfPacking(kExpertRecordsPackingV1), 1);
  EXPECT_EQ(ExpertRecordFormatOfPacking(kExpertRecordsPackingV2), 2);
  EXPECT_EQ(ExpertRecordFormatOfPacking("odml.expert_records.v1"), 1);
  EXPECT_EQ(ExpertRecordFormatOfPacking("odml.expert_records.v2"), 2);
  // No other packing has one: not those of the other ops, and nothing that
  // only looks like one of the two.
  EXPECT_EQ(ExpertRecordFormatOfPacking(nullptr), 0);
  EXPECT_EQ(ExpertRecordFormatOfPacking(""), 0);
  EXPECT_EQ(ExpertRecordFormatOfPacking(kMoeExpertRecordsPackingV1), 0);
  EXPECT_EQ(ExpertRecordFormatOfPacking(kMlDriftMoeExpertRecordsPacking), 0);
  EXPECT_EQ(ExpertRecordFormatOfPacking("odml.expert_records"), 0);
  EXPECT_EQ(ExpertRecordFormatOfPacking("odml.expert_records.v3"), 0);
  EXPECT_EQ(ExpertRecordFormatOfPacking("odml.expert_records.v2 "), 0);
  EXPECT_EQ(ExpertRecordFormatOfPacking("ODML.EXPERT_RECORDS.V2"), 0);
}

TEST(StreamMetricsTest, NamesAreDistinctAndPrefixed) {
  std::set<std::string> names;
  for (const char* name : kStreamMetricNames) {
    EXPECT_THAT(name, testing::StartsWith("moe_stream_"));
    EXPECT_TRUE(names.insert(name).second) << name;
  }
  EXPECT_EQ(names.size(), 19);
  EXPECT_EQ(kNumStreamMetrics, 19);
  EXPECT_EQ(kNumDynamicStreamMetrics, 16);
  // The static values come after the dynamic counters.
  EXPECT_STREQ(kStreamMetricNames[kNumDynamicStreamMetrics], kMetricDirectIo);
  EXPECT_STREQ(kStreamMetricNames[kNumDynamicStreamMetrics - 1], kMetricErrors);
}

TEST(StreamMetricsTest, NamesMatchTheContract) {
  EXPECT_STREQ(kMetricPrefetches, "moe_stream_prefetches");
  EXPECT_STREQ(kMetricCacheHits, "moe_stream_cache_hits");
  EXPECT_STREQ(kMetricCacheMisses, "moe_stream_cache_misses");
  EXPECT_STREQ(kMetricReselectHits, "moe_stream_reselect_hits");
  EXPECT_STREQ(kMetricReads, "moe_stream_reads");
  EXPECT_STREQ(kMetricBytesRead, "moe_stream_bytes_read");
  EXPECT_STREQ(kMetricIoWaitUs, "moe_stream_io_wait_us");
  EXPECT_STREQ(kMetricStalls, "moe_stream_stalls");
  EXPECT_STREQ(kMetricStallUs, "moe_stream_stall_us");
  EXPECT_STREQ(kMetricDoorbells, "moe_stream_doorbells");
  EXPECT_STREQ(kMetricBypassedDoorbells, "moe_stream_bypassed_doorbells");
  EXPECT_STREQ(kMetricHostReads, "moe_stream_host_reads");
  EXPECT_STREQ(kMetricH2dCopies, "moe_stream_h2d_copies");
  EXPECT_STREQ(kMetricVictimVramHits, "moe_stream_victim_vram_hits");
  EXPECT_STREQ(kMetricVictimHostHits, "moe_stream_victim_host_hits");
  EXPECT_STREQ(kMetricErrors, "moe_stream_errors");
  EXPECT_STREQ(kMetricDirectIo, "moe_stream_direct_io");
  EXPECT_STREQ(kMetricDeviceBytes, "moe_stream_device_bytes");
  EXPECT_STREQ(kMetricPinnedHostBytes, "moe_stream_pinned_host_bytes");
}

TEST(StreamMetricsTest, CacheMetricNamesAreDistinctAndPrefixed) {
  std::set<std::string> names(std::begin(kStreamMetricNames),
                              std::end(kStreamMetricNames));
  for (const char* name : kCacheStreamMetricNames) {
    EXPECT_THAT(name, testing::StartsWith("moe_stream_"));
    EXPECT_TRUE(names.insert(name).second) << name;
  }
  EXPECT_EQ(kNumCacheStreamMetrics, 4);
  EXPECT_EQ(kNumDynamicCacheStreamMetrics, 3);
  EXPECT_STREQ(kMetricInlineFills, "moe_stream_inline_fills");
  EXPECT_STREQ(kMetricEvictions, "moe_stream_evictions");
  EXPECT_STREQ(kMetricBankFills, "moe_stream_bank_fills");
  EXPECT_STREQ(kMetricBorrowedDeviceBytes, "moe_stream_borrowed_device_bytes");
}

}  // namespace
}  // namespace weight_loader::streaming
