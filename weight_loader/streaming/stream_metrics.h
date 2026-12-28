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

#ifndef THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_STREAM_METRICS_H_
#define THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_STREAM_METRICS_H_

namespace weight_loader::streaming {

// Names of the int64 metrics that a backend reports for streamed expert banks
// through Start/StopMetricsCollection. Every backend uses these names, so a
// client reads them the same way whatever runs the model.
//
// Dynamic counters: deltas over the collection window.

// Loads started ahead of use (the initial window, or a lookahead router).
inline constexpr char kMetricPrefetches[] = "moe_stream_prefetches";
// Wanted experts that were resident when they were used.
inline constexpr char kMetricCacheHits[] = "moe_stream_cache_hits";
// Wanted experts that had to be loaded.
inline constexpr char kMetricCacheMisses[] = "moe_stream_cache_misses";
// Router steps that selected the expert the evicted slot already held, and so
// needed no load.
inline constexpr char kMetricReselectHits[] = "moe_stream_reselect_hits";
// Records read from storage, and their bytes.
inline constexpr char kMetricReads[] = "moe_stream_reads";
inline constexpr char kMetricBytesRead[] = "moe_stream_bytes_read";
// Time that readers spent in storage reads, microseconds.
inline constexpr char kMetricIoWaitUs[] = "moe_stream_io_wait_us";
// Times that compute had to wait for a record, and for how long, microseconds.
inline constexpr char kMetricStalls[] = "moe_stream_stalls";
inline constexpr char kMetricStallUs[] = "moe_stream_stall_us";
// Requests from the device to the host, and steps that needed none.
inline constexpr char kMetricDoorbells[] = "moe_stream_doorbells";
inline constexpr char kMetricBypassedDoorbells[] =
    "moe_stream_bypassed_doorbells";
// Records that compute read from host memory instead of device memory.
inline constexpr char kMetricHostReads[] = "moe_stream_host_reads";
// Records copied from host memory to device memory.
inline constexpr char kMetricH2dCopies[] = "moe_stream_h2d_copies";
// Evicted records reused from the device-RAM victim cache without an H2D copy.
inline constexpr char kMetricVictimVramHits[] = "moe_stream_victim_vram_hits";
// Evicted records reused from the host-RAM victim cache without storage I/O.
inline constexpr char kMetricVictimHostHits[] = "moe_stream_victim_host_hits";
// Failed loads.
inline constexpr char kMetricErrors[] = "moe_stream_errors";

// Static values: the state when collection stops.

// 1 when records are read with direct I/O (no page cache), 0 when buffered.
inline constexpr char kMetricDirectIo[] = "moe_stream_direct_io";
// Device memory and pinned host memory held for resident experts, bytes.
inline constexpr char kMetricDeviceBytes[] = "moe_stream_device_bytes";
inline constexpr char kMetricPinnedHostBytes[] = "moe_stream_pinned_host_bytes";

// Every name above, dynamic counters first.
inline constexpr const char* kStreamMetricNames[] = {
    kMetricPrefetches,
    kMetricCacheHits,
    kMetricCacheMisses,
    kMetricReselectHits,
    kMetricReads,
    kMetricBytesRead,
    kMetricIoWaitUs,
    kMetricStalls,
    kMetricStallUs,
    kMetricDoorbells,
    kMetricBypassedDoorbells,
    kMetricHostReads,
    kMetricH2dCopies,
    kMetricVictimVramHits,
    kMetricVictimHostHits,
    kMetricErrors,
    kMetricDirectIo,
    kMetricDeviceBytes,
    kMetricPinnedHostBytes,
};
inline constexpr int kNumStreamMetrics =
    sizeof(kStreamMetricNames) / sizeof(kStreamMetricNames[0]);
// The first kNumDynamicStreamMetrics names are the dynamic counters.
inline constexpr int kNumDynamicStreamMetrics = 16;

// Additional metrics reported by sessions with LUT MoE cache groups:
// dynamic counters first, then static gauges.
inline constexpr char kMetricInlineFills[] = "moe_stream_inline_fills";
inline constexpr char kMetricEvictions[] = "moe_stream_evictions";
inline constexpr char kMetricBankFills[] = "moe_stream_bank_fills";
inline constexpr char kMetricBorrowedDeviceBytes[] =
    "moe_stream_borrowed_device_bytes";

inline constexpr const char* kCacheStreamMetricNames[] = {
    kMetricInlineFills,
    kMetricEvictions,
    kMetricBankFills,
    kMetricBorrowedDeviceBytes,
};
inline constexpr int kNumCacheStreamMetrics =
    sizeof(kCacheStreamMetricNames) / sizeof(kCacheStreamMetricNames[0]);
inline constexpr int kNumDynamicCacheStreamMetrics = 3;

}  // namespace weight_loader::streaming

#endif  // THIRD_PARTY_ODML_LITERT_WEIGHT_LOADER_STREAMING_STREAM_METRICS_H_
