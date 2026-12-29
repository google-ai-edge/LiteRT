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

// The trace of one streaming MoE session: what the session did and when, kept
// in memory while it runs and written as one JSON file when it stops.
//
// The file is in the Chrome Trace Event format (the object form, with
// "traceEvents"), so trace viewers open it, and has two more objects for an
// analyzer: "clock_sync", which relates the clock of the events to the other
// clocks of the machine, and "summary", the totals of the session.
//
// Pure host code: no device, no CUDA.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_TRACE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_TRACE_H_

#include <cstddef>
#include <cstdint>
#include <mutex>  // NOLINT(build/c++11)
#include <string>
#include <vector>

namespace litert::nvidia {

// The events of a trace. A span has a duration ("ph": "X"), an instant has
// none ("ph": "i").
enum class MoeStreamTraceEventType : uint8_t {
  // Instant, server thread: a new request of the device was seen.
  kDoorbellSeen,
  // Span, reader thread: one record was read from its source.
  kIoRead,
  // Instant, server thread: a record was published in the host ring.
  kHostPublish,
  // Span, transfer thread: a host-to-device copy waited to be started.
  kH2dQueueWait,
  // Span, transfer thread: a host-to-device copy, from its start until it was
  // found complete (or failed).
  kH2dTransfer,
  // Instant, server thread: a record was published in the device ring.
  kDevicePublish,
  // Span, the thread that enqueues the engine: the kernel launches of one
  // router-select plugin, and of one windowed MoE plugin.
  kRouterEnqueue,
  kMoeEnqueue,
};

// One event. Which fields mean something depends on the type; the others stay
// as they are here and are not written. Trivially copyable, of a fixed size.
struct MoeStreamTraceEvent {
  MoeStreamTraceEventType type = MoeStreamTraceEventType::kDoorbellSeen;
  // kIoRead: whether the source read with direct I/O.
  uint8_t direct_io = 0;
  // kIoRead, kH2dTransfer: the LiteRtStatus of the operation.
  int32_t status = 0;
  // When the instant was, or when the span began: MoeStreamMonotonicRawNs().
  uint64_t ts_ns = 0;
  // How long the span took; 0 for an instant.
  uint64_t dur_ns = 0;
  // The thread that recorded the event. Record() fills it.
  uint64_t tid = 0;
  // The group of the event: its external buffer id.
  uint32_t group = 0;
  int32_t slot = -1;
  int32_t expert = -1;
  // kDoorbellSeen: the request sequence number, the step of the device and
  // the number of reads that the request started.
  uint32_t seq = 0;
  uint32_t step = 0;
  uint32_t num_actions = 0;
  // kIoRead: the bytes that the read asked of its source (all of a record, or
  // the start of one). kH2dQueueWait, kH2dTransfer: the bytes of the copy.
  uint64_t bytes = 0;
  // kH2dTransfer: the bytes of a record that are payload.
  uint64_t payload_bytes = 0;
  // kIoRead, kH2dTransfer: the bytes from one record to the next.
  uint32_t record_stride = 0;
  // kIoRead: the read calls made to the operating system and those of them
  // that came back short, the time in the read from storage and the time in
  // the check of the scales.
  uint32_t syscalls = 0;
  uint32_t short_reads = 0;
  uint64_t pread_ns = 0;
  uint64_t validate_scales_ns = 0;
};

// One windowed group of a session, for the summary of its trace.
struct MoeStreamTraceGroupSummary {
  uint32_t group = 0;
  int32_t window = 0;
  uint32_t num_experts = 0;
  uint32_t record_stride = 0;
  uint32_t active_payload_bytes = 0;
  uint32_t h2d_bytes_per_copy = 0;
  // The bytes that one read of a record asks of the source.
  uint32_t read_bytes_per_record = 0;
  bool direct_io = false;
  bool device_ring = false;
  // Whether the group has a device ready table.
  bool device_ready_table = false;
};

// The totals of a session, written as the "summary" of its trace.
struct MoeStreamTraceSummary {
  int64_t total_reads = 0;
  int64_t total_os_read_syscalls = 0;
  int64_t total_short_reads = 0;
  int64_t total_bytes_read = 0;
  int64_t total_h2d_copies = 0;
  int64_t total_h2d_bytes = 0;
  // The doorbells for which the server read one wanted id, not the window.
  int64_t total_hinted_doorbells = 0;
  // Whether every source of the session read with direct I/O.
  bool direct_io = false;
  // The largest of the windowed groups; `groups` has each one.
  uint32_t record_stride = 0;
  uint32_t active_payload_bytes = 0;
  // The debug switches (moe_stream_instrumentation.h) as they were in effect.
  bool nvtx = false;
  bool trace_path = false;
  bool freeze_window = false;
  bool h2d_payload_only = false;
  bool fast_h2d_poll = false;
  bool vram_ready_table = false;
  bool use_io_uring = false;
  bool skip_scale_check = false;
  // The server spin in effect, microseconds (MoeStreamDebugOptions).
  int32_t server_spin_us = 0;
  // Configured victim cache slot counts (0 = victim caches off).
  int32_t host_victim_slots = 0;
  int32_t device_victim_slots = 0;
  std::vector<MoeStreamTraceGroupSummary> groups;
};

// Collects the events of one session and writes them out.
//
// Record() is made for the threads that serve the session: it takes one lock,
// which nothing else is called under, copies the event into memory that was
// allocated when the recorder was made, and returns. It does not allocate and
// does no I/O. Events beyond the capacity are counted, not kept.
//
// Thread-safe.
class MoeStreamTraceRecorder {
 public:
  static constexpr size_t kDefaultMaxEvents = size_t{1} << 20;

  // Starts the clock of the trace: the times of the events are written
  // relative to now. Keeps at most `max_events` events.
  explicit MoeStreamTraceRecorder(size_t max_events = kDefaultMaxEvents);

  MoeStreamTraceRecorder(const MoeStreamTraceRecorder&) = delete;
  MoeStreamTraceRecorder& operator=(const MoeStreamTraceRecorder&) = delete;

  // Keeps `event`, with the calling thread as its thread. Once the trace was
  // written (ToJson(), WriteJson()) or is full, the event is only counted as
  // dropped.
  void Record(const MoeStreamTraceEvent& event) noexcept;

  // The trace as JSON, its events in the order of their times. Closes the
  // recorder to further events.
  std::string ToJson(const MoeStreamTraceSummary& summary);

  // Writes ToJson() to the file at `path`, replacing it. False if the file
  // cannot be written.
  bool WriteJson(const std::string& path, const MoeStreamTraceSummary& summary);

  // When the recorder was made: MoeStreamMonotonicRawNs().
  uint64_t start_ns() const { return start_raw_ns_; }

  size_t num_events() const;
  uint64_t dropped_events() const;

 private:
  const size_t max_events_;
  // The same instant on three clocks, read one after the other.
  const uint64_t start_raw_ns_;
  const uint64_t start_mono_ns_;
  const uint64_t start_realtime_ns_;

  mutable std::mutex mutex_;
  std::vector<MoeStreamTraceEvent> events_;  // Guarded by mutex_.
  uint64_t dropped_ = 0;                     // Guarded by mutex_.
  bool closed_ = false;                      // Guarded by mutex_.
};

// The file that the next traced session of this process writes when it is
// asked for a trace at `path`: `path` for the first one, `path`.<n> for the
// n-th one after it, so that the sessions of one process (the models of a
// pipeline, the engines of a benchmark) do not write over each other.
std::string MoeStreamNextTraceOutputPath(const std::string& path);

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_TRACE_H_
