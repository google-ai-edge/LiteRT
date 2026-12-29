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

#include "litert/vendors/nvidia/dispatch/moe_stream_trace.h"

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif  // defined(__linux__)
#endif  // defined(_WIN32)

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>  // NOLINT(build/c++11)
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"

namespace litert::nvidia {
namespace {

// The thread as the operating system numbers it, so that the events of a
// trace line up with the threads of a profiler. Asked once per thread.
uint64_t CurrentThreadId() {
#if defined(__linux__)
  static thread_local const uint64_t tid =
      static_cast<uint64_t>(syscall(SYS_gettid));
#else
  static thread_local const uint64_t tid =
      static_cast<uint64_t>(
          std::hash<std::thread::id>()(std::this_thread::get_id())) &
      0x7FFFFFFFu;
#endif
  return tid;
}

uint64_t CurrentProcessId() {
#if defined(_WIN32)
  return static_cast<uint64_t>(_getpid());
#else
  return static_cast<uint64_t>(getpid());
#endif
}

// The writers below produce every character of the file themselves, from
// integers: nothing depends on the locale, and nothing needs escaping (no
// text from outside is written).

void AppendUnsigned(std::string* out, uint64_t value) {
  char digits[20];
  int count = 0;
  do {
    digits[count++] = static_cast<char>('0' + value % 10);
    value /= 10;
  } while (value != 0);
  while (count > 0) {
    out->push_back(digits[--count]);
  }
}

void AppendSigned(std::string* out, int64_t value) {
  if (value < 0) {
    out->push_back('-');
    // The magnitude, also of the most negative value.
    AppendUnsigned(out, ~static_cast<uint64_t>(value) + 1);
  } else {
    AppendUnsigned(out, static_cast<uint64_t>(value));
  }
}

// `ns` nanoseconds as microseconds with the nanoseconds as three decimals.
void AppendMicroseconds(std::string* out, uint64_t ns) {
  AppendUnsigned(out, ns / 1000);
  const uint64_t fraction = ns % 1000;
  out->push_back('.');
  out->push_back(static_cast<char>('0' + fraction / 100));
  out->push_back(static_cast<char>('0' + fraction / 10 % 10));
  out->push_back(static_cast<char>('0' + fraction % 10));
}

// `"key": `, after a comma unless it is the first key of its object.
void AppendKey(std::string* out, const char* key, bool first = false) {
  if (!first) {
    out->append(", ");
  }
  out->push_back('"');
  out->append(key);
  out->append("\": ");
}

void AppendUnsignedField(std::string* out, const char* key, uint64_t value,
                         bool first = false) {
  AppendKey(out, key, first);
  AppendUnsigned(out, value);
}

void AppendSignedField(std::string* out, const char* key, int64_t value,
                       bool first = false) {
  AppendKey(out, key, first);
  AppendSigned(out, value);
}

void AppendMicrosecondsField(std::string* out, const char* key, uint64_t ns) {
  AppendKey(out, key);
  AppendMicroseconds(out, ns);
}

void AppendFlagField(std::string* out, const char* key, bool value,
                     bool first = false) {
  AppendUnsignedField(out, key, value ? 1 : 0, first);
}

struct EventKind {
  const char* name;
  bool span;
};

EventKind KindOf(MoeStreamTraceEventType type) {
  switch (type) {
    case MoeStreamTraceEventType::kDoorbellSeen:
      return {"doorbell_seen", false};
    case MoeStreamTraceEventType::kIoRead:
      return {"io_read", true};
    case MoeStreamTraceEventType::kHostPublish:
      return {"host_publish", false};
    case MoeStreamTraceEventType::kH2dQueueWait:
      return {"h2d_queue_wait", true};
    case MoeStreamTraceEventType::kH2dTransfer:
      return {"h2d_transfer", true};
    case MoeStreamTraceEventType::kDevicePublish:
      return {"device_publish", false};
    case MoeStreamTraceEventType::kRouterEnqueue:
      return {"router_enqueue", true};
    case MoeStreamTraceEventType::kMoeEnqueue:
      return {"moe_enqueue", true};
  }
  return {"unknown", false};
}

void AppendSlotFields(std::string* out, const MoeStreamTraceEvent& event) {
  AppendSignedField(out, "slot", event.slot);
  AppendSignedField(out, "expert", event.expert);
}

// One entry of "traceEvents". `start_ns` is the origin of the trace's times.
void AppendEvent(std::string* out, const MoeStreamTraceEvent& event,
                 uint64_t start_ns, uint64_t pid) {
  const EventKind kind = KindOf(event.type);
  out->append("{\"name\": \"");
  out->append(kind.name);
  out->append("\", \"cat\": \"moe_stream\", \"ph\": \"");
  out->append(kind.span ? "X" : "i");
  out->push_back('"');
  // An event that was timed before the trace began is drawn at its start.
  AppendMicrosecondsField(out, "ts",
                          event.ts_ns > start_ns ? event.ts_ns - start_ns : 0);
  if (kind.span) {
    AppendMicrosecondsField(out, "dur", event.dur_ns);
  } else {
    out->append(", \"s\": \"t\"");
  }
  AppendUnsignedField(out, "pid", pid);
  AppendUnsignedField(out, "tid", event.tid);
  out->append(", \"args\": {");
  AppendUnsignedField(out, "ts_ns", event.ts_ns, /*first=*/true);
  AppendUnsignedField(out, "group", event.group);
  switch (event.type) {
    case MoeStreamTraceEventType::kDoorbellSeen:
      AppendUnsignedField(out, "seq", event.seq);
      AppendUnsignedField(out, "step", event.step);
      AppendUnsignedField(out, "num_actions", event.num_actions);
      break;
    case MoeStreamTraceEventType::kIoRead:
      AppendSlotFields(out, event);
      AppendUnsignedField(out, "bytes", event.bytes);
      AppendUnsignedField(out, "syscalls", event.syscalls);
      AppendUnsignedField(out, "short_reads", event.short_reads);
      AppendFlagField(out, "direct_io", event.direct_io != 0);
      AppendMicrosecondsField(out, "pread_us", event.pread_ns);
      AppendMicrosecondsField(out, "validate_scales_us",
                              event.validate_scales_ns);
      AppendUnsignedField(out, "record_stride", event.record_stride);
      AppendSignedField(out, "status", event.status);
      break;
    case MoeStreamTraceEventType::kHostPublish:
    case MoeStreamTraceEventType::kDevicePublish:
      AppendSlotFields(out, event);
      break;
    case MoeStreamTraceEventType::kH2dQueueWait:
      AppendSlotFields(out, event);
      AppendUnsignedField(out, "bytes", event.bytes);
      break;
    case MoeStreamTraceEventType::kH2dTransfer:
      AppendSlotFields(out, event);
      AppendUnsignedField(out, "bytes", event.bytes);
      AppendUnsignedField(out, "payload_bytes", event.payload_bytes);
      AppendUnsignedField(out, "record_stride", event.record_stride);
      AppendSignedField(out, "status", event.status);
      break;
    case MoeStreamTraceEventType::kRouterEnqueue:
    case MoeStreamTraceEventType::kMoeEnqueue:
      break;
  }
  out->append("}}");
}

void AppendGroup(std::string* out, const MoeStreamTraceGroupSummary& group) {
  out->push_back('{');
  AppendUnsignedField(out, "group", group.group, /*first=*/true);
  AppendSignedField(out, "window", group.window);
  AppendUnsignedField(out, "num_experts", group.num_experts);
  AppendUnsignedField(out, "record_stride", group.record_stride);
  AppendUnsignedField(out, "active_payload_bytes", group.active_payload_bytes);
  AppendUnsignedField(out, "h2d_bytes_per_copy", group.h2d_bytes_per_copy);
  AppendUnsignedField(out, "read_bytes_per_record",
                      group.read_bytes_per_record);
  AppendFlagField(out, "direct_io", group.direct_io);
  AppendFlagField(out, "device_ring", group.device_ring);
  AppendFlagField(out, "device_ready_table", group.device_ready_table);
  out->push_back('}');
}

}  // namespace

MoeStreamTraceRecorder::MoeStreamTraceRecorder(size_t max_events)
    : max_events_(max_events),
      start_raw_ns_(MoeStreamMonotonicRawNs()),
      start_mono_ns_(MoeStreamMonotonicNs()),
      start_realtime_ns_(MoeStreamRealtimeNs()) {
  // All of the memory that Record() will ever write to. It is only reserved:
  // the operating system backs the pages that events reach.
  events_.reserve(max_events_);
}

void MoeStreamTraceRecorder::Record(const MoeStreamTraceEvent& event) noexcept {
  const uint64_t tid = CurrentThreadId();
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_ || events_.size() >= max_events_) {
    ++dropped_;
    return;
  }
  events_.push_back(event);  // Within the reserved capacity: no allocation.
  events_.back().tid = tid;
}

size_t MoeStreamTraceRecorder::num_events() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return events_.size();
}

uint64_t MoeStreamTraceRecorder::dropped_events() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dropped_;
}

std::string MoeStreamTraceRecorder::ToJson(
    const MoeStreamTraceSummary& summary) {
  std::lock_guard<std::mutex> lock(mutex_);
  closed_ = true;
  // Threads record when their spans end: put the events in the order of
  // their times, those of one time in the order they were recorded.
  std::stable_sort(
      events_.begin(), events_.end(),
      [](const MoeStreamTraceEvent& a, const MoeStreamTraceEvent& b) {
        return a.ts_ns < b.ts_ns;
      });

  std::string out;
  out.reserve(512 + 256 * summary.groups.size() + 320 * events_.size());
  out.append("{\n\"displayTimeUnit\": \"ns\",\n\"clock_sync\": {\"clock\": \"");
  out.append(MoeStreamMonotonicRawClockName());
  out.push_back('"');
  AppendUnsignedField(&out, "mono_raw_ns", start_raw_ns_);
  AppendUnsignedField(&out, "mono_ns", start_mono_ns_);
  AppendUnsignedField(&out, "realtime_ns", start_realtime_ns_);
  out.append("},\n\"summary\": {");
  AppendSignedField(&out, "total_reads", summary.total_reads, /*first=*/true);
  AppendSignedField(&out, "total_os_read_syscalls",
                    summary.total_os_read_syscalls);
  AppendSignedField(&out, "total_short_reads", summary.total_short_reads);
  AppendSignedField(&out, "total_bytes_read", summary.total_bytes_read);
  AppendSignedField(&out, "total_h2d_copies", summary.total_h2d_copies);
  AppendSignedField(&out, "total_h2d_bytes", summary.total_h2d_bytes);
  AppendSignedField(&out, "total_hinted_doorbells",
                    summary.total_hinted_doorbells);
  AppendSignedField(&out, "server_spin_us", summary.server_spin_us);
  AppendSignedField(&out, "host_victim_slots", summary.host_victim_slots);
  AppendSignedField(&out, "device_victim_slots", summary.device_victim_slots);
  AppendFlagField(&out, "direct_io", summary.direct_io);
  AppendUnsignedField(&out, "record_stride", summary.record_stride);
  AppendUnsignedField(&out, "active_payload_bytes",
                      summary.active_payload_bytes);
  out.append(",\n\"env_flags\": {");
  AppendFlagField(&out, kMoeStreamEnvNvtx, summary.nvtx, /*first=*/true);
  AppendFlagField(&out, kMoeStreamEnvTracePath, summary.trace_path);
  AppendFlagField(&out, kMoeStreamEnvFreezeWindow, summary.freeze_window);
  AppendFlagField(&out, kMoeStreamEnvH2dPayloadOnly, summary.h2d_payload_only);
  AppendFlagField(&out, kMoeStreamEnvFastH2dPoll, summary.fast_h2d_poll);
  AppendFlagField(&out, kMoeStreamEnvVramReadyTable,
                  summary.vram_ready_table);
  AppendFlagField(&out, kMoeStreamEnvUseIoUring, summary.use_io_uring);
  AppendFlagField(&out, kMoeStreamEnvSkipScaleCheck, summary.skip_scale_check);
  out.append("},\n");
  AppendUnsignedField(&out, "num_events", events_.size(), /*first=*/true);
  AppendUnsignedField(&out, "dropped_events", dropped_);
  out.append(",\n\"groups\": [");
  for (size_t i = 0; i < summary.groups.size(); ++i) {
    out.append(i == 0 ? "\n" : ",\n");
    AppendGroup(&out, summary.groups[i]);
  }
  out.append("]},\n\"traceEvents\": [");
  const uint64_t pid = CurrentProcessId();
  for (size_t i = 0; i < events_.size(); ++i) {
    out.append(i == 0 ? "\n" : ",\n");
    AppendEvent(&out, events_[i], start_raw_ns_, pid);
  }
  out.append("]\n}\n");
  return out;
}

bool MoeStreamTraceRecorder::WriteJson(const std::string& path,
                                       const MoeStreamTraceSummary& summary) {
  const std::string json = ToJson(summary);
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return false;
  }
  const bool written =
      std::fwrite(json.data(), 1, json.size(), file) == json.size();
  return std::fclose(file) == 0 && written;
}

std::string MoeStreamNextTraceOutputPath(const std::string& path) {
  // Counts the traced sessions of the process: the one piece of state that
  // outlives a session, and only to name files.
  static std::atomic<uint32_t> traced_sessions{0};
  const uint32_t n = traced_sessions.fetch_add(1, std::memory_order_relaxed);
  return n == 0 ? path : path + "." + std::to_string(n);
}

}  // namespace litert::nvidia
