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

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <set>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "nlohmann/json.hpp"  // from @com_github_nlohmann_json
#include "litert/vendors/nvidia/trtllm/moe_stream_instrumentation.h"

namespace litert::nvidia {
namespace {

using Json = nlohmann::json;

#if defined(_WIN32)
int setenv(const char* name, const char* value, int) {
  return _putenv_s(name, value);
}
int unsetenv(const char* name) { return _putenv_s(name, ""); }
#endif  // defined(_WIN32)

// Sets an environment variable, or removes it, until the end of the scope.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* previous = std::getenv(name)) {
      previous_ = previous;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  const std::string name_;
  std::optional<std::string> previous_;
};

// Parses `text` without exceptions; a discarded value if it is not JSON.
Json Parse(const std::string& text) {
  return Json::parse(text, /*cb=*/nullptr, /*allow_exceptions=*/false);
}

std::string ReadFile(const std::string& path) {
  std::string text;
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    ADD_FAILURE() << "cannot open " << path;
    return text;
  }
  char chunk[4096];
  size_t read = 0;
  while ((read = std::fread(chunk, 1, sizeof(chunk), file)) > 0) {
    text.append(chunk, read);
  }
  std::fclose(file);
  return text;
}

// An event of `type` at `offset_ns` after the start of `recorder`.
MoeStreamTraceEvent EventAt(const MoeStreamTraceRecorder& recorder,
                            MoeStreamTraceEventType type, uint64_t offset_ns) {
  MoeStreamTraceEvent event;
  event.type = type;
  event.ts_ns = recorder.start_ns() + offset_ns;
  return event;
}

// The summary of a session with one group, every total different.
MoeStreamTraceSummary SampleSummary() {
  MoeStreamTraceSummary summary;
  summary.total_reads = 5;
  summary.total_os_read_syscalls = 6;
  summary.total_short_reads = 1;
  summary.total_bytes_read = 20480;
  summary.total_h2d_copies = 4;
  summary.total_h2d_bytes = 16384;
  summary.total_hinted_doorbells = 3;
  summary.server_spin_us = 10000;
  summary.host_victim_slots = 4;
  summary.device_victim_slots = 2;
  summary.direct_io = true;
  summary.record_stride = 4096;
  summary.active_payload_bytes = 1024;
  summary.trace_path = true;
  summary.h2d_payload_only = true;
  summary.vram_ready_table = true;
  summary.use_io_uring = true;
  MoeStreamTraceGroupSummary group;
  group.group = 7;
  group.window = 4;
  group.num_experts = 16;
  group.record_stride = 4096;
  group.active_payload_bytes = 1024;
  group.h2d_bytes_per_copy = 1024;
  group.read_bytes_per_record = 2048;
  group.direct_io = true;
  group.device_ring = true;
  group.device_ready_table = true;
  summary.groups.push_back(group);
  return summary;
}

// What every entry of "traceEvents" has, whatever its kind.
void ExpectCommonEventFields(const Json& event) {
  ASSERT_TRUE(event.is_object());
  ASSERT_TRUE(event.contains("name"));
  EXPECT_TRUE(event["name"].is_string());
  ASSERT_TRUE(event.contains("cat"));
  EXPECT_EQ(event["cat"], "moe_stream");
  ASSERT_TRUE(event.contains("ph"));
  const std::string phase = event["ph"].get<std::string>();
  ASSERT_TRUE(event.contains("ts"));
  ASSERT_TRUE(event["ts"].is_number());
  EXPECT_GE(event["ts"].get<double>(), 0.0);
  ASSERT_TRUE(event.contains("pid"));
  EXPECT_TRUE(event["pid"].is_number_unsigned());
  ASSERT_TRUE(event.contains("tid"));
  EXPECT_TRUE(event["tid"].is_number_unsigned());
  ASSERT_TRUE(event.contains("args"));
  ASSERT_TRUE(event["args"].contains("ts_ns"));
  EXPECT_TRUE(event["args"]["ts_ns"].is_number_unsigned());
  ASSERT_TRUE(event["args"].contains("group"));
  // Complete events and instants only: nothing has to pair up.
  if (phase == "X") {
    ASSERT_TRUE(event.contains("dur"));
    EXPECT_GE(event["dur"].get<double>(), 0.0);
    EXPECT_FALSE(event.contains("s"));
  } else {
    EXPECT_EQ(phase, "i");
    EXPECT_FALSE(event.contains("dur"));
    ASSERT_TRUE(event.contains("s"));
    EXPECT_EQ(event["s"], "t");
  }
}

// The names of the keys of a JSON object.
std::vector<std::string> KeysOf(const Json& object) {
  std::vector<std::string> keys;
  for (const auto& item : object.items()) {
    keys.push_back(item.key());
  }
  return keys;
}

TEST(MoeStreamTraceTest, WritesValidChromeTraceJson) {
  MoeStreamTraceRecorder recorder;
  // One event of every kind, not recorded in the order of their times.
  MoeStreamTraceEvent transfer =
      EventAt(recorder, MoeStreamTraceEventType::kH2dTransfer, 400000);
  transfer.dur_ns = 250001;
  transfer.group = 7;
  transfer.slot = 2;
  transfer.expert = 11;
  transfer.bytes = 1024;
  transfer.payload_bytes = 1000;
  transfer.record_stride = 4096;
  transfer.status = 0;
  recorder.Record(transfer);

  MoeStreamTraceEvent doorbell =
      EventAt(recorder, MoeStreamTraceEventType::kDoorbellSeen, 1500);
  doorbell.group = 7;
  doorbell.seq = 3;
  doorbell.step = 9;
  doorbell.num_actions = 2;
  recorder.Record(doorbell);

  MoeStreamTraceEvent read =
      EventAt(recorder, MoeStreamTraceEventType::kIoRead, 152317);
  read.dur_ns = 48102;
  read.group = 7;
  read.slot = 2;
  read.expert = 11;
  read.bytes = 4096;
  read.syscalls = 2;
  read.short_reads = 1;
  read.direct_io = 1;
  read.pread_ns = 41250;
  read.validate_scales_ns = 412;
  read.record_stride = 4096;
  read.status = -7;
  recorder.Record(read);

  MoeStreamTraceEvent host_publish =
      EventAt(recorder, MoeStreamTraceEventType::kHostPublish, 201000);
  host_publish.group = 7;
  host_publish.slot = 2;
  host_publish.expert = 11;
  recorder.Record(host_publish);

  MoeStreamTraceEvent queue_wait =
      EventAt(recorder, MoeStreamTraceEventType::kH2dQueueWait, 202000);
  queue_wait.dur_ns = 198000;
  queue_wait.group = 7;
  queue_wait.slot = 2;
  queue_wait.expert = 11;
  queue_wait.bytes = 1024;
  recorder.Record(queue_wait);

  MoeStreamTraceEvent device_publish =
      EventAt(recorder, MoeStreamTraceEventType::kDevicePublish, 700000);
  device_publish.group = 7;
  device_publish.slot = 2;
  device_publish.expert = 11;
  recorder.Record(device_publish);

  MoeStreamTraceEvent router =
      EventAt(recorder, MoeStreamTraceEventType::kRouterEnqueue, 800007);
  router.dur_ns = 5;
  router.group = 7;
  recorder.Record(router);

  MoeStreamTraceEvent moe =
      EventAt(recorder, MoeStreamTraceEventType::kMoeEnqueue, 900000);
  moe.dur_ns = 1234567;
  moe.group = 7;
  recorder.Record(moe);

  EXPECT_EQ(recorder.num_events(), 8);
  EXPECT_EQ(recorder.dropped_events(), 0);

  const std::string text = recorder.ToJson(SampleSummary());
  const Json trace = Parse(text);
  ASSERT_FALSE(trace.is_discarded()) << text;
  ASSERT_TRUE(trace.is_object());
  EXPECT_THAT(KeysOf(trace),
              testing::UnorderedElementsAre("displayTimeUnit", "clock_sync",
                                            "summary", "traceEvents"));
  EXPECT_EQ(trace["displayTimeUnit"], "ns");

  // The start of the trace on the clock of its events and on two others.
  const Json& clock_sync = trace["clock_sync"];
  EXPECT_THAT(KeysOf(clock_sync),
              testing::UnorderedElementsAre("clock", "mono_raw_ns", "mono_ns",
                                            "realtime_ns"));
  EXPECT_EQ(clock_sync["clock"], MoeStreamMonotonicRawClockName());
  EXPECT_EQ(clock_sync["mono_raw_ns"].get<uint64_t>(), recorder.start_ns());
  EXPECT_GT(clock_sync["mono_ns"].get<uint64_t>(), 0);
  // After the year 2020.
  EXPECT_GT(clock_sync["realtime_ns"].get<uint64_t>(),
            uint64_t{1577836800} * 1000000000u);

  const Json& summary = trace["summary"];
  EXPECT_THAT(KeysOf(summary),
              testing::UnorderedElementsAre(
                  "total_reads", "total_os_read_syscalls", "total_short_reads",
                  "total_bytes_read", "total_h2d_copies", "total_h2d_bytes",
                  "total_hinted_doorbells", "server_spin_us",
                  "host_victim_slots", "device_victim_slots", "direct_io",
                  "record_stride", "active_payload_bytes", "env_flags",
                  "num_events", "dropped_events", "groups"));
  EXPECT_EQ(summary["total_reads"], 5);
  EXPECT_EQ(summary["total_os_read_syscalls"], 6);
  EXPECT_EQ(summary["total_short_reads"], 1);
  EXPECT_EQ(summary["total_bytes_read"], 20480);
  EXPECT_EQ(summary["total_h2d_copies"], 4);
  EXPECT_EQ(summary["total_h2d_bytes"], 16384);
  EXPECT_EQ(summary["total_hinted_doorbells"], 3);
  EXPECT_EQ(summary["server_spin_us"], 10000);
  EXPECT_EQ(summary["host_victim_slots"], 4);
  EXPECT_EQ(summary["device_victim_slots"], 2);
  EXPECT_EQ(summary["direct_io"], 1);
  EXPECT_EQ(summary["record_stride"], 4096);
  EXPECT_EQ(summary["active_payload_bytes"], 1024);
  EXPECT_EQ(summary["num_events"], 8);
  EXPECT_EQ(summary["dropped_events"], 0);
  // Every switch by the name of its environment variable, 0 or 1.
  const Json& flags = summary["env_flags"];
  EXPECT_THAT(KeysOf(flags), testing::UnorderedElementsAre(
                                 "LITERT_NVIDIA_MOE_STREAM_NVTX",
                                 "LITERT_NVIDIA_MOE_STREAM_TRACE_PATH",
                                 "LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW",
                                 "LITERT_NVIDIA_MOE_STREAM_H2D_PAYLOAD_ONLY",
                                 "LITERT_NVIDIA_MOE_STREAM_FAST_H2D_POLL",
                                 "LITERT_NVIDIA_MOE_STREAM_VRAM_READY_TABLE",
                                 "LITERT_NVIDIA_MOE_STREAM_USE_IO_URING",
                                 "LITERT_NVIDIA_MOE_STREAM_SKIP_SCALE_CHECK"));
  EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_NVTX"], 0);
  EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_TRACE_PATH"], 1);
  EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW"], 0);
  EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_H2D_PAYLOAD_ONLY"], 1);
  EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_FAST_H2D_POLL"], 0);
  EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_VRAM_READY_TABLE"], 1);
  EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_USE_IO_URING"], 1);
  EXPECT_EQ(flags["LITERT_NVIDIA_MOE_STREAM_SKIP_SCALE_CHECK"], 0);
  ASSERT_EQ(summary["groups"].size(), 1);
  const Json& group = summary["groups"][0];
  EXPECT_THAT(KeysOf(group),
              testing::UnorderedElementsAre(
                  "group", "window", "num_experts", "record_stride",
                  "active_payload_bytes", "h2d_bytes_per_copy",
                  "read_bytes_per_record", "direct_io", "device_ring",
                  "device_ready_table"));
  EXPECT_EQ(group["group"], 7);
  EXPECT_EQ(group["window"], 4);
  EXPECT_EQ(group["num_experts"], 16);
  EXPECT_EQ(group["record_stride"], 4096);
  EXPECT_EQ(group["active_payload_bytes"], 1024);
  EXPECT_EQ(group["h2d_bytes_per_copy"], 1024);
  EXPECT_EQ(group["read_bytes_per_record"], 2048);
  EXPECT_EQ(group["direct_io"], 1);
  EXPECT_EQ(group["device_ring"], 1);
  EXPECT_EQ(group["device_ready_table"], 1);

  // The events, in the order of their times.
  const Json& events = trace["traceEvents"];
  ASSERT_TRUE(events.is_array());
  ASSERT_EQ(events.size(), 8);
  std::vector<std::string> names;
  uint64_t previous_ts_ns = 0;
  for (const Json& event : events) {
    ASSERT_NO_FATAL_FAILURE(ExpectCommonEventFields(event));
    names.push_back(event["name"].get<std::string>());
    const uint64_t ts_ns = event["args"]["ts_ns"].get<uint64_t>();
    EXPECT_GE(ts_ns, previous_ts_ns);
    previous_ts_ns = ts_ns;
    EXPECT_EQ(event["args"]["group"], 7);
    // Recorded by this thread, in this process.
    EXPECT_EQ(event["tid"], events[0]["tid"]);
    EXPECT_EQ(event["pid"], events[0]["pid"]);
  }
  EXPECT_THAT(names, testing::ElementsAre("doorbell_seen", "io_read",
                                          "host_publish", "h2d_queue_wait",
                                          "h2d_transfer", "device_publish",
                                          "router_enqueue", "moe_enqueue"));

  // What each kind says of itself, and nothing else.
  EXPECT_EQ(events[0]["ph"], "i");
  EXPECT_THAT(KeysOf(events[0]["args"]),
              testing::UnorderedElementsAre("ts_ns", "group", "seq", "step",
                                            "num_actions"));
  EXPECT_EQ(events[0]["args"]["ts_ns"].get<uint64_t>(),
            recorder.start_ns() + 1500);
  EXPECT_EQ(events[0]["args"]["seq"], 3);
  EXPECT_EQ(events[0]["args"]["step"], 9);
  EXPECT_EQ(events[0]["args"]["num_actions"], 2);

  EXPECT_EQ(events[1]["ph"], "X");
  EXPECT_THAT(KeysOf(events[1]["args"]),
              testing::UnorderedElementsAre(
                  "ts_ns", "group", "slot", "expert", "bytes", "syscalls",
                  "short_reads", "direct_io", "pread_us", "validate_scales_us",
                  "record_stride", "status"));
  EXPECT_EQ(events[1]["args"]["slot"], 2);
  EXPECT_EQ(events[1]["args"]["expert"], 11);
  EXPECT_EQ(events[1]["args"]["bytes"], 4096);
  EXPECT_EQ(events[1]["args"]["syscalls"], 2);
  EXPECT_EQ(events[1]["args"]["short_reads"], 1);
  EXPECT_EQ(events[1]["args"]["direct_io"], 1);
  EXPECT_DOUBLE_EQ(events[1]["args"]["pread_us"].get<double>(), 41.25);
  EXPECT_DOUBLE_EQ(events[1]["args"]["validate_scales_us"].get<double>(),
                   0.412);
  EXPECT_EQ(events[1]["args"]["record_stride"], 4096);
  EXPECT_EQ(events[1]["args"]["status"], -7);
  EXPECT_DOUBLE_EQ(events[1]["ts"].get<double>(), 152.317);
  EXPECT_DOUBLE_EQ(events[1]["dur"].get<double>(), 48.102);

  EXPECT_EQ(events[2]["ph"], "i");
  EXPECT_THAT(
      KeysOf(events[2]["args"]),
      testing::UnorderedElementsAre("ts_ns", "group", "slot", "expert"));
  EXPECT_EQ(events[2]["args"]["slot"], 2);
  EXPECT_EQ(events[2]["args"]["expert"], 11);

  EXPECT_EQ(events[3]["ph"], "X");
  EXPECT_THAT(KeysOf(events[3]["args"]),
              testing::UnorderedElementsAre("ts_ns", "group", "slot", "expert",
                                            "bytes"));
  EXPECT_EQ(events[3]["args"]["bytes"], 1024);

  EXPECT_EQ(events[4]["ph"], "X");
  EXPECT_THAT(KeysOf(events[4]["args"]),
              testing::UnorderedElementsAre("ts_ns", "group", "slot", "expert",
                                            "bytes", "payload_bytes",
                                            "record_stride", "status"));
  EXPECT_EQ(events[4]["args"]["bytes"], 1024);
  EXPECT_EQ(events[4]["args"]["payload_bytes"], 1000);
  EXPECT_EQ(events[4]["args"]["record_stride"], 4096);
  EXPECT_EQ(events[4]["args"]["status"], 0);

  EXPECT_EQ(events[5]["ph"], "i");
  EXPECT_THAT(
      KeysOf(events[5]["args"]),
      testing::UnorderedElementsAre("ts_ns", "group", "slot", "expert"));

  for (const int enqueue : {6, 7}) {
    EXPECT_EQ(events[enqueue]["ph"], "X");
    EXPECT_THAT(KeysOf(events[enqueue]["args"]),
                testing::UnorderedElementsAre("ts_ns", "group"));
  }

  // Times are microseconds since the start of the trace with the nanoseconds
  // as three decimals, written from integers: also when they are zeros, or
  // more than a second.
  EXPECT_THAT(text, testing::HasSubstr("\"ts\": 1.500,"));
  EXPECT_THAT(text, testing::HasSubstr("\"ts\": 152.317, \"dur\": 48.102,"));
  EXPECT_THAT(text, testing::HasSubstr("\"ts\": 201.000,"));
  EXPECT_THAT(text, testing::HasSubstr("\"ts\": 400.000, \"dur\": 250.001,"));
  EXPECT_THAT(text, testing::HasSubstr("\"ts\": 800.007, \"dur\": 0.005,"));
  EXPECT_THAT(text, testing::HasSubstr("\"ts\": 900.000, \"dur\": 1234.567,"));
  EXPECT_THAT(text, testing::HasSubstr("\"pread_us\": 41.250,"));
  EXPECT_THAT(text, testing::HasSubstr("\"validate_scales_us\": 0.412,"));

  // The file holds the same.
  const std::string path = testing::TempDir() + "/moe_stream_trace_test.json";
  ASSERT_TRUE(recorder.WriteJson(path, SampleSummary()));
  EXPECT_EQ(ReadFile(path), text);
  // A file that cannot be written is reported, and nothing else happens.
  EXPECT_FALSE(recorder.WriteJson(
      testing::TempDir() + "/no_such_directory/trace.json", SampleSummary()));
}

TEST(MoeStreamTraceTest, AnEmptyTraceIsValid) {
  MoeStreamTraceRecorder recorder(16);
  const Json trace = Parse(recorder.ToJson(MoeStreamTraceSummary()));
  ASSERT_FALSE(trace.is_discarded());
  EXPECT_TRUE(trace["traceEvents"].is_array());
  EXPECT_EQ(trace["traceEvents"].size(), 0);
  EXPECT_TRUE(trace["summary"]["groups"].is_array());
  EXPECT_EQ(trace["summary"]["groups"].size(), 0);
  EXPECT_EQ(trace["summary"]["num_events"], 0);
  EXPECT_EQ(trace["summary"]["total_reads"], 0);
  EXPECT_EQ(trace["summary"]["direct_io"], 0);
  for (const auto& flag : trace["summary"]["env_flags"].items()) {
    EXPECT_EQ(flag.value(), 0) << flag.key();
  }
}

TEST(MoeStreamTraceTest, EventsBeforeTheStartAndExtremeValuesAreValid) {
  MoeStreamTraceRecorder recorder(16);
  // An event that was timed before the recorder was made is drawn at its
  // start; its own time stays in the arguments.
  MoeStreamTraceEvent early;
  early.type = MoeStreamTraceEventType::kHostPublish;
  early.ts_ns = recorder.start_ns() - 1;
  recorder.Record(early);
  MoeStreamTraceEvent extreme =
      EventAt(recorder, MoeStreamTraceEventType::kIoRead, 5);
  extreme.dur_ns = ~uint64_t{0};
  extreme.status = INT32_MIN;
  extreme.slot = INT32_MIN;
  extreme.expert = INT32_MAX;
  extreme.bytes = ~uint64_t{0};
  extreme.group = ~uint32_t{0};
  recorder.Record(extreme);
  MoeStreamTraceSummary summary;
  summary.total_reads = INT64_MIN;
  summary.total_bytes_read = INT64_MAX;
  const Json trace = Parse(recorder.ToJson(summary));
  ASSERT_FALSE(trace.is_discarded());
  const Json& events = trace["traceEvents"];
  ASSERT_EQ(events.size(), 2);
  EXPECT_EQ(events[0]["name"], "host_publish");
  EXPECT_DOUBLE_EQ(events[0]["ts"].get<double>(), 0.0);
  EXPECT_EQ(events[0]["args"]["ts_ns"].get<uint64_t>(),
            recorder.start_ns() - 1);
  EXPECT_EQ(events[0]["args"]["slot"], -1);
  EXPECT_EQ(events[1]["args"]["status"].get<int64_t>(), INT32_MIN);
  EXPECT_EQ(events[1]["args"]["slot"].get<int64_t>(), INT32_MIN);
  EXPECT_EQ(events[1]["args"]["expert"].get<int64_t>(), INT32_MAX);
  EXPECT_EQ(events[1]["args"]["bytes"].get<uint64_t>(), ~uint64_t{0});
  EXPECT_EQ(events[1]["args"]["group"].get<uint64_t>(), ~uint32_t{0});
  EXPECT_EQ(trace["summary"]["total_reads"].get<int64_t>(), INT64_MIN);
  EXPECT_EQ(trace["summary"]["total_bytes_read"].get<int64_t>(), INT64_MAX);
}

TEST(MoeStreamTraceTest, DropsEventsBeyondCapacity) {
  MoeStreamTraceRecorder recorder(3);
  for (uint32_t i = 0; i < 5; ++i) {
    MoeStreamTraceEvent event =
        EventAt(recorder, MoeStreamTraceEventType::kHostPublish, 100 * i);
    event.slot = static_cast<int32_t>(i);
    recorder.Record(event);
  }
  // The first three are kept; the others are only counted.
  EXPECT_EQ(recorder.num_events(), 3);
  EXPECT_EQ(recorder.dropped_events(), 2);
  const Json trace = Parse(recorder.ToJson(MoeStreamTraceSummary()));
  ASSERT_FALSE(trace.is_discarded());
  EXPECT_EQ(trace["summary"]["num_events"], 3);
  EXPECT_EQ(trace["summary"]["dropped_events"], 2);
  ASSERT_EQ(trace["traceEvents"].size(), 3);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(trace["traceEvents"][i]["args"]["slot"], i);
  }

  // Once the trace was written, an event is dropped even where there is room.
  MoeStreamTraceRecorder closed(8);
  closed.Record(EventAt(closed, MoeStreamTraceEventType::kHostPublish, 1));
  ASSERT_FALSE(Parse(closed.ToJson(MoeStreamTraceSummary())).is_discarded());
  closed.Record(EventAt(closed, MoeStreamTraceEventType::kHostPublish, 2));
  EXPECT_EQ(closed.num_events(), 1);
  EXPECT_EQ(closed.dropped_events(), 1);
  const Json again = Parse(closed.ToJson(MoeStreamTraceSummary()));
  ASSERT_FALSE(again.is_discarded());
  EXPECT_EQ(again["traceEvents"].size(), 1);
  EXPECT_EQ(again["summary"]["dropped_events"], 1);

  // A recorder with no room keeps nothing and still writes a trace.
  MoeStreamTraceRecorder none(0);
  none.Record(EventAt(none, MoeStreamTraceEventType::kHostPublish, 1));
  EXPECT_EQ(none.num_events(), 0);
  EXPECT_EQ(none.dropped_events(), 1);
  const Json empty = Parse(none.ToJson(MoeStreamTraceSummary()));
  ASSERT_FALSE(empty.is_discarded());
  EXPECT_EQ(empty["traceEvents"].size(), 0);
  EXPECT_EQ(empty["summary"]["dropped_events"], 1);
}

TEST(MoeStreamTraceTest, RecordIsThreadSafe) {
  constexpr int kThreads = 8;
  constexpr int kEventsPerThread = 2000;
  // Room for every event: all are kept, each with the thread that recorded it.
  {
    MoeStreamTraceRecorder recorder(kThreads * kEventsPerThread);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&recorder, t] {
        for (int i = 0; i < kEventsPerThread; ++i) {
          MoeStreamTraceEvent event;
          event.type = MoeStreamTraceEventType::kIoRead;
          event.ts_ns = MoeStreamMonotonicRawNs();
          event.group = static_cast<uint32_t>(t);
          event.slot = i;
          recorder.Record(event);
        }
      });
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
    EXPECT_EQ(recorder.num_events(), kThreads * kEventsPerThread);
    EXPECT_EQ(recorder.dropped_events(), 0);
    const Json trace = Parse(recorder.ToJson(MoeStreamTraceSummary()));
    ASSERT_FALSE(trace.is_discarded());
    const Json& events = trace["traceEvents"];
    ASSERT_EQ(events.size(), kThreads * kEventsPerThread);
    // Each thread's events are all there, in its order, under one thread id
    // that no other thread has.
    std::vector<int> next(kThreads, 0);
    std::vector<std::set<uint64_t>> tids(kThreads);
    uint64_t previous_ts_ns = 0;
    for (const Json& event : events) {
      const int t = event["args"]["group"].get<int>();
      ASSERT_LT(t, kThreads);
      EXPECT_EQ(event["args"]["slot"].get<int>(), next[t]);
      ++next[t];
      tids[t].insert(event["tid"].get<uint64_t>());
      const uint64_t ts_ns = event["args"]["ts_ns"].get<uint64_t>();
      EXPECT_GE(ts_ns, previous_ts_ns);
      previous_ts_ns = ts_ns;
    }
    std::set<uint64_t> all_tids;
    for (int t = 0; t < kThreads; ++t) {
      EXPECT_EQ(next[t], kEventsPerThread) << t;
      ASSERT_EQ(tids[t].size(), 1) << t;
      all_tids.insert(*tids[t].begin());
    }
    EXPECT_EQ(all_tids.size(), kThreads);
  }
  // Too little room, and the trace is written while the threads still
  // record: every event is either kept or counted as dropped.
  {
    MoeStreamTraceRecorder recorder(kEventsPerThread);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
      threads.emplace_back([&recorder] {
        for (int i = 0; i < kEventsPerThread; ++i) {
          MoeStreamTraceEvent event;
          event.type = MoeStreamTraceEventType::kHostPublish;
          event.ts_ns = MoeStreamMonotonicRawNs();
          recorder.Record(event);
        }
      });
    }
    const Json early = Parse(recorder.ToJson(MoeStreamTraceSummary()));
    for (std::thread& thread : threads) {
      thread.join();
    }
    ASSERT_FALSE(early.is_discarded());
    EXPECT_EQ(early["traceEvents"].size(),
              early["summary"]["num_events"].get<size_t>());
    EXPECT_LE(recorder.num_events(), kEventsPerThread);
    EXPECT_EQ(recorder.num_events() + recorder.dropped_events(),
              kThreads * kEventsPerThread);
    const Json late = Parse(recorder.ToJson(MoeStreamTraceSummary()));
    ASSERT_FALSE(late.is_discarded());
    EXPECT_EQ(late["traceEvents"].size(), recorder.num_events());
    EXPECT_EQ(late["summary"]["dropped_events"].get<uint64_t>(),
              recorder.dropped_events());
  }
}

TEST(MoeStreamTraceTest, EachTracedSessionOfAProcessGetsItsOwnFile) {
  const std::string path = "/some/dir/trace.json";
  const std::string first = MoeStreamNextTraceOutputPath(path);
  const std::string second = MoeStreamNextTraceOutputPath(path);
  const std::string other = MoeStreamNextTraceOutputPath("other.json");
  // The first session of the process writes the path itself, the n-th one
  // after it the path with ".<n>". Another test of this process may have
  // asked before.
  uint64_t n = 0;
  if (first != path) {
    ASSERT_EQ(first.compare(0, path.size() + 1, path + "."), 0) << first;
    n = std::strtoull(first.c_str() + path.size() + 1, nullptr, 10);
    EXPECT_GT(n, 0);
    EXPECT_EQ(first, path + "." + std::to_string(n));
  }
  EXPECT_EQ(second, path + "." + std::to_string(n + 1));
  // The count is of the process, not of the path.
  EXPECT_EQ(other, "other.json." + std::to_string(n + 2));
}

// The switch rule of moe_stream_instrumentation.h.
TEST(MoeStreamInstrumentationTest, ASwitchIsOnOnlyWhenItIsExactlyOne) {
  const char* const names[] = {
      kMoeStreamEnvNvtx,           kMoeStreamEnvFreezeWindow,
      kMoeStreamEnvH2dPayloadOnly, kMoeStreamEnvFastH2dPoll,
      kMoeStreamEnvSkipScaleCheck,
  };
  for (const char* name : names) {
    SCOPED_TRACE(name);
    {
      ScopedEnv unset(name, nullptr);
      EXPECT_FALSE(MoeStreamEnvSwitchIsOn(name));
    }
    {
      ScopedEnv one(name, "1");
      EXPECT_TRUE(MoeStreamEnvSwitchIsOn(name));
    }
    for (const char* off :
         {"", "0", "1 ", " 1", "01", "10", "11", "true", "yes", "on", "2"}) {
      ScopedEnv set(name, off);
      EXPECT_FALSE(MoeStreamEnvSwitchIsOn(name)) << "'" << off << "'";
    }
    // The environment is read at each call: nothing is remembered.
    {
      ScopedEnv one(name, "1");
      EXPECT_TRUE(MoeStreamEnvSwitchIsOn(name));
    }
    ScopedEnv unset(name, nullptr);
    EXPECT_FALSE(MoeStreamEnvSwitchIsOn(name));
  }
}

TEST(MoeStreamInstrumentationTest, NamesAndValuesOfTheVariables) {
  EXPECT_STREQ(kMoeStreamEnvNvtx, "LITERT_NVIDIA_MOE_STREAM_NVTX");
  EXPECT_STREQ(kMoeStreamEnvTracePath, "LITERT_NVIDIA_MOE_STREAM_TRACE_PATH");
  EXPECT_STREQ(kMoeStreamEnvFreezeWindow,
               "LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW");
  EXPECT_STREQ(kMoeStreamEnvH2dPayloadOnly,
               "LITERT_NVIDIA_MOE_STREAM_H2D_PAYLOAD_ONLY");
  EXPECT_STREQ(kMoeStreamEnvFastH2dPoll,
               "LITERT_NVIDIA_MOE_STREAM_FAST_H2D_POLL");
  EXPECT_STREQ(kMoeStreamEnvVramReadyTable,
               "LITERT_NVIDIA_MOE_STREAM_VRAM_READY_TABLE");
  EXPECT_STREQ(kMoeStreamEnvHostVictimSlots,
               "LITERT_NVIDIA_MOE_STREAM_HOST_VICTIM_SLOTS");
  EXPECT_STREQ(kMoeStreamEnvDeviceVictimSlots,
               "LITERT_NVIDIA_MOE_STREAM_DEVICE_VICTIM_SLOTS");
  EXPECT_STREQ(kMoeStreamEnvUseIoUring,
               "LITERT_NVIDIA_MOE_STREAM_USE_IO_URING");
  EXPECT_STREQ(kMoeStreamEnvSkipScaleCheck,
               "LITERT_NVIDIA_MOE_STREAM_SKIP_SCALE_CHECK");
  // The path variable is on when it is not empty.
  {
    ScopedEnv unset(kMoeStreamEnvTracePath, nullptr);
    EXPECT_STREQ(MoeStreamEnvValue(kMoeStreamEnvTracePath), "");
  }
  {
    ScopedEnv empty(kMoeStreamEnvTracePath, "");
    EXPECT_STREQ(MoeStreamEnvValue(kMoeStreamEnvTracePath), "");
  }
  ScopedEnv set(kMoeStreamEnvTracePath, "/tmp/a trace.json");
  EXPECT_STREQ(MoeStreamEnvValue(kMoeStreamEnvTracePath), "/tmp/a trace.json");
}

TEST(MoeStreamInstrumentationTest, TheClocksDoNotGoBack) {
  uint64_t raw = MoeStreamMonotonicRawNs();
  uint64_t mono = MoeStreamMonotonicNs();
  EXPECT_GT(raw, 0);
  EXPECT_GT(mono, 0);
  for (int i = 0; i < 1000; ++i) {
    const uint64_t next_raw = MoeStreamMonotonicRawNs();
    const uint64_t next_mono = MoeStreamMonotonicNs();
    ASSERT_GE(next_raw, raw);
    ASSERT_GE(next_mono, mono);
    raw = next_raw;
    mono = next_mono;
  }
  EXPECT_GT(MoeStreamRealtimeNs(), uint64_t{1577836800} * 1000000000u);
}

}  // namespace
}  // namespace litert::nvidia
