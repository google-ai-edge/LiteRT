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

// The switches of the streaming MoE and the clock of its traces, in one place
// for the session, its trace, the option parser and the plugins.
//
// Every switch is an environment variable. A debug switch is off unless it is
// set as said below, and with all of them off the streaming MoE runs as if
// they did not exist. A switch of an optimization that is on by default says
// so below: "0" turns it off, to compare a run against one without it.
//
// The environment is read when a session is created and when a runtime plugin
// is constructed, never once for the process: a second session or engine in
// the same process sees the environment as it is then.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_STREAM_INSTRUMENTATION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_STREAM_INSTRUMENTATION_H_

#include <chrono>  // NOLINT(build/c++11)
#include <cstdint>
#include <cstdlib>
#include <ctime>

namespace litert::nvidia {

// "1": NVTX3 ranges around the scopes of the streaming MoE (reads, scale
// checks, doorbells, host-to-device copies, plugin enqueues).
inline constexpr char kMoeStreamEnvNvtx[] = "LITERT_NVIDIA_MOE_STREAM_NVTX";
// A path: the session writes a trace of its events there when it stops.
inline constexpr char kMoeStreamEnvTracePath[] =
    "LITERT_NVIDIA_MOE_STREAM_TRACE_PATH";
// "1": the router keeps the experts of its window (a control without
// streaming activity to compare a run against).
inline constexpr char kMoeStreamEnvFreezeWindow[] =
    "LITERT_NVIDIA_MOE_STREAM_FREEZE_WINDOW";
// On by default. A record of a windowed group is read from storage and copied
// to the device as its payload rounded up to 4096 bytes
// (ExpertRecordLayout::aligned_payload_bytes()), not with its padding. "0":
// all of record_stride is read and copied.
inline constexpr char kMoeStreamEnvH2dPayloadOnly[] =
    "LITERT_NVIDIA_MOE_STREAM_H2D_PAYLOAD_ONLY";
// On by default. The transfer thread looks again at once, without sleeping,
// at a copy that just started. "0": it sleeps 50 microseconds between its
// looks at the copies in flight.
inline constexpr char kMoeStreamEnvFastH2dPoll[] =
    "LITERT_NVIDIA_MOE_STREAM_FAST_H2D_POLL";
// A number of microseconds, 10000 if it is not set: how long the server
// thread of a session keeps looking for the next doorbell without sleeping
// after it last had work, so that a doorbell that follows another within
// that time is seen at once. "0": the thread yields for 2 milliseconds and
// then sleeps between its looks.
inline constexpr char kMoeStreamEnvServerSpinUs[] =
    "LITERT_NVIDIA_MOE_STREAM_SERVER_SPIN_US";
// On by default. A windowed group with a device ring has a ready table in
// device memory (moe_stream_mailbox.h), from which a kernel learns that a
// record is on the device ring without a load of host memory. "0": no group
// has one, and the kernels learn it from the mailbox.
inline constexpr char kMoeStreamEnvVramReadyTable[] =
    "LITERT_NVIDIA_MOE_STREAM_VRAM_READY_TABLE";
// Non-negative integer, 0 by default: extra pinned host-RAM victim slots per
// windowed group beyond the active window K.
inline constexpr char kMoeStreamEnvHostVictimSlots[] =
    "LITERT_NVIDIA_MOE_STREAM_HOST_VICTIM_SLOTS";
// Non-negative integer, 0 by default: extra GPU-VRAM victim slots per windowed
// group (clamped to host victim slots, 0 without the device ready table).
inline constexpr char kMoeStreamEnvDeviceVictimSlots[] =
    "LITERT_NVIDIA_MOE_STREAM_DEVICE_VICTIM_SLOTS";
// On by default on Linux. Windowed sources try Linux io_uring direct I/O first
// and fall back to the thread-pool file source when unsupported. "0": never
// try io_uring.
inline constexpr char kMoeStreamEnvUseIoUring[] =
    "LITERT_NVIDIA_MOE_STREAM_USE_IO_URING";
// "1": the scales of a streamed record are not checked when it is read.
inline constexpr char kMoeStreamEnvSkipScaleCheck[] =
    "LITERT_NVIDIA_MOE_STREAM_SKIP_SCALE_CHECK";
// Host-push mover for LUT cache groups on CUDA: default is the streaming-load
// push kernel (M17). "copy": use cudaMemcpyAsync + publish kernel to measure.
inline constexpr char kMoeStreamEnvPush[] = "LITERT_NVIDIA_MOE_STREAM_PUSH";
// Non-negative integer in [0, 1024], 8 by default: maximum misses per launch
// served by the in-graph fill kernel from mapped host memory (0 disables F1).
inline constexpr char kMoeStreamEnvInlineFills[] =
    "LITERT_NVIDIA_MOE_STREAM_INLINE_FILLS";
// On by default. Split cache-mode execution into a hit pass overlapping fills
// and a miss pass after waiting. "0": wait, merge tables, run one pass.
inline constexpr char kMoeStreamEnvTwoPass[] =
    "LITERT_NVIDIA_MOE_STREAM_TWO_PASS";
// On by default. Allow small decode engines to borrow idle tail slots of the
// shared activation arena. "0": never borrow.
inline constexpr char kMoeStreamEnvBorrow[] =
    "LITERT_NVIDIA_MOE_STREAM_BORROW";
// On by default on Windows, off elsewhere: pin mapped file views in place in
// the RAM-rich buffered case instead of copying into the host pool.
inline constexpr char kMoeStreamEnvPinInPlace[] =
    "LITERT_NVIDIA_MOE_STREAM_PIN_IN_PLACE";
// Device memory reserve in MiB kept free when auto-sizing Tier 0 caches
// (clamped to at least 512 MiB).
inline constexpr char kMoeStreamEnvDeviceReserveMb[] =
    "LITERT_NVIDIA_MOE_DEVICE_RESERVE_MB";

// Whether the environment turns the switch `name` on: its value is exactly
// "1". Unset, empty, "0" and anything else are off.
inline bool MoeStreamEnvSwitchIsOn(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// What the environment says about the switch `name`, for a switch that has a
// default: 1 if its value is exactly "1", 0 if it is exactly "0", and -1 if
// it says nothing (unset, empty, or anything else), which leaves the default.
inline int MoeStreamEnvTristate(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0' || value[1] != '\0') {
    return -1;
  }
  return value[0] == '1' ? 1 : value[0] == '0' ? 0 : -1;
}

// The value of the environment variable `name`, "" if it is not set: for the
// variable that is a path, which is on when it is not empty.
inline const char* MoeStreamEnvValue(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr ? value : "";
}

// The clock of trace events, nanoseconds: monotonic and, on Linux, the one
// that is not adjusted by NTP (CLOCK_MONOTONIC_RAW). A trace says which clock
// it is and what the other clocks read when it began (its clock_sync).
inline uint64_t MoeStreamMonotonicRawNs() {
#if defined(__linux__)
  timespec now = {};
  clock_gettime(CLOCK_MONOTONIC_RAW, &now);
  return static_cast<uint64_t>(now.tv_sec) * 1000000000u +
         static_cast<uint64_t>(now.tv_nsec);
#else
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
#endif
}

// The name of the clock that MoeStreamMonotonicRawNs() reads.
inline const char* MoeStreamMonotonicRawClockName() {
#if defined(__linux__)
  return "CLOCK_MONOTONIC_RAW";
#else
  return "steady_clock";
#endif
}

// CLOCK_MONOTONIC on Linux, the same clock as above elsewhere, nanoseconds.
// Only to relate the trace clock to others (the clock_sync of a trace).
inline uint64_t MoeStreamMonotonicNs() {
#if defined(__linux__)
  timespec now = {};
  clock_gettime(CLOCK_MONOTONIC, &now);
  return static_cast<uint64_t>(now.tv_sec) * 1000000000u +
         static_cast<uint64_t>(now.tv_nsec);
#else
  return MoeStreamMonotonicRawNs();
#endif
}

// Wall-clock time since the Unix epoch, nanoseconds. Only for the clock_sync
// of a trace.
inline uint64_t MoeStreamRealtimeNs() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_STREAM_INSTRUMENTATION_H_
