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

// Model-scoped streaming MoE session for the NVIDIA TensorRT-RTX backend.
//
// One MoeStreamSession is owned by a LiteRtDispatchDeviceContext (one per
// CompiledModel). It owns:
//   - a server thread that ticks mailbox heartbeats, polls doorbells, drives
//     WindowSlotTable, and dispatches storage reads / H2D migrations without
//     ever making a CUDA/device call (Invariant I3);
//   - a shared IoExecutor whose reader threads read expert records straight
//     into aligned pinned host-ring slots via ExpertRecordSource;
//   - a transfer thread that owns a non-blocking H2D stream (relaxed capture
//     mode) and promotes host-ring slots to device-ring slots via polled
//     cudaEventQuery (never blocking synchronize while serving);
//   - per-group rings, mapped mailboxes, and device shadows, attached lazily
//     and idempotently per external_buffer_id.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_SESSION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_SESSION_H_

#include <atomic>
#include <chrono>
#include <condition_variable>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>  // NOLINT(build/c++11)
#include <optional>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_map>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/cc/litert_expected.h"
#include "litert/vendors/nvidia/dispatch/moe_stream_cache.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/expert_record_source.h"
#include "weight_loader/streaming/io_executor.h"
#include "weight_loader/streaming/lut_moe_record_layout.h"
#include "weight_loader/streaming/memory_availability.h"
#include "weight_loader/streaming/window_slot_table.h"
#include "weight_loader/weight_file_range.h"

namespace litert::nvidia {

class MoeStreamTraceRecorder;  // moe_stream_trace.h

// Mapped host allocation (host-accessible and device-visible, aligned to
// requested alignment).
struct MoeStreamMappedAllocation {
  void* host_ptr = nullptr;
  void* device_ptr = nullptr;
  void* raw_alloc = nullptr;
  size_t raw_bytes = 0;
};

// Device-only allocation (device-accessible, aligned to requested alignment).
struct MoeStreamDeviceAllocation {
  void* device_ptr = nullptr;
  void* raw_alloc = nullptr;
  size_t raw_bytes = 0;
};

// Opaque handle for an in-flight asynchronous host-to-device copy.
struct MoeStreamAsyncCopyHandle {
  uint64_t token = 0;
};

// How a CUDA backend moves the records of a LUT cache group to the device.
enum class MoeStreamPushMode {
  kKernel,      // moe_cache::LaunchPush: streaming loads of mapped memory.
  kCopyEngine,  // cudaMemcpyAsync, then a publish kernel.
  // The default. The fills of a decode step, which a captured graph waits
  // for, take the push kernel. The waves of a prefill batch
  // (moe_cache::kRequestBank), which are many records at once and outside any
  // captured graph, take the copy engine.
  kAuto,
};

// The mode that `value`, the value of LITERT_NVIDIA_MOE_STREAM_PUSH, selects:
// kAuto if the variable is not set (null) or empty, or is "auto"; the push
// kernel for every record if it is "kernel" or "1"; the copy engine for every
// record if it is "copy" or "0". Anything else is an error, which fails
// MoeStreamSession::Create(): a value that selected nothing would silently
// measure the default.
Expected<MoeStreamPushMode> ParseMoeStreamPushMode(const char* value);

// The name of `mode` in a metrics line: "auto", "kernel" or "copy".
const char* MoeStreamPushModeName(MoeStreamPushMode mode);

// What a device backend has done since it was created: for tests and
// diagnostics. A backend that does not count reports zeros.
struct MoeStreamDeviceBackendStats {
  // The completion events (or what the backend tells the end of a copy by)
  // that it created, and those that it keeps for reuse now.
  uint64_t events_created = 0;
  uint64_t events_pooled = 0;
  // The copies that it started, completed, and the most in flight at once.
  uint64_t copies_started = 0;
  uint64_t copies_completed = 0;
  uint64_t peak_copies_in_flight = 0;
  // The publications to a device ready table that it put on its stream
  // (StartH2DAndPublish()), whether or not they found the word they expected.
  uint64_t ready_publishes = 0;
  // Longest wall-clock duration observed for one StartH2DAndPublish(), one
  // PollCopyComplete() call on the transfer thread, and one AllocateMapped()
  // call, in microseconds.
  uint64_t max_start_publish_us = 0;
  uint64_t max_poll_copy_us = 0;
  uint64_t max_alloc_mapped_us = 0;
  // How StartCachePush() moves the records of LUT cache groups (see
  // MoeStreamPushMode), and how many it has moved with each mover. A backend
  // without a push kernel has the copy engine only (StartH2DAndPublish()).
  MoeStreamPushMode push_mode = MoeStreamPushMode::kCopyEngine;
  uint64_t kernel_pushes = 0;
  uint64_t copy_engine_pushes = 0;
  // Whether the backend preloaded the cache and LUT MoE kernels and verified
  // its transfer-stream publish kernel with a stale CAS before serving (M14).
  bool kernels_preloaded = false;
  bool publish_self_tested = false;
};

// Timing milestones of one cache-group fill, measured in both mailbox heartbeat
// ticks and monotonic microseconds since session creation, for failure
// diagnostics and tests.
struct SlowestCacheFillTiming {
  uint32_t request_seq = 0;
  int32_t key = -1;
  int32_t slot = -1;
  uint64_t seen_us = 0;
  uint32_t seen_hb = 0;
  uint64_t read_done_us = 0;
  uint32_t read_done_hb = 0;
  uint64_t publish_call_us = 0;
  uint32_t publish_call_hb = 0;
  uint64_t copy_done_us = 0;
  uint32_t copy_done_hb = 0;
  uint64_t total_us = 0;
  bool has_read_done = false;
  bool has_publish_call = false;
  bool completed = false;
};

// Device memory & transfer abstraction so CPU tests can inject a heap-backed
// mock while production and GPU tests use CUDA.
//
// InitTransferThread(), StartH2D(), StartH2DAndPublish(), PollCopyComplete(),
// CalibrateHeartbeatPolls() and ShutdownTransferThread() are called on the
// transfer thread of a session only: a backend needs no lock for the state
// that only they touch. The other functions may be called on any thread.
class MoeStreamDeviceBackend {
 public:
  virtual ~MoeStreamDeviceBackend() = default;

  // Initializes thread-local device state on the transfer thread (called once
  // at transfer thread startup; never on the server thread).
  virtual Expected<void> InitTransferThread() = 0;

  // Cleans up transfer-thread resources (called once at transfer thread exit).
  virtual void ShutdownTransferThread() = 0;

  // Whether this backend provides a separate device ring tier.
  virtual bool SupportsDeviceTier() const = 0;

  // Allocates mapped pinned host memory of `size` bytes with both host_ptr and
  // device_ptr aligned to `alignment` (power of two).
  virtual Expected<MoeStreamMappedAllocation> AllocateMapped(
      size_t size, size_t alignment) = 0;
  virtual void FreeMapped(const MoeStreamMappedAllocation& alloc) = 0;

  // Allocates device memory of `size` bytes with device_ptr aligned to
  // `alignment` (power of two).
  virtual Expected<MoeStreamDeviceAllocation> AllocateDevice(
      size_t size, size_t alignment) = 0;
  virtual void FreeDevice(const MoeStreamDeviceAllocation& alloc) = 0;

  // Copies initial host state to device memory during attach (outside capture).
  virtual Expected<void> UploadInitial(void* dst_device, const void* src_host,
                                       size_t bytes) = 0;

  // Starts an async H2D copy on the transfer thread's stream. Never blocks.
  virtual Expected<MoeStreamAsyncCopyHandle> StartH2D(void* dst_device,
                                                      const void* src_host,
                                                      size_t bytes) = 0;

  // Whether StartH2DAndPublish() publishes: whether a session may give its
  // groups a device ready table (moe_stream_mailbox.h). What it returns does
  // not change once InitTransferThread() has returned.
  virtual bool SupportsReadyTable() const { return false; }

  // StartH2D(), followed on the same stream, in order, by the publication of
  // the copy in a device ready table: word `index` of `ready_table` (device
  // memory, 64-bit words) becomes `desired` if and only if it is `expected`
  // when the copy is complete, as one atomic step. `bytes` == 0: no copy,
  // only the publication (the record is where `desired` says already). The
  // handle is complete when both are. Never blocks.
  //
  // Only the calling group knows its table length and validates `index`
  // before calling; backends enforce `index < moe_cache::kMaxKeys` as a
  // sanity bound only.
  //
  // If it fails, the publication may or may not take place, and a copy that
  // was started may still land: the caller must treat the destination as
  // written at an unknown time, and as possibly published.
  //
  // A backend for which SupportsReadyTable() is false is not asked for this;
  // what it inherits copies and publishes nothing.
  virtual Expected<MoeStreamAsyncCopyHandle> StartH2DAndPublish(
      void* dst_device, const void* src_host, size_t bytes,
      void* /*ready_table*/, uint32_t /*index*/, uint64_t /*expected*/,
      uint64_t /*desired*/) {
    return StartH2D(dst_device, src_host, bytes);
  }

  // Transfer stream only. Copies one cache-group record from page-locked,
  // device-mapped host memory (`src_mapped_device`, with host alias `src_host`)
  // into `fill.slot` and publishes READY via CAS. `bank` tells a fill of a
  // wave of a prefill batch from one of a decode step. On CUDA the mover is
  // moe_cache::LaunchPush (streaming-load kernel, M17) or
  // StartH2DAndPublish(), as LITERT_NVIDIA_MOE_STREAM_PUSH and `bank` select
  // (see MoeStreamPushMode).
  virtual Expected<MoeStreamAsyncCopyHandle> StartCachePush(
      const moe_cache::View& view, const moe_cache::Fill& fill,
      void* dst_device, const void* src_host, const void* /*src_mapped_device*/,
      size_t bytes, bool /*bank*/) {
    return StartH2DAndPublish(dst_device, src_host, bytes, view.ready,
                              static_cast<uint32_t>(fill.slot), fill.ready_word,
                              moe_cache::Published(fill.ready_word));
  }

  // Polls an in-flight H2D copy on the transfer thread. Returns true when done
  // (releasing the handle's resources), false if still in flight, or Error.
  virtual Expected<bool> PollCopyComplete(MoeStreamAsyncCopyHandle handle) = 0;

  // Runs a short calibration kernel on the transfer stream polling
  // `mailbox_heartbeat_dev` (with `host_status` at +4 bytes for early stop)
  // until it advances by `target_ticks` ticks (bounded by `max_polls`).
  // Sets `*measured_ticks` (if non-null) to the actual ticks elapsed during the
  // kernel loop. Returns the measured poll count, or 0 if unsupported.
  virtual Expected<uint32_t> CalibrateHeartbeatPolls(
      const void* mailbox_heartbeat_dev, uint32_t target_ticks,
      uint32_t max_polls, uint32_t* measured_ticks) = 0;

  // Snapshot only, between invocations. The hot path never reads back the
  // device-owned control words. False if the backend cannot read them.
  virtual bool ReadCacheControl(const moe_cache::Control* /*device*/,
                                moe_cache::Control* /*host*/) {
    return false;
  }

  // What the backend has done so far. May be called on any thread, also while
  // the transfer thread runs.
  virtual MoeStreamDeviceBackendStats DebugStats() const { return {}; }
};

// Heap-backed device backend for CPU unit tests (zero CUDA dependency).
std::unique_ptr<MoeStreamDeviceBackend> CreateHostMoeStreamDeviceBackend(
    bool supports_device_tier = true);

// CUDA-backed device backend (available when compiled with CUDA support;
// returns nullptr in CPU-only builds).
std::unique_ptr<MoeStreamDeviceBackend> CreateCudaMoeStreamDeviceBackend(
    int device_id = -1);

// Switches of a session. MoeStreamSession::Create() takes each one from the
// environment (the variables of trtllm/moe_stream_instrumentation.h), which
// it reads once, there: nvtx and trace_path are on if the configuration or
// the environment asks for them; h2d_payload_only, fast_h2d_poll and
// vram_ready_table are what the environment says ("0" or "1") and what the
// configuration says when the environment says nothing; server_spin_us is the
// number that the environment gives, if it gives one.
struct MoeStreamDebugOptions {
  // NVTX3 ranges around the scopes of the session, for a profiler that
  // collects them: "moe_stream::pread" and "moe_stream::validate_scales" on
  // the reader threads, "moe_stream::doorbell", "moe_stream::read_done" and
  // "moe_stream::migrate_done" on the server thread, "moe_stream::h2d_start"
  // and "moe_stream::h2d_poll_done" on the transfer thread. They exist in a
  // build with CUDA (not on Windows); elsewhere the option does nothing.
  bool nvtx = false;
  // Not empty: the session writes a trace of its events (moe_stream_trace.h)
  // to this file when it stops. See MoeStreamSession::trace_output_path().
  std::string trace_path;
  // A record of a windowed group is read from storage and copied to the
  // device as its first aligned_payload_bytes() (ExpertRecordLayout): the
  // payload rounded up to 4096 bytes, which is what direct I/O can read and
  // what a device copies fastest. The rest of record_stride is padding, which
  // the windowed MoE kernels do not use, and the slots stay record_stride
  // apart. Off: all of record_stride is read and copied. The records of a
  // pool group are read whole either way.
  bool h2d_payload_only = true;
  // The transfer thread looks at the copies in flight again at once, without
  // a system call, for the first 200 microseconds after it started one or saw
  // one complete: a copy of a record takes a few microseconds. After that it
  // sleeps between looks, 10 microseconds at first and twice as long each
  // time up to 50. Off: it sleeps 50 microseconds between looks, always.
  bool fast_h2d_poll = true;
  // How long the server thread keeps looking for the next doorbell, with a
  // pause instruction and no system call, after it last had work:
  // microseconds, at most kMoeStreamMaxServerSpinUs. While a model decodes,
  // doorbells follow each other within milliseconds, and a thread that sleeps
  // between them sees the next one late; the thread holds a core for this
  // long after the last doorbell and then sleeps as before. 0: it yields for
  // 2 milliseconds after it last had work and then sleeps. The default spans
  // the gaps between the invocations of a generation loop, not only those
  // between the layers of one step: a thread that went to sleep between two
  // steps serves the first doorbell of the next one late. The environment
  // (LITERT_NVIDIA_MOE_STREAM_SERVER_SPIN_US) replaces the value; one that
  // is not a number in range fails MoeStreamSession::Create().
  int32_t server_spin_us = 100000;
  // A windowed group that has a device ring gets a ready table in device
  // memory (moe_stream_mailbox.h), if the backend can publish to one: the
  // kernels of the group learn from it, without a load of host memory, that
  // a record is on the device ring. Off: no group has one, and the kernels
  // learn it from the mailbox, as they do for a record that the table does
  // not have.
  bool vram_ready_table = true;
  // On Linux, windowed bank sources try io_uring direct I/O first so the
  // server thread submits and reaps reads without an executor wake-up, falling
  // back to the thread-pool file source when unsupported. Off: never try
  // io_uring.
#if defined(__linux__)
  bool use_io_uring = true;
#else
  bool use_io_uring = false;
#endif
};

// The longest that a server thread may be asked to spin: one minute.
inline constexpr int32_t kMoeStreamMaxServerSpinUs = 60 * 1000 * 1000;

// The defaults of the cache I/O ring and of the chunks of a host tier
// (MoeStreamSessionConfig), and the bounds of the ring's granule.
inline constexpr int32_t kMoeStreamCacheRingGranuleBytes = 256 << 10;
inline constexpr int32_t kMoeStreamMinCacheRingGranuleBytes = 4096;
inline constexpr int32_t kMoeStreamMaxCacheRingGranuleBytes = 2 << 20;
inline constexpr int64_t kMoeStreamCacheHostChunkBytes = 128 << 20;
// How a host tier grows (MoeStreamSessionConfig): the share of the time that
// it may spend pinning, the time without a request after which that share
// does not apply, and the first wait after a chunk that could not be pinned,
// which doubles up to kMoeStreamCacheHostGrowRetryCap times itself.
inline constexpr int32_t kMoeStreamCacheHostGrowDutyPct = 100;
inline constexpr int64_t kMoeStreamCacheHostGrowIdleUs = 50 * 1000;
inline constexpr int32_t kMoeStreamCacheHostGrowRetryMs = 1000;
inline constexpr int32_t kMoeStreamCacheHostGrowRetryCap = 30;

struct MoeStreamSessionConfig {
  // < 0: unset (backend auto-sizes; allows device rings).
  // == 0: disable device rings (kernels read pinned host rings).
  // > 0: total device ring budget in bytes across attached groups.
  int64_t device_cache_bytes = -1;
  // < 0: unset (auto-sized).
  // >= 0: total pinned host staging budget in bytes; insufficient budget fails
  // AttachGroup.
  int64_t host_staging_bytes = -1;
  // Reader threads in IoExecutor (1..64). 0: auto min(16, hardware threads).
  int32_t io_threads = 0;
  // Maximum device wait duration before watchdog timeout, ms (> 0).
  int32_t watchdog_timeout_ms = 5000;
  // Host liveness heartbeat period, us (> 0).
  int32_t heartbeat_period_us = 1000;
  // Load initial_ids on AttachGroup.
  bool prefetch_initial_window = true;
  // Debug override: never allocate or promote to device rings.
  bool host_ring_only = false;
  // Run one-time GPU stale_poll_limit calibration on the transfer stream.
  bool enable_calibration = true;
  // Expected number of dynamic pool groups sharing host_staging_bytes /
  // device_cache_bytes (>= 1). Used to partition auto-sized pool budgets across
  // multi-layer models so earlier layers do not exhaust the budget of later
  // layers.
  int32_t expected_pool_groups = 1;
  // Extra LRU victim slots per windowed group beyond the active window K
  // (0 = disabled; floor behaviour). Clamped per group to min(E - K, 4096)
  // and shrunk to fit host_staging_bytes / device_cache_bytes;
  // device_victim_slots is clamped <= host_victim_slots and requires a device
  // ready table and device ring.
  int32_t host_victim_slots = 0;
  int32_t device_victim_slots = 0;
  // The pinned I/O ring of the session's LUT cache groups, through which a
  // record is read when no slot of a host tier takes it: its size in bytes.
  // 0: 128 MiB (PinnedIoRing::kDefaultBytes), but the 64 MiB of earlier
  // versions if host_staging_bytes is set and smaller than the default ring,
  // or if the default ring cannot be pinned: a configuration that fit keeps
  // fitting. A record must fit the ring, or AttachCacheGroup() fails.
  int64_t cache_ring_bytes = 0;
  // The granule of that ring, bytes: a power of two in [4096, 2 MiB]. A read
  // takes whole granules.
  int32_t cache_ring_granule_bytes = kMoeStreamCacheRingGranuleBytes;
  // A host tier of a LUT cache group is pinned in chunks of this many bytes
  // (at least one record). Pinning a chunk stalls every launch of the
  // session for as long as it takes. That time has a fixed part, so a tier
  // of larger chunks spends less of it in all, in longer stalls.
  int64_t cache_host_chunk_bytes = kMoeStreamCacheHostChunkBytes;
  // The most of the time, percent in [1, 100], that a group in use spends
  // pinning its host tier: after a chunk that took t, the next one starts no
  // sooner than t * (100 - duty) / duty later. 100: at once. A group that
  // has had no request for cache_host_grow_idle_us microseconds stalls
  // nobody by pinning, and does not wait.
  int32_t cache_host_grow_duty_pct = kMoeStreamCacheHostGrowDutyPct;
  int64_t cache_host_grow_idle_us = kMoeStreamCacheHostGrowIdleUs;
  // A chunk that cannot be pinned (the host is short of memory now, or the
  // pin fails) is tried again after this many milliseconds, then after
  // twice as many, up to kMoeStreamCacheHostGrowRetryCap times as many: the
  // tier is not given up.
  int32_t cache_host_grow_retry_ms = kMoeStreamCacheHostGrowRetryMs;
  MoeStreamDebugOptions debug;
};

// Point-in-time snapshot of all 19 streaming metrics (stream_metrics.h).
struct MoeStreamMetricsSnapshot {
  // Dynamic cumulative counters (take deltas over a collection window).
  int64_t prefetches = 0;
  int64_t cache_hits = 0;
  int64_t cache_misses = 0;
  int64_t reselect_hits = 0;
  int64_t reads = 0;
  int64_t bytes_read = 0;
  int64_t io_wait_us = 0;
  int64_t stalls = 0;
  int64_t stall_us = 0;
  int64_t doorbells = 0;
  int64_t bypassed_doorbells = 0;
  int64_t host_reads = 0;
  int64_t h2d_copies = 0;
  int64_t victim_vram_hits = 0;
  int64_t victim_host_hits = 0;
  int64_t errors = 0;
  // Static gauges (sampled at StopMetricsCollection).
  int64_t direct_io = 0;
  int64_t device_bytes = 0;
  int64_t pinned_host_bytes = 0;
  // Additional cache-group counters and gauges (arch §4.13).
  int64_t inline_fills = 0;
  int64_t evictions = 0;
  int64_t bank_fills = 0;
  int64_t borrowed_device_bytes = 0;
  // The used experts of prefill batches whose records the pool already held
  // (not one of the exported stream metrics).
  int64_t bank_hits = 0;

  // Diagnostic totals for traces and tests. They are not among the 19 stream
  // metrics and are not exported as such.
  // Read calls that the sources made to the operating system, and those of
  // them that came back short (StreamCounters).
  int64_t os_read_syscalls = 0;
  int64_t short_reads = 0;
  // The bytes of the copies that h2d_copies counts.
  int64_t h2d_bytes = 0;
  // The doorbells of windowed groups for which the server read one wanted id,
  // the one that the doorbell said had changed, instead of the window.
  int64_t hinted_doorbells = 0;
};

class MoeStreamSession {
 public:
  // Specification of one routed bank group attached to the session.
  struct GroupSpec {
    uint32_t external_buffer_id = 0;
    uint64_t bank_length = 0;
    int32_t window = 0;  // 1 <= K <= LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS, K < E
    weight_loader::streaming::ExpertRecordLayout layout;
    // Size K, distinct ids in [0, E). Empty defaults to [0, 1, ..., K-1].
    std::vector<int32_t> initial_ids;
  };

  // Factory producing an ExpertRecordSource for a bank group.
  using SourceFactory = std::function<
      Expected<std::unique_ptr<weight_loader::streaming::ExpertRecordSource>>(
          uint32_t external_buffer_id,
          const weight_loader::streaming::ExpertRecordLayout& layout,
          uint64_t bank_length,
          weight_loader::streaming::IoExecutor* executor)>;

  // Specification of one dynamic pool group attached for `tfl.custom("moe")`
  // (§7, packing "odml.moe_expert_records.v1").
  struct PoolGroupSpec {
    uint32_t external_buffer_id = 0;
    uint64_t bank_length = 0;
    int32_t experts = 0;          // 1 <= E <= 1024
    int32_t top_k = 0;            // 1 <= top_k <= 32, top_k <= E
    int32_t model_dim = 0;        // >= 32, % 32 == 0
    int32_t hidden_dim = 0;       // >= 32, % 32 == 0
    int32_t scale_type = 0;       // 0 FP32, 1 FP16
    int32_t weight_encoding = 0;  // 0 INT4, 1 INT2, 2 centered INT2
    uint32_t scale_repeat[3] = {1, 1, 1};
    uint32_t record_stride = 0;       // % 4096 == 0
    uint32_t record_alignment = 4096;  // power-of-two multiple of 4096
    // Requested host pool slot count (0 = auto-size from host_staging_bytes).
    int32_t pool_slots = 0;
  };

  struct GroupState;
  struct PoolGroupState;
  struct CacheGroupState;

  using CacheSourceFactory = MoeStreamCacheSourceFactory;

  // One class of layers with identical bank layouts. The first attachment
  // fixes their order, dedicated slot count and maximum borrowed capacity.
  struct CacheGroupSpec {
    std::vector<MoeStreamCacheBank> banks;
    int top_k = 0;
    int n0 = 0;
    int nb_max = 0;
    int inline_fill_max = 8;
    weight_loader::streaming::DirectIoMode direct_io =
        weight_loader::streaming::DirectIoMode::kAuto;
    // Unset: query system memory at attach and before growing the host tier.
    std::optional<weight_loader::streaming::MemoryAvailability> memory;
    // For RAM pressure and I/O policy across classes. Zero: this class only.
    uint64_t total_bank_bytes = 0;
  };

  class CacheGroupHandle {
   public:
    CacheGroupHandle() = default;
    explicit operator bool() const { return state_ != nullptr; }
    std::shared_ptr<void> owner() const { return state_; }
    moe_cache::View view() const;
    weight_loader::streaming::LutMoeRecordLayout layout() const;
    moe_cache::Mailbox* host_mailbox() const;
    moe_cache::Mailbox* device_mailbox() const { return view().mailbox; }
    uint8_t* dedicated() const;
    int n0() const;
    int num_slots() const { return view().num_slots; }
    int bank_width() const { return view().bank_width; }
    int inline_fill_max() const;
    uint32_t record_stride() const { return layout().record_stride; }
    int layer(uint32_t external_buffer_id) const;  // -1 if not in this class.
    const float* device_tensor_scales(int layer) const;  // FP32 [2][experts].

    // Dispatch mirrors its region change here, after the last user of the
    // old arena and before a plan may request a slot of the new one.
    Expected<void> SetBorrowedRegion(uint8_t* base, int slots) const;

   private:
    friend class MoeStreamSession;
    explicit CacheGroupHandle(std::shared_ptr<CacheGroupState> state)
        : state_(std::move(state)) {}
    bool Serve(bool* polling_in_flight) const;
    void MarkIngested() const;
    bool ingested() const;
    void PublishStopped() const;
    void Drain() const;
    bool AddMetrics(MoeStreamMetricsSnapshot& out, int64_t hb_us) const;
    std::shared_ptr<CacheGroupState> state_;
  };

  // Shared ownership handle to an attached dynamic pool group (§7).
  class PoolGroupHandle {
   public:
    PoolGroupHandle() = default;
    explicit PoolGroupHandle(std::shared_ptr<PoolGroupState> state)
        : state_(std::move(state)) {}

    explicit operator bool() const { return state_ != nullptr; }
    uint32_t external_buffer_id() const;
    int32_t experts() const;
    int32_t pool_slots() const;
    uint32_t record_stride() const;
    uint64_t pool_slot_stride() const;
    int32_t compact_scales() const;
    int32_t weight_bits() const;
    int32_t centered() const;
    uint64_t piece_offset(int piece) const;

    // Host-side pointers (CPU tests & host inspection).
    LiteRtNvidiaMoePoolMailbox* host_mailbox() const;
    const int32_t* host_pool_slot() const;
    const uint8_t* host_pool_records() const;

    // Device-visible pointers (CUDA kernels).
    LiteRtNvidiaMoePoolMailbox* device_mailbox() const;
    const int32_t* device_pool_slot() const;
    const uint8_t* device_pool_records() const;

    std::shared_ptr<void> owner() const { return state_; }

   private:
    std::shared_ptr<PoolGroupState> state_;
  };

  // Shared ownership handle to an attached bank group. Keeping a handle alive
  // guarantees the mailbox, shadow, and ring pointers stay valid even if
  // Stop() has already run (in which case host_status is HostStopped).
  class GroupHandle {
   public:
    GroupHandle() = default;
    explicit GroupHandle(std::shared_ptr<GroupState> state)
        : state_(std::move(state)) {}

    explicit operator bool() const { return state_ != nullptr; }
    uint32_t external_buffer_id() const;
    int32_t window() const;
    uint32_t record_stride() const;
    uint32_t record_alignment() const;
    bool has_device_ring() const;
    // The bytes of one host-to-device copy of a record of this group.
    uint32_t h2d_bytes_per_copy() const;
    // The bytes that one read of a record of this group asks of its source:
    // those of a copy.
    uint32_t read_bytes_per_record() const;
    // ExpertRecordLayout::active_payload_bytes() of the group's records.
    uint32_t active_payload_bytes() const;

    // Host-side pointers (CPU tests & host inspection).
    LiteRtNvidiaMoeStreamMailbox* host_mailbox() const;
    const uint8_t* host_ring() const;

    // Device-visible pointers (CUDA kernels).
    LiteRtNvidiaMoeStreamMailbox* device_mailbox() const;
    LiteRtNvidiaMoeStreamShadow* device_shadow() const;
    const uint8_t* device_host_ring() const;
    const uint8_t* device_ring() const;
    // The device ready table of the group
    // (LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS words of device memory), or null
    // if it has none. Every kernel of the group gets it, or none does: a
    // kernel that posts a wanted id without it leaves in it what was ready
    // for the id before.
    uint64_t* device_ready() const;
    // Host-side and device-visible pointers to the mapped host ready table
    // (LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS words, allocated only when
    // host_victim_slots() > 0), or null when host victim caching is disabled.
    const uint64_t* host_ready() const;
    const uint64_t* device_host_ready() const;
    int32_t host_victim_slots() const;
    int32_t device_victim_slots() const;
    // Device-visible pointer to the resident scale table of a format-2 group
    // (E * scale_entry_bytes() bytes), or null for format 1.
    const uint8_t* resident_scales() const;
    uint32_t scale_entry_bytes() const;

    // Underlying shared owner (for MoeStreamBinder::Bind).
    std::shared_ptr<void> owner() const { return state_; }

   private:
    std::shared_ptr<GroupState> state_;
  };

  static Expected<std::shared_ptr<MoeStreamSession>> Create(
      const MoeStreamSessionConfig& config, SourceFactory source_factory,
      std::unique_ptr<MoeStreamDeviceBackend> backend,
      CacheSourceFactory cache_source_factory = {});

  ~MoeStreamSession();

  MoeStreamSession(const MoeStreamSession&) = delete;
  MoeStreamSession& operator=(const MoeStreamSession&) = delete;

  // Lazily attaches (or idempotently returns) the bank group for `spec`.
  // Fails on invalid/mismatched spec, truncated bank, or host budget exceeded.
  Expected<GroupHandle> AttachGroup(const GroupSpec& spec);

  // Looks up an already-attached bank group by `external_buffer_id`.
  Expected<GroupHandle> FindGroup(uint32_t external_buffer_id) const;

  // Lazily attaches (or idempotently returns) a dynamic pool group for
  // `tfl.custom("moe")` (§7) using the same server thread, heartbeat,
  // IoExecutor, ExpertRecordSource, counters, and CheckStatus().
  Expected<PoolGroupHandle> AttachPoolGroup(const PoolGroupSpec& spec);

  // Looks up an already-attached dynamic pool group by `external_buffer_id`.
  Expected<PoolGroupHandle> FindPoolGroup(uint32_t external_buffer_id) const;

  // Attach once the device budget is known, before the first capture. Every
  // bank in a class returns the same handle; partial overlaps are rejected.
  Expected<CacheGroupHandle> AttachCacheGroup(const CacheGroupSpec& spec);
  Expected<CacheGroupHandle> FindCacheGroup(uint32_t external_buffer_id) const;
  bool has_cache_groups() const;

  const MoeStreamSessionConfig& config() const { return config_; }

  // The debug options in effect: those of the configuration and those that
  // the environment turned on when the session was created.
  const MoeStreamDebugOptions& debug_options() const { return debug_; }

  // The file that Stop() writes the trace of this session to: the trace path
  // in effect, with a suffix ".<n>" for the n-th traced session of the process
  // after the first. Empty if the session is not traced.
  std::string trace_output_path() const { return trace_output_path_; }

  // The plugins whose enqueue() a traced session records.
  enum class EnqueuedPlugin { kRouterSelect, kWindowedMoe };

  // Records one enqueue() of a plugin of the group `external_buffer_id` in
  // the trace: its kernel launches took from `begin_ns` to `end_ns`
  // (MoeStreamMonotonicRawNs()). Does nothing if the session is not traced;
  // after Stop() the event is dropped. May be called on any thread.
  void RecordPluginEnqueue(EnqueuedPlugin plugin, uint32_t external_buffer_id,
                           uint64_t begin_ns, uint64_t end_ns) noexcept;

  // Updates dynamic runtime options (watchdog_timeout_ms, heartbeat_period_us).
  Expected<void> UpdateDynamicConfig(int32_t watchdog_timeout_ms,
                                     int32_t heartbeat_period_us);

  // Checks sticky session error and all mailbox status words (plain memory
  // reads, zero CUDA calls). Once an error occurs it stays sticky (I9).
  Expected<void> CheckStatus();

  // Returns cumulative counters and current gauges across all attached groups.
  MoeStreamMetricsSnapshot SnapshotMetrics() const;

  // One line for a log: the counters of SnapshotMetrics(), what the backend
  // and the cache I/O ring have done, and the switches that decide how LUT
  // cache groups are served, as
  //   reads=... | backend: started=... | ring: cap=... | cfg: push=...
  // The per-group fields of cfg (inline_fill_max, n0, bank_width) list the
  // cache groups in the order they were attached, separated by commas, and
  // are "-" without one. Reads the device-owned control words, so call it
  // between invocations only, like SnapshotMetrics().
  std::string DebugMetricsLine() const;

  // Idempotently stops the session in teardown order (§6.1): publishes
  // HostStopped, joins server thread, destroys IoExecutor, joins transfer
  // thread, writes the trace if there is one, and releases the session's
  // references to groups.
  void Stop();

  // Test hooks.
  void PauseServerForTest(bool pause);
  std::thread::id server_thread_id_for_test() const;
  bool WaitForCalibrationForTest(
      std::chrono::milliseconds timeout = std::chrono::seconds(10));
  uint32_t calibrated_stale_poll_limit() const {
    return stale_poll_limit_.load(std::memory_order_acquire);
  }
  uint32_t last_calibration_polls() const {
    return last_calibration_polls_.load(std::memory_order_acquire);
  }
  bool calibration_ran() const {
    return calibration_ran_.load(std::memory_order_acquire);
  }
  void SetVictimInvariantCheckForTest(bool enable) {
    check_victim_invariants_.store(enable, std::memory_order_release);
  }
  uint64_t victim_invariant_violations_for_test() const {
    return victim_invariant_violations_.load(std::memory_order_acquire);
  }
  struct CacheRingStats {
    uint64_t capacity_bytes = 0;
    uint64_t granule_bytes = 0;
    uint64_t bytes_in_flight = 0;
    uint64_t peak_bytes_in_flight = 0;
    uint64_t acquisitions = 0;
    uint64_t failed_acquisitions = 0;
    uint64_t releases = 0;
  };
  CacheRingStats cache_ring_stats_for_test() const;
  MoeStreamDeviceBackendStats backend_stats_for_test() const;
  SlowestCacheFillTiming slowest_cache_fill_for_test() const;
  SlowestCacheFillTiming latest_cache_fill_for_test() const;

 private:
  struct CacheFillTiming {
    uint32_t request_seq = 0;
    int32_t key = -1;
    int32_t slot = -1;
    uint64_t seen_us = 0;
    uint32_t seen_hb = 0;
    const moe_cache::Mailbox* mailbox = nullptr;
    std::atomic<uint64_t> read_done_us{0};
    std::atomic<uint32_t> read_done_hb{0};
    std::atomic<bool> has_read_done{false};
    std::atomic<uint64_t> publish_call_us{0};
    std::atomic<uint32_t> publish_call_hb{0};
    std::atomic<bool> has_publish_call{false};
    std::atomic<uint64_t> copy_done_us{0};
    std::atomic<uint32_t> copy_done_hb{0};
    std::atomic<bool> completed{false};
  };
  struct Completion {
    enum Kind { kReadDone, kMigrateDone, kPoolReadDone, kCacheDone } kind;
    uint32_t external_buffer_id = 0;
    int slot = 0;
    int32_t expert = -1;
    uint64_t generation = 0;
    LiteRtStatus status = kLiteRtStatusOk;
    uint32_t request_seq = 0;
    // kMigrateDone: the bytes of the copy.
    uint64_t bytes = 0;
    // Victim-cache bookkeeping (unused / -1 when victims are disabled).
    int host_phys = -1;
    uint64_t host_gen = 0;
    int dev_phys = -1;
    bool is_victim_hit = false;
    std::function<void()> cache_done = {};  // Runs on the server.
  };

  struct MigrationTask {
    std::shared_ptr<GroupState> group;
    // Cache groups use the ready CAS, not a window generation. This callback
    // returns the read buffer to the server after the transfer event.
    std::function<void(LiteRtStatus)> cache_done;
    std::shared_ptr<CacheFillTiming> fill_timing;
    int slot = 0;
    int32_t expert = -1;
    uint64_t generation = 0;
    void* dst_device = nullptr;
    const void* src_host = nullptr;
    const void* src_mapped = nullptr;
    size_t bytes = 0;
    bool is_cache_push = false;
    moe_cache::View cache_view{};
    moe_cache::Fill cache_fill{};
    bool cache_bank = false;  // The fill is of a wave of a prefill batch.
    // When the task was queued (trace clock); 0 if the session is not traced.
    uint64_t enqueue_ns = 0;
    // The publication of the copy in the device ready table of the group, if
    // `publish`: word `slot` of `ready_table` becomes `ready_desired` if it
    // is `ready_expected`, that is if the device still wants the request
    // that the record was read for.
    bool publish = false;
    void* ready_table = nullptr;
    uint64_t ready_expected = 0;
    uint64_t ready_desired = 0;
    // Victim-cache bookkeeping (unused / -1 when victims are disabled).
    int host_phys = -1;
    uint64_t host_gen = 0;
    int dev_phys = -1;
    bool is_victim_hit = false;
  };

  struct InFlightMigration {
    std::shared_ptr<GroupState> group;
    std::function<void(LiteRtStatus)> cache_done;
    std::shared_ptr<CacheFillTiming> fill_timing;
    int slot = 0;
    int32_t expert = -1;
    uint64_t generation = 0;
    MoeStreamAsyncCopyHandle handle;
    size_t bytes = 0;
    // When the copy was started (trace clock); 0 if the session is not traced.
    uint64_t start_ns = 0;
    int host_phys = -1;
    uint64_t host_gen = 0;
    int dev_phys = -1;
    bool is_victim_hit = false;
  };

  MoeStreamSession(const MoeStreamSessionConfig& config,
                   const MoeStreamDebugOptions& debug,
                   std::string trace_output_path, SourceFactory source_factory,
                   std::shared_ptr<MoeStreamDeviceBackend> backend);

  Expected<void> StartThreads();
  void ServerLoop();
  void TransferLoop();
  void PushCompletion(Completion completion);
  // Starts the read of the record of `expert` into `dst`; `done` runs once
  // with its status, as with ExpertRecordSource::ReadRecordAsync(), which this
  // is when the session is not instrumented. An instrumented session reads on
  // its executor and follows the read (trace). `done` keeps `source` alive.
  // `read_bytes` is how much of the record to read (ReadRecordPrefixAsync()),
  // or 0 for all of it.
  void StartRecordRead(weight_loader::streaming::ExpertRecordSource* source,
                       uint32_t group, int slot, int32_t expert, void* dst,
                       uint32_t read_bytes,
                       std::function<void(LiteRtStatus)> done);
  // Writes the trace of the session to trace_output_path(). Called by Stop()
  // once no thread of the session runs.
  void WriteTrace();
  void MaybePromoteSlot(const std::shared_ptr<GroupState>& group, int slot);
  void CheckVictimInvariants(const GroupState& group);
  void ExecuteSlotActions(
      const std::shared_ptr<GroupState>& group,
      const std::vector<weight_loader::streaming::WindowSlotTable::Action>&
          actions);
  void HandleCompletion(const Completion& c,
                        std::unordered_map<uint32_t, std::shared_ptr<GroupState>>&
                            server_groups,
                        std::unordered_map<uint32_t,
                                           std::shared_ptr<PoolGroupState>>&
                            server_pool_groups);
  void ServePoolDoorbell(const std::shared_ptr<PoolGroupState>& pool,
                         uint32_t request_seq);
  bool LatchError(LiteRtStatus status, std::string message);
  uint64_t ElapsedUs() const;
  void NoteCacheFillSeen(const std::shared_ptr<CacheFillTiming>& timing);
  void RecordCacheFillDone(const CacheFillTiming& timing);
  static SlowestCacheFillTiming SnapshotCacheFillTiming(
      const CacheFillTiming& timing, uint64_t now_us);

  const std::chrono::steady_clock::time_point start_time_;
  const MoeStreamSessionConfig config_;
  const MoeStreamDebugOptions debug_;
  const std::string trace_output_path_;
  // The events of the session, if it is traced. Set before the threads of the
  // session start and not changed until they are joined.
  const std::unique_ptr<MoeStreamTraceRecorder> trace_;
  SourceFactory source_factory_;
  CacheSourceFactory cache_source_factory_;
  std::shared_ptr<MoeStreamDeviceBackend> backend_;

  std::unique_ptr<weight_loader::streaming::IoExecutor> io_executor_;

  std::atomic<bool> stop_called_{false};
  std::atomic<bool> stop_server_{false};
  std::atomic<bool> stop_transfer_{false};

  std::atomic<int32_t> watchdog_timeout_ms_{5000};
  std::atomic<int32_t> heartbeat_period_us_{1000};
  std::atomic<uint32_t> wait_timeout_ticks_{5000};
  std::atomic<uint32_t> stale_poll_limit_{1u << 24};
  std::atomic<bool> timing_dirty_{false};

  // Sticky session error (Invariant I9).
  mutable std::mutex error_mutex_;
  LiteRtStatus sticky_status_ = kLiteRtStatusOk;
  std::string sticky_message_;

  // Groups map (only touched by caller threads and Stop; never server/transfer).
  mutable std::mutex groups_mutex_;
  std::unordered_map<uint32_t, std::shared_ptr<GroupState>> groups_by_id_;
  std::unordered_map<uint32_t, std::shared_ptr<PoolGroupState>>
      pool_groups_by_id_;
  struct CacheRing;
  std::shared_ptr<CacheRing> cache_ring_;
  std::vector<CacheGroupHandle> cache_groups_;
  std::unordered_map<uint32_t, CacheGroupHandle> cache_groups_by_id_;
  uint64_t reserved_cache_host_bytes_ = 0;
  uint64_t cache_ring_bytes_ = 0;
  uint64_t allocated_host_ring_bytes_ = 0;
  uint64_t allocated_device_ring_bytes_ = 0;
  // Format-2 resident scale table allocations (reported in gauges, never
  // charged against host_staging_bytes / device_cache_bytes ring budgets).
  uint64_t allocated_host_scale_bytes_ = 0;
  uint64_t allocated_device_scale_bytes_ = 0;

  // Hand-off of newly attached groups to the server thread.
  std::mutex new_groups_mutex_;
  std::condition_variable attach_cv_;
  std::vector<std::shared_ptr<GroupState>> pending_new_groups_;
  std::vector<std::shared_ptr<PoolGroupState>> pending_new_pool_groups_;
  std::vector<CacheGroupHandle> pending_new_cache_groups_;
  std::atomic<bool> has_new_groups_{false};

  // Completions pushed by IoExecutor & transfer thread, drained by server.
  std::mutex completion_mutex_;
  std::vector<Completion> completion_queue_;
  std::atomic<bool> has_completions_{false};

  // Transfer thread work queue and calibration hand-off.
  std::mutex transfer_mutex_;
  std::condition_variable transfer_cv_;
  std::deque<MigrationTask> pending_migrations_;
  bool calibration_requested_ = false;
  std::shared_ptr<void> calibration_owner_;
  const void* calibration_heartbeat_dev_ = nullptr;
  volatile uint32_t* calibration_host_status_host_ = nullptr;
  volatile uint32_t* calibration_stale_limit_host_ = nullptr;
  bool transfer_init_done_ = false;
  LiteRtStatus transfer_init_status_ = kLiteRtStatusOk;
  std::string transfer_init_error_;
  std::condition_variable transfer_init_cv_;

  std::mutex calibration_mutex_;
  std::condition_variable calibration_cv_;
  bool calibration_done_ = false;
  std::atomic<bool> calibration_ran_{false};
  std::atomic<uint32_t> last_calibration_polls_{0};

  // Pause control for tests.
  std::mutex pause_mutex_;
  std::condition_variable pause_cv_;
  std::atomic<bool> paused_{false};

  // Session-wide atomic counters.
  std::atomic<uint64_t> prefetches_{0};
  std::atomic<uint64_t> h2d_copies_{0};
  std::atomic<uint64_t> h2d_bytes_{0};
  std::atomic<uint64_t> victim_vram_hits_{0};
  std::atomic<uint64_t> victim_host_hits_{0};
  std::atomic<uint64_t> hinted_doorbells_{0};
  std::atomic<uint64_t> errors_{0};
  std::atomic<bool> check_victim_invariants_{false};
  std::atomic<uint64_t> victim_invariant_violations_{0};

  // Cache-group fill milestone timing for diagnostics and tests.
  mutable std::mutex timing_mutex_;
  SlowestCacheFillTiming slowest_cache_fill_;
  SlowestCacheFillTiming latest_seq_cache_fill_;
  std::vector<std::weak_ptr<CacheFillTiming>> in_flight_cache_fills_;

  // Server thread id (captured on startup).
  std::mutex server_id_mutex_;
  std::condition_variable server_id_cv_;
  bool server_started_ = false;
  std::thread::id server_thread_id_;

  std::thread server_thread_;
  std::thread transfer_thread_;
};

// Resolves IoExecutor thread count for `requested` (0 = auto min(16, hw), or 2
// if `hw == 0`).
int ResolveMoeStreamIoThreadsForHardware(int32_t requested, unsigned int hw);

// Resolves the effective io_uring switch from `configured` and
// LITERT_NVIDIA_MOE_STREAM_USE_IO_URING.
bool ResolveMoeStreamUseIoUring(bool configured);

// Opens a windowed bank source, trying Linux io_uring direct I/O first when
// `use_io_uring` is true and falling back to OpenFileExpertRecordSource() only
// on kLiteRtStatusErrorUnsupported (real I/O or layout errors propagate).
Expected<std::unique_ptr<weight_loader::streaming::ExpertRecordSource>>
OpenWindowedExpertRecordSource(
    const weight_loader::WeightFileRange& range,
    const weight_loader::streaming::ExpertRecordLayout& layout,
    const weight_loader::streaming::FileSourceOptions& options,
    bool use_io_uring, uint32_t queue_depth = 128,
    bool* used_io_uring = nullptr, std::string* fallback_reason = nullptr);

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_SESSION_H_
