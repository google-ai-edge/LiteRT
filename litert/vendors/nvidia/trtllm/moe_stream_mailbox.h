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

// Mapped-pinned mailbox and device-memory shadow for streaming expert banks
// on NVIDIA TensorRT-RTX, shared by host code and CUDA kernels.
//
// Ownership of mailbox regions is strictly partitioned so host and device
// never write the same cache line:
//   [0, 64)       constants (written by host before the first launch)
//   [64, 128)     host-owned status/heartbeat/served_seq (device only reads)
//   [128, 192)    device-owned doorbell/status/stats (host only reads)
//   [192, 3264)   per-slot want_id (device), host_id (host), device_id (host)
//
// The entire mailbox is 3264 bytes and fits inside a single 4096-byte page.
//
// The mailbox is host memory: a load of it by a kernel crosses the bus. The
// device therefore never reads the words that it owns. It keeps what it last
// wrote to them in the shadow, which is device memory, and writes through:
// it updates the shadow word and stores the result to the mailbox.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_STREAM_MAILBOX_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_STREAM_MAILBOX_H_

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__cplusplus) && !defined(__CUDA_ARCH__)
#include <atomic>
#endif

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif

#if defined(__CUDACC__)
#define MOE_STREAM_HOST_DEVICE __host__ __device__
#else
#define MOE_STREAM_HOST_DEVICE
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LITERT_NVIDIA_MOE_STREAM_MAGIC 0x424D534Du
#define LITERT_NVIDIA_MOE_STREAM_LAYOUT 1u
#define LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS 256

// The codes of LiteRtNvidiaMoeStreamMailbox::changed_slot_hint, its low 9
// bits. A code in between, k + 1, says that slot k alone changed.
#define LITERT_NVIDIA_MOE_STREAM_HINT_CODE_BITS 9
#define LITERT_NVIDIA_MOE_STREAM_HINT_NONE 0u
#define LITERT_NVIDIA_MOE_STREAM_HINT_MANY 0x1FFu

#define LITERT_NVIDIA_MOE_POOL_MAGIC 0x424D504Du
#define LITERT_NVIDIA_MOE_POOL_LAYOUT 1u
#define LITERT_NVIDIA_MOE_POOL_MAX_IDS 1024

// Low byte of host_status / device_status words; 0 means ok.
enum LiteRtNvidiaMoeStreamError {
  kLiteRtNvidiaMoeStreamOk = 0,
  kLiteRtNvidiaMoeStreamIoError = 1,      // host: read failed or short read
  kLiteRtNvidiaMoeStreamBadRecord = 2,    // host: record failed validation
  kLiteRtNvidiaMoeStreamHostStopped = 3,  // host: session is shutting down
  kLiteRtNvidiaMoeStreamTimeout = 4,      // device: watchdog ticks expired
  kLiteRtNvidiaMoeStreamHostDead = 5,     // device: heartbeat stopped
  kLiteRtNvidiaMoeStreamHostFailed = 6,   // device: host_status set while waiting
  kLiteRtNvidiaMoeStreamProtocol = 7,     // device: bad magic / layout / id
};

// Plan values returned by MoeStreamAcquire and stored per slot.
enum LiteRtNvidiaMoeStreamPlan {
  kLiteRtNvidiaMoeStreamPlanDevice = 0,     // read from device ring
  kLiteRtNvidiaMoeStreamPlanHost = 1,       // read from pinned host ring
  kLiteRtNvidiaMoeStreamPlanDeferred = 2,   // not yet acquired (e.g. arriving slot)
  kLiteRtNvidiaMoeStreamPlanErrorBase = 16, // 16 + LiteRtNvidiaMoeStreamError
};

typedef struct LiteRtNvidiaMoeStreamMailbox {
  // [0, 64) constants: written by the host before the first launch.
  uint32_t magic;
  uint32_t layout;
  uint32_t num_slots;
  uint32_t record_stride;
  uint32_t wait_timeout_ticks;  // watchdog: heartbeat ticks one wait may last
  uint32_t stale_poll_limit;    // polls without heartbeat change before HostDead
  uint32_t reserved0[10];

  // [64, 128) host-owned: the device only reads.
  uint32_t heartbeat;    // +1 per heartbeat period while the server thread serves
  uint32_t host_status;  // sticky: error | (slot << 8)
  uint32_t served_seq;   // last request_seq whose loads were all started
  uint32_t reserved1[13];

  // [128, 192) device-owned: the host only reads.
  uint32_t request_seq;    // +1 per doorbell, after want_id[] is written
  uint32_t device_status;  // sticky first failure: error | (slot << 8)
  uint32_t device_step;    // model step of the last doorbell (diagnostics)
  uint32_t stat_doorbells;
  uint32_t stat_bypassed;
  uint32_t stat_stalls;
  uint32_t stat_stall_ticks;
  uint32_t stat_host_reads;
  // What the last doorbell changed, written before its request_seq:
  // (seq << 9) | code, with seq the low 23 bits of that request_seq and code
  // LITERT_NVIDIA_MOE_STREAM_HINT_NONE (nothing said: a host reads every
  // want_id), k + 1 (only want_id[k] changed) or
  // LITERT_NVIDIA_MOE_STREAM_HINT_MANY. A zeroed word says nothing.
  uint32_t changed_slot_hint;
  uint32_t reserved2[7];

  // [192, 3264) per slot: 3 * 256 * 4 bytes. Fits in one 4096-byte page.
  int32_t want_id[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];    // device-owned
  int32_t host_id[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];    // host-owned, -1 if none
  int32_t device_id[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];  // host-owned, -1 if none
} LiteRtNvidiaMoeStreamMailbox;  // sizeof == 3264

// Device-memory shadow of one group. One writer at a time: launches of a group
// are ordered, and inside a launch thread k owns entry k.
typedef struct LiteRtNvidiaMoeStreamShadow {
  uint32_t request_seq;                                // mirrors mailbox->request_seq
  // What the device last wrote to the words of the mailbox that it owns, so
  // that it never has to read them from host memory.
  uint32_t device_status;
  uint32_t stat_doorbells;
  uint32_t stat_bypassed;
  uint32_t stat_stalls;
  uint32_t stat_stall_ticks;
  uint32_t stat_host_reads;
  uint32_t reserved[9];
  int32_t want_id[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS]; // mirrors mailbox->want_id
  int32_t source[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];  // -1 unknown, 0 device, 1 host
} LiteRtNvidiaMoeStreamShadow;

// Mapped-pinned mailbox for dynamic storage-tier streaming of general
// `tfl.custom("moe")` layers (§7). Uses the same cache-line partitioning,
// heartbeat, status, and bounded wait protocol as LiteRtNvidiaMoeStreamMailbox:
//   [0, 64)       constants (written by host before the first launch)
//   [64, 128)     host-owned heartbeat/host_status/ack_seq (device only reads)
//   [128, 192)    device-owned doorbell/status/stats/count (host only reads)
//   [192, 4288)   device-owned ids[1024] listing every expert this launch will
//                 gather from the host pool (both present and missing)
typedef struct LiteRtNvidiaMoePoolMailbox {
  // [0, 64) constants: written by the host before the first launch.
  uint32_t magic;
  uint32_t layout;
  uint32_t num_experts;
  uint32_t pool_slots;
  uint32_t record_stride;
  uint32_t wait_timeout_ticks;
  uint32_t stale_poll_limit;
  uint32_t reserved0[9];

  // [64, 128) host-owned: the device only reads.
  uint32_t heartbeat;    // +1 per heartbeat period while server thread serves
  uint32_t host_status;  // sticky: error | (expert << 8)
  uint32_t ack_seq;      // equals request_seq once all listed ids are ready
  uint32_t reserved1[13];

  // [128, 192) device-owned: the host only reads.
  uint32_t request_seq;       // +1 per doorbell, after count and ids[] written
  uint32_t device_status;     // sticky first failure: error | (expert << 8)
  uint32_t stat_doorbells;
  uint32_t stat_bypassed;
  uint32_t stat_stalls;
  uint32_t stat_stall_ticks;
  uint32_t count;             // number of valid entries in ids[0..count)
  uint32_t reserved2[9];

  // [192, 4288) device-owned: experts the parked launch will gather from pool.
  int32_t ids[LITERT_NVIDIA_MOE_POOL_MAX_IDS];
} LiteRtNvidiaMoePoolMailbox;  // sizeof == 4288

#ifdef __cplusplus
}  // extern "C"
#endif

#ifdef __cplusplus
static_assert(LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS == 256,
              "NVIDIA streaming mailbox max slots must be 256");
static_assert(sizeof(LiteRtNvidiaMoeStreamMailbox) == 3264,
              "LiteRtNvidiaMoeStreamMailbox must be 3264 bytes");
static_assert(sizeof(LiteRtNvidiaMoeStreamMailbox) <= 4096,
              "LiteRtNvidiaMoeStreamMailbox must fit in one 4096-byte page");
static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, magic) == 0,
              "Constants region must start at offset 0");
static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, heartbeat) == 64,
              "Host-owned region must start at offset 64");
static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, request_seq) == 128,
              "Device-owned region must start at offset 128");
static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, changed_slot_hint) == 160,
              "changed_slot_hint must take the place of reserved2[0]");
static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, want_id) == 192,
              "want_id array must start at offset 192");
static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, host_id) == 192 + 256 * 4,
              "host_id array must start at offset 1216");
static_assert(offsetof(LiteRtNvidiaMoeStreamMailbox, device_id) ==
                  192 + 2 * 256 * 4,
              "device_id array must start at offset 2240");
static_assert(sizeof(LiteRtNvidiaMoeStreamShadow) == 64 + 2 * 256 * 4,
              "LiteRtNvidiaMoeStreamShadow size mismatch");
static_assert(offsetof(LiteRtNvidiaMoeStreamShadow, want_id) == 64,
              "Shadow want_id array must start at offset 64");
static_assert(LITERT_NVIDIA_MOE_POOL_MAX_IDS == 1024,
              "NVIDIA pool mailbox max ids must be 1024");
static_assert(sizeof(LiteRtNvidiaMoePoolMailbox) == 4288,
              "LiteRtNvidiaMoePoolMailbox must be 4288 bytes");
static_assert(offsetof(LiteRtNvidiaMoePoolMailbox, magic) == 0,
              "Pool constants region must start at offset 0");
static_assert(offsetof(LiteRtNvidiaMoePoolMailbox, heartbeat) == 64,
              "Pool host-owned region must start at offset 64");
static_assert(offsetof(LiteRtNvidiaMoePoolMailbox, host_status) == 68,
              "Pool host_status must sit immediately after heartbeat");
static_assert(offsetof(LiteRtNvidiaMoePoolMailbox, request_seq) == 128,
              "Pool device-owned region must start at offset 128");
static_assert(offsetof(LiteRtNvidiaMoePoolMailbox, ids) == 192,
              "Pool ids array must start at offset 192");
#endif

// --- Memory ordering primitives (device + host, Linux + Windows) ------------

MOE_STREAM_HOST_DEVICE static inline void MoeStreamFence(void) {
#if defined(__CUDA_ARCH__)
  __threadfence_system();
#elif defined(__cplusplus)
  std::atomic_thread_fence(std::memory_order_seq_cst);
#elif defined(_MSC_VER)
  volatile long barrier_tmp = 0;
  _InterlockedOr(&barrier_tmp, 0);
#else
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

#define MOE_STREAM_FENCE() MoeStreamFence()

MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamLoadRelaxedU32(
    const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__)
  return *p;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p))
      .load(std::memory_order_relaxed);
#elif defined(_MSC_VER)
  return (uint32_t)_InterlockedOr((volatile long*)p, 0);
#else
  return __atomic_load_n((uint32_t*)p, __ATOMIC_RELAXED);
#endif
}

MOE_STREAM_HOST_DEVICE static inline int32_t MoeStreamLoadRelaxedI32(
    const volatile int32_t* p) {
#if defined(__CUDA_ARCH__)
  return *p;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  return std::atomic_ref<int32_t>(*const_cast<int32_t*>(p))
      .load(std::memory_order_relaxed);
#elif defined(_MSC_VER)
  return (int32_t)_InterlockedOr((volatile long*)p, 0);
#else
  return __atomic_load_n((int32_t*)p, __ATOMIC_RELAXED);
#endif
}

MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamLoadAcquireU32(
    const volatile uint32_t* p) {
#if defined(__CUDA_ARCH__)
  const uint32_t v = *p;
  __threadfence_system();
  return v;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  return std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p))
      .load(std::memory_order_acquire);
#elif defined(_MSC_VER)
  return (uint32_t)_InterlockedOr((volatile long*)p, 0);
#else
  return __atomic_load_n((uint32_t*)p, __ATOMIC_ACQUIRE);
#endif
}

MOE_STREAM_HOST_DEVICE static inline int32_t MoeStreamLoadAcquireI32(
    const volatile int32_t* p) {
#if defined(__CUDA_ARCH__)
  const int32_t v = *p;
  __threadfence_system();
  return v;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  return std::atomic_ref<int32_t>(*const_cast<int32_t*>(p))
      .load(std::memory_order_acquire);
#elif defined(_MSC_VER)
  return (int32_t)_InterlockedOr((volatile long*)p, 0);
#else
  return __atomic_load_n((int32_t*)p, __ATOMIC_ACQUIRE);
#endif
}

MOE_STREAM_HOST_DEVICE static inline void MoeStreamStoreRelaxedU32(
    volatile uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
  *p = v;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p))
      .store(v, std::memory_order_relaxed);
#elif defined(_MSC_VER)
  _InterlockedExchange((volatile long*)p, (long)v);
#else
  __atomic_store_n((uint32_t*)p, v, __ATOMIC_RELAXED);
#endif
}

MOE_STREAM_HOST_DEVICE static inline void MoeStreamStoreRelaxedI32(
    volatile int32_t* p, int32_t v) {
#if defined(__CUDA_ARCH__)
  *p = v;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  std::atomic_ref<int32_t>(*const_cast<int32_t*>(p))
      .store(v, std::memory_order_relaxed);
#elif defined(_MSC_VER)
  _InterlockedExchange((volatile long*)p, (long)v);
#else
  __atomic_store_n((int32_t*)p, v, __ATOMIC_RELAXED);
#endif
}

MOE_STREAM_HOST_DEVICE static inline void MoeStreamStoreReleaseU32(
    volatile uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__)
  __threadfence_system();
  *p = v;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  std::atomic_ref<uint32_t>(*const_cast<uint32_t*>(p))
      .store(v, std::memory_order_release);
#elif defined(_MSC_VER)
  _InterlockedExchange((volatile long*)p, (long)v);
#else
  __atomic_store_n((uint32_t*)p, v, __ATOMIC_RELEASE);
#endif
}

MOE_STREAM_HOST_DEVICE static inline void MoeStreamStoreReleaseI32(
    volatile int32_t* p, int32_t v) {
#if defined(__CUDA_ARCH__)
  __threadfence_system();
  *p = v;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  std::atomic_ref<int32_t>(*const_cast<int32_t*>(p))
      .store(v, std::memory_order_release);
#elif defined(_MSC_VER)
  _InterlockedExchange((volatile long*)p, (long)v);
#else
  __atomic_store_n((int32_t*)p, v, __ATOMIC_RELEASE);
#endif
}

// --- Status word and initialization helpers ---------------------------------

MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamPackStatus(
    uint32_t error, uint32_t slot) {
  return (error & 0xffu) | ((slot & 0xffffffu) << 8);
}

MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamStatusError(
    uint32_t status) {
  return status & 0xffu;
}

MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamStatusSlot(
    uint32_t status) {
  return status >> 8;
}

MOE_STREAM_HOST_DEVICE static inline int MoeStreamPlanIsError(uint32_t plan) {
  return plan >= kLiteRtNvidiaMoeStreamPlanErrorBase;
}

MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamPlanError(
    uint32_t plan) {
  if (plan < kLiteRtNvidiaMoeStreamPlanErrorBase) {
    return kLiteRtNvidiaMoeStreamOk;
  }
  const uint32_t err = (plan - kLiteRtNvidiaMoeStreamPlanErrorBase) & 0xffu;
  return err != 0u ? err : kLiteRtNvidiaMoeStreamProtocol;
}

// Encodes a slot's acquire result (low 8 bits: code) and physical ring slot
// index (bits 31..8: phys) into one workspace plan word. Error codes are left
// bare so MoeStreamPlanCode(word) >= kLiteRtNvidiaMoeStreamPlanErrorBase.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamPackPlan(uint32_t code,
                                                                uint32_t phys) {
  if (code >= kLiteRtNvidiaMoeStreamPlanErrorBase) return code;
  return (code & 0xffu) | (phys << 8);
}

// Plan code (0 device, 1 host, 2 deferred, 16+ error) from a packed plan word.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamPlanCode(uint32_t plan) {
  return plan & 0xffu;
}

// Physical ring slot index from a packed non-error plan word.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamPlanPhys(uint32_t plan) {
  return plan >> 8;
}

static inline void MoeStreamInitMailbox(
    LiteRtNvidiaMoeStreamMailbox* mb, uint32_t num_slots,
    uint32_t record_stride, uint32_t wait_timeout_ticks,
    uint32_t stale_poll_limit, const int32_t* initial_want_ids) {
  memset(mb, 0, sizeof(*mb));
  mb->magic = LITERT_NVIDIA_MOE_STREAM_MAGIC;
  mb->layout = LITERT_NVIDIA_MOE_STREAM_LAYOUT;
  mb->num_slots = num_slots;
  mb->record_stride = record_stride;
  mb->wait_timeout_ticks = wait_timeout_ticks;
  mb->stale_poll_limit = stale_poll_limit;
  for (uint32_t k = 0; k < LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS; ++k) {
    mb->want_id[k] =
        (initial_want_ids != NULL && k < num_slots) ? initial_want_ids[k] : -1;
    mb->host_id[k] = -1;
    mb->device_id[k] = -1;
  }
}

static inline void MoeStreamInitShadow(LiteRtNvidiaMoeStreamShadow* sh,
                                       uint32_t num_slots,
                                       const int32_t* initial_want_ids,
                                       uint32_t initial_request_seq) {
  memset(sh, 0, sizeof(*sh));
  sh->request_seq = initial_request_seq;
  for (uint32_t k = 0; k < LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS; ++k) {
    sh->want_id[k] =
        (initial_want_ids != NULL && k < num_slots) ? initial_want_ids[k] : -1;
    sh->source[k] = -1;
  }
}

// --- Device ready table -----------------------------------------------------
//
// A table in device memory of one 64-bit word per slot of a group
// (LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS words), through which a kernel learns
// that the record it wants is on the device ring without a load of the
// mailbox, which is host memory. A word is
//
//   bits 63..32  epoch  the request_seq of the doorbell that announced what
//                       the slot wants now; 0 for the window that a group is
//                       attached with
//   bits 31..16  check  the low 16 bits of the wanted expert id
//   bits 15..0   phys1  0: the record is not on the device for this request.
//                       p + 1: it is complete in slot p of the device ring
//
// Two writers, each with one kind of write:
//   - the device, when the wanted id of a slot changes (MoeStreamPostSlot-
//     Ready()): the whole word becomes (epoch, id, 0). Whatever was ready for
//     the request before is not ready for this one.
//   - the host, when the copy of a record to the device ring is complete: a
//     compare-and-swap, on the stream of the copy and after it, of
//     (epoch, id, 0) to (epoch, id, p + 1) for the request that the copy was
//     made for. It succeeds only while the slot still wants that request, so
//     a copy that was overtaken by another request, torn or not, publishes
//     nothing, also when the other request is for the same expert.
// A reader loads the word once, and takes from it both that the record is
// ready and where it is.

// The word of (epoch, expert, phys1).
MOE_STREAM_HOST_DEVICE static inline uint64_t MoeStreamReadyPack(
    uint32_t epoch, int32_t expert, uint32_t phys1) {
  return ((uint64_t)epoch << 32) |
         ((uint64_t)((uint32_t)expert & 0xffffu) << 16) |
         (uint64_t)(phys1 & 0xffffu);
}

// phys1 of a word: 0 if nothing is ready, else the slot of the record + 1.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamReadyPhys1(
    uint64_t word) {
  return (uint32_t)(word & 0xffffu);
}

// Whether `word` says that the record of `want` is ready on the device.
MOE_STREAM_HOST_DEVICE static inline int MoeStreamReadyIsFor(uint64_t word,
                                                             int32_t want) {
  return MoeStreamReadyPhys1(word) != 0u &&
         (uint32_t)((word >> 16) & 0xffffu) == ((uint32_t)want & 0xffffu);
}

// One load of a word of the table.
MOE_STREAM_HOST_DEVICE static inline uint64_t MoeStreamReadyLoad(
    const volatile uint64_t* p) {
#if defined(__CUDA_ARCH__)
  // A volatile load is not served from a copy that the thread made before.
  return *p;
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  return std::atomic_ref<uint64_t>(*const_cast<uint64_t*>(p))
      .load(std::memory_order_acquire);
#elif defined(_MSC_VER)
  return (uint64_t)_InterlockedOr64((volatile __int64*)p, 0);
#else
  return __atomic_load_n((uint64_t*)p, __ATOMIC_ACQUIRE);
#endif
}

// Replaces a word of the table.
MOE_STREAM_HOST_DEVICE static inline void MoeStreamReadyExchange(
    uint64_t* p, uint64_t word) {
#if defined(__CUDA_ARCH__)
  atomicExch((unsigned long long*)p, (unsigned long long)word);
#elif defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  std::atomic_ref<uint64_t>(*p).exchange(word, std::memory_order_acq_rel);
#elif defined(_MSC_VER)
  _InterlockedExchange64((volatile __int64*)p, (__int64)word);
#else
  __atomic_exchange_n(p, word, __ATOMIC_ACQ_REL);
#endif
}

#if !defined(__CUDA_ARCH__)
// The publication of a copy, for a backend whose device memory is host
// memory: `desired` replaces `expected` if the word is `expected`. Returns
// whether it did. (A device does the same in a kernel on the stream of the
// copy.)
static inline int MoeStreamReadyCas(uint64_t* p, uint64_t expected,
                                    uint64_t desired) {
#if defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  return std::atomic_ref<uint64_t>(*p).compare_exchange_strong(
             expected, desired, std::memory_order_acq_rel)
             ? 1
             : 0;
#elif defined(_MSC_VER)
  return _InterlockedCompareExchange64((volatile __int64*)p, (__int64)desired,
                                       (__int64)expected) == (__int64)expected
             ? 1
             : 0;
#else
  return __atomic_compare_exchange_n(p, &expected, desired, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)
             ? 1
             : 0;
#endif
}
#endif  // !defined(__CUDA_ARCH__)

// --- Host ready table (host-RAM victim cache indirection) -------------------
//
// Pinned mapped table of one 64-bit word per logical slot, allocated only when
// host victim caching is enabled (M_host > 0):
//
//   word == 0  no host record is mapped for this logical slot
//   bits 63..32  expert  wanted expert id (int32_t bit-cast to uint32_t)
//   bits 31..0   phys1   physical host ring slot + 1
//
// Written by the server thread with a single 64-bit release store; read by the
// gate kernel with a single 64-bit load so readiness and physical slot index
// never tear apart.

MOE_STREAM_HOST_DEVICE static inline uint64_t MoeStreamHostReadyPack(
    int32_t expert, uint32_t phys1) {
  return ((uint64_t)(uint32_t)expert << 32) | (uint64_t)phys1;
}

MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamHostReadyPhys1(
    uint64_t word) {
  return (uint32_t)(word & 0xffffffffu);
}

MOE_STREAM_HOST_DEVICE static inline int MoeStreamHostReadyIsFor(uint64_t word,
                                                                 int32_t want) {
  return MoeStreamHostReadyPhys1(word) != 0u &&
         (int32_t)(uint32_t)(word >> 32) == want;
}

MOE_STREAM_HOST_DEVICE static inline uint64_t MoeStreamHostReadyLoad(
    const volatile uint64_t* p) {
  return MoeStreamReadyLoad(p);
}

#if !defined(__CUDA_ARCH__)
static inline void MoeStreamHostReadyStore(uint64_t* p, uint64_t word) {
#if defined(__cplusplus) && defined(__cpp_lib_atomic_ref) && \
    __cpp_lib_atomic_ref >= 201806L
  std::atomic_ref<uint64_t>(*p).store(word, std::memory_order_release);
#elif defined(_MSC_VER)
  _InterlockedExchange64((volatile __int64*)p, (__int64)word);
#else
  __atomic_store_n(p, word, __ATOMIC_RELEASE);
#endif
}

static inline void MoeStreamHostPublishHostReady(uint64_t* host_ready,
                                                 uint32_t slot, int32_t expert,
                                                 uint32_t phys) {
  if (host_ready == NULL || slot >= LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS) return;
  MoeStreamHostReadyStore(&host_ready[slot],
                          MoeStreamHostReadyPack(expert, phys + 1u));
}

static inline void MoeStreamHostClearHostReady(uint64_t* host_ready,
                                               uint32_t slot) {
  if (host_ready == NULL || slot >= LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS) return;
  MoeStreamHostReadyStore(&host_ready[slot], 0ull);
}
#endif  // !defined(__CUDA_ARCH__)

// A pause of a thread that polls: half a microsecond in which a device gives
// the processor of the thread to others and loads nothing. Nothing on a host
// and on a device that has no such instruction.
MOE_STREAM_HOST_DEVICE static inline void MoeStreamNanosleep(void) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("nanosleep.u32 %0;" ::"r"(500u));
#endif
}

// --- Device-side protocol (compiled for CUDA kernels and CPU tests) ---------

// Posts slot k of the window one row wants (thread k of the posting block).
// Returns 1 if the wanted id changed; only then is host memory written.
// `ready` is the device ready table of the group, or null if it has none:
// when the wanted id changes, the word of the slot is reset to the request of
// the doorbell that the caller rings next, before the host can learn of the
// change from the mailbox.
MOE_STREAM_HOST_DEVICE static inline int MoeStreamPostSlotReady(
    volatile LiteRtNvidiaMoeStreamMailbox* mb,
    LiteRtNvidiaMoeStreamShadow* sh, uint64_t* ready, uint32_t k, int32_t id) {
  if (sh == NULL || k >= LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS) return 0;
  if (sh->want_id[k] == id) return 0;
  sh->want_id[k] = id;
  sh->source[k] = -1;
  if (ready != NULL) {
    // The doorbell of this post publishes sh->request_seq + 1: no thread
    // writes the sequence number before every slot was posted.
    MoeStreamReadyExchange(&ready[k],
                           MoeStreamReadyPack(sh->request_seq + 1u, id, 0u));
  }
  if (mb != NULL) {
#if defined(__CUDA_ARCH__)
    mb->want_id[k] = id;
    __threadfence_system();
#else
    MoeStreamStoreReleaseI32(&mb->want_id[k], id);
#endif
  }
  return 1;
}

// MoeStreamPostSlotReady() of a group without a device ready table.
MOE_STREAM_HOST_DEVICE static inline int MoeStreamPostSlot(
    volatile LiteRtNvidiaMoeStreamMailbox* mb,
    LiteRtNvidiaMoeStreamShadow* sh, uint32_t k, int32_t id) {
  return MoeStreamPostSlotReady(mb, sh, NULL, k, id);
}

// The code of a doorbell that changed `changed_count` wanted ids, the last of
// them (or the only one) that of slot `changed_slot`.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamHintCode(
    uint32_t changed_count, uint32_t changed_slot) {
  if (changed_count == 0u) return LITERT_NVIDIA_MOE_STREAM_HINT_NONE;
  if (changed_count == 1u &&
      changed_slot < LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS) {
    return changed_slot + 1u;
  }
  return LITERT_NVIDIA_MOE_STREAM_HINT_MANY;
}

// The hint word of the doorbell that publishes `request_seq` with `code`.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamPackHint(
    uint32_t request_seq, uint32_t code) {
  return (request_seq << LITERT_NVIDIA_MOE_STREAM_HINT_CODE_BITS) |
         (code & LITERT_NVIDIA_MOE_STREAM_HINT_MANY);
}

// The one slot whose wanted id the doorbell of `request_seq` changed, if
// `hint` is the hint of that doorbell and says that it was one slot of a
// window of `num_slots`. -1 otherwise: the hint says nothing, says many, is
// that of another doorbell, or names no slot of the window. The reader then
// reads every wanted id, which is always right.
MOE_STREAM_HOST_DEVICE static inline int32_t MoeStreamHintedSlot(
    uint32_t hint, uint32_t request_seq, uint32_t num_slots) {
  const uint32_t code = hint & LITERT_NVIDIA_MOE_STREAM_HINT_MANY;
  if ((hint >> LITERT_NVIDIA_MOE_STREAM_HINT_CODE_BITS) !=
          (request_seq &
           (0xffffffffu >> LITERT_NVIDIA_MOE_STREAM_HINT_CODE_BITS)) ||
      code == LITERT_NVIDIA_MOE_STREAM_HINT_NONE ||
      code == LITERT_NVIDIA_MOE_STREAM_HINT_MANY || code > num_slots) {
    return -1;
  }
  return (int32_t)(code - 1u);
}

// Called once per row by one thread after every slot was posted (block
// barrier) and the results OR-ed into `changed`. Level-triggered and
// idempotent: the doorbell rings only if a wanted id changed. No waiting.
// `primary` is 1 for the first post of a row (it alone counts bypasses), 0 for
// a repeat. `hint_code` says what changed (MoeStreamHintCode()).
//
// Reads no host memory: the sequence number and the statistics come from the
// shadow. The order of the stores of a doorbell: the step and the hint, a
// fence, the request sequence number (the doorbell: the wanted ids and their
// fences came before, in MoeStreamPostSlot()), a fence, the statistic.
MOE_STREAM_HOST_DEVICE static inline void MoeStreamRingHinted(
    volatile LiteRtNvidiaMoeStreamMailbox* mb,
    LiteRtNvidiaMoeStreamShadow* sh, int changed, uint32_t step, int primary,
    uint32_t hint_code) {
  if (mb == NULL || sh == NULL) return;
  if (!changed) {
    if (primary) {
      sh->stat_bypassed += 1u;
      MoeStreamStoreRelaxedU32(&mb->stat_bypassed, sh->stat_bypassed);
    }
    return;
  }
  const uint32_t next_seq = sh->request_seq + 1u;
  sh->request_seq = next_seq;
  MoeStreamStoreRelaxedU32(&mb->device_step, step);
  MoeStreamStoreRelaxedU32(&mb->changed_slot_hint,
                           MoeStreamPackHint(next_seq, hint_code));
  MOE_STREAM_FENCE();
#if defined(__CUDA_ARCH__)
  // The fence above is the one of a release store.
  mb->request_seq = next_seq;
#else
  MoeStreamStoreReleaseU32(&mb->request_seq, next_seq);
#endif
  MOE_STREAM_FENCE();
  sh->stat_doorbells += 1u;
  MoeStreamStoreRelaxedU32(&mb->stat_doorbells, sh->stat_doorbells);
}

// MoeStreamRingHinted() of a caller that does not say what changed: the host
// reads every wanted id.
MOE_STREAM_HOST_DEVICE static inline void MoeStreamRing(
    volatile LiteRtNvidiaMoeStreamMailbox* mb,
    LiteRtNvidiaMoeStreamShadow* sh, int changed, uint32_t step, int primary) {
  MoeStreamRingHinted(mb, sh, changed, step, primary,
                      LITERT_NVIDIA_MOE_STREAM_HINT_NONE);
}

// Acquires slot k's record of `want` (thread k of the gate block):
//   0            device ring
//   1            host ring
//   16 + error   failure (LiteRtNvidiaMoeStreamError)
// A slot already confirmed on the device ring costs no host memory access.
// Otherwise waits until the record is published; the wait is bounded by
// device_status (read from the shadow), host_status, wait_timeout_ticks, and
// stale_poll_limit.
//
// `ready` is the device ready table of the group, or null if it has none.
// With it a record that is on the device ring is found by one load of device
// memory, before and without any load of the mailbox; a record that is not
// there yet is waited for as without the table, which is looked at again on
// every poll. `*phys` (if not null) is set to the slot of the ring that holds
// the record: k, unless the table names another.
// Extended acquire supporting both the device ready table (`ready`) and the
// host-RAM victim indirection table (`host_ready`, nullable). When `host_ready`
// is non-null, host-tier readiness and physical host slot index are read from
// `host_ready[k]` in one 64-bit load instead of `mb->host_id[k]`.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamAcquireEx(
    volatile LiteRtNvidiaMoeStreamMailbox* mb,
    LiteRtNvidiaMoeStreamShadow* sh, const volatile uint64_t* ready,
    const volatile uint64_t* host_ready, uint32_t k, int32_t want,
    uint32_t* stall_ticks, uint32_t* phys) {
  if (stall_ticks != NULL) *stall_ticks = 0u;
  if (phys != NULL) *phys = k;
  if (sh == NULL || k >= LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS || want < 0 ||
      sh->want_id[k] != want) {
    return kLiteRtNvidiaMoeStreamPlanErrorBase +
           kLiteRtNvidiaMoeStreamProtocol;
  }
  if (sh->source[k] == kLiteRtNvidiaMoeStreamPlanDevice) {
    if (ready != NULL && phys != NULL) {
      const uint64_t word = MoeStreamReadyLoad(&ready[k]);
      if (MoeStreamReadyPhys1(word) != 0u) {
        *phys = MoeStreamReadyPhys1(word) - 1u;
      }
    }
    return kLiteRtNvidiaMoeStreamPlanDevice;
  }
  // A failure that the device latched ends every acquisition of a record
  // that was not confirmed before: its status is in the shadow, so this
  // needs no mailbox, and it comes before the table.
  if (sh->device_status != 0u) {
    const uint32_t err = sh->device_status & 0xffu;
    return kLiteRtNvidiaMoeStreamPlanErrorBase +
           (err != 0u ? err : kLiteRtNvidiaMoeStreamProtocol);
  }
  if (ready != NULL) {
    // One load: that the record is ready and where it is come from the same
    // word.
    const uint64_t word = MoeStreamReadyLoad(&ready[k]);
    if (MoeStreamReadyIsFor(word, want)) {
#if defined(__CUDA_ARCH__)
      __threadfence();
#endif
      sh->source[k] = kLiteRtNvidiaMoeStreamPlanDevice;
      if (phys != NULL) *phys = MoeStreamReadyPhys1(word) - 1u;
      return kLiteRtNvidiaMoeStreamPlanDevice;
    }
  }
  if (mb == NULL) {
    return kLiteRtNvidiaMoeStreamPlanErrorBase +
           kLiteRtNvidiaMoeStreamProtocol;
  }
  const uint32_t magic = MoeStreamLoadRelaxedU32(&mb->magic);
  const uint32_t layout = MoeStreamLoadRelaxedU32(&mb->layout);
  const uint32_t num_slots = MoeStreamLoadRelaxedU32(&mb->num_slots);
  if (magic != LITERT_NVIDIA_MOE_STREAM_MAGIC ||
      layout != LITERT_NVIDIA_MOE_STREAM_LAYOUT || num_slots == 0u ||
      num_slots > LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS || k >= num_slots) {
    return kLiteRtNvidiaMoeStreamPlanErrorBase +
           kLiteRtNvidiaMoeStreamProtocol;
  }
  const uint32_t wait_timeout_ticks =
      MoeStreamLoadRelaxedU32(&mb->wait_timeout_ticks);
  const uint32_t stale_poll_limit =
      MoeStreamLoadRelaxedU32(&mb->stale_poll_limit);
#if defined(__CUDA_ARCH__)
  const uint32_t beat0 = mb->heartbeat;
#else
  const uint32_t beat0 = MoeStreamLoadAcquireU32(&mb->heartbeat);
#endif
  uint32_t last = beat0;
  uint32_t idle = 0u;
  uint32_t polls = 0u;
  for (;;) {
    // The status that the device latched: its own word, kept in the shadow.
    const uint32_t dev_status = sh->device_status;
    if (dev_status != 0u) {
      const uint32_t err = dev_status & 0xffu;
      return kLiteRtNvidiaMoeStreamPlanErrorBase +
             (err != 0u ? err : kLiteRtNvidiaMoeStreamProtocol);
    }
#if defined(__CUDA_ARCH__)
    const uint32_t host_status = mb->host_status;
#else
    const uint32_t host_status = MoeStreamLoadAcquireU32(&mb->host_status);
#endif
    if (host_status != 0u) {
      return kLiteRtNvidiaMoeStreamPlanErrorBase +
             kLiteRtNvidiaMoeStreamHostFailed;
    }
    // The table again on every poll after the first, which follows the look
    // above: device memory before host memory.
    if (ready != NULL && polls != 0u) {
      const uint64_t word = MoeStreamReadyLoad(&ready[k]);
      if (MoeStreamReadyIsFor(word, want)) {
#if defined(__CUDA_ARCH__)
        __threadfence();
#endif
        sh->source[k] = kLiteRtNvidiaMoeStreamPlanDevice;
        if (phys != NULL) *phys = MoeStreamReadyPhys1(word) - 1u;
        if (stall_ticks != NULL) *stall_ticks = 1u + (last - beat0);
        return kLiteRtNvidiaMoeStreamPlanDevice;
      }
    }
    // Check device ring first, then host ring. Acquire ordering on hit ensures
    // subsequent reads of the ring bytes observe the completed write.
#if defined(__CUDA_ARCH__)
    if (mb->device_id[k] == want) {
      __threadfence_system();
      sh->source[k] = kLiteRtNvidiaMoeStreamPlanDevice;
      if (stall_ticks != NULL) {
        *stall_ticks = polls != 0u ? (1u + (last - beat0)) : 0u;
      }
      return kLiteRtNvidiaMoeStreamPlanDevice;
    }
    if (host_ready != NULL) {
      const uint64_t hw = MoeStreamHostReadyLoad(&host_ready[k]);
      if (MoeStreamHostReadyIsFor(hw, want)) {
        __threadfence_system();
        sh->source[k] = kLiteRtNvidiaMoeStreamPlanHost;
        if (phys != NULL) *phys = MoeStreamHostReadyPhys1(hw) - 1u;
        if (stall_ticks != NULL) {
          *stall_ticks = polls != 0u ? (1u + (last - beat0)) : 0u;
        }
        return kLiteRtNvidiaMoeStreamPlanHost;
      }
    } else if (mb->host_id[k] == want) {
      __threadfence_system();
      sh->source[k] = kLiteRtNvidiaMoeStreamPlanHost;
      if (stall_ticks != NULL) {
        *stall_ticks = polls != 0u ? (1u + (last - beat0)) : 0u;
      }
      return kLiteRtNvidiaMoeStreamPlanHost;
    }
#else
    if (MoeStreamLoadAcquireI32(&mb->device_id[k]) == want) {
      sh->source[k] = kLiteRtNvidiaMoeStreamPlanDevice;
      if (stall_ticks != NULL) {
        *stall_ticks = polls != 0u ? (1u + (last - beat0)) : 0u;
      }
      return kLiteRtNvidiaMoeStreamPlanDevice;
    }
    if (host_ready != NULL) {
      const uint64_t hw = MoeStreamHostReadyLoad(&host_ready[k]);
      if (MoeStreamHostReadyIsFor(hw, want)) {
        sh->source[k] = kLiteRtNvidiaMoeStreamPlanHost;
        if (phys != NULL) *phys = MoeStreamHostReadyPhys1(hw) - 1u;
        if (stall_ticks != NULL) {
          *stall_ticks = polls != 0u ? (1u + (last - beat0)) : 0u;
        }
        return kLiteRtNvidiaMoeStreamPlanHost;
      }
    } else if (MoeStreamLoadAcquireI32(&mb->host_id[k]) == want) {
      sh->source[k] = kLiteRtNvidiaMoeStreamPlanHost;
      if (stall_ticks != NULL) {
        *stall_ticks = polls != 0u ? (1u + (last - beat0)) : 0u;
      }
      return kLiteRtNvidiaMoeStreamPlanHost;
    }
#endif
    ++polls;
#if defined(__CUDA_ARCH__)
    const uint32_t beat = mb->heartbeat;
#else
    const uint32_t beat = MoeStreamLoadAcquireU32(&mb->heartbeat);
#endif
    if (beat != last) {
      last = beat;
      idle = 0u;
      if ((beat - beat0) >= wait_timeout_ticks) {
        return kLiteRtNvidiaMoeStreamPlanErrorBase +
               kLiteRtNvidiaMoeStreamTimeout;
      }
    } else if (++idle >= stale_poll_limit) {
      return kLiteRtNvidiaMoeStreamPlanErrorBase +
             kLiteRtNvidiaMoeStreamHostDead;
    }
    // Not published yet: give way before the next poll. The calibration of
    // stale_poll_limit counts polls that pause as these do.
    MoeStreamNanosleep();
  }
}

// MoeStreamAcquireEx() of a group without a host ready table.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamAcquireReady(
    volatile LiteRtNvidiaMoeStreamMailbox* mb,
    LiteRtNvidiaMoeStreamShadow* sh, const volatile uint64_t* ready,
    uint32_t k, int32_t want, uint32_t* stall_ticks, uint32_t* phys) {
  return MoeStreamAcquireEx(mb, sh, ready, NULL, k, want, stall_ticks, phys);
}

// MoeStreamAcquireReady() of a group without a device ready table, for a
// caller that takes the record from the slot of its own index.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamAcquire(
    volatile LiteRtNvidiaMoeStreamMailbox* mb,
    LiteRtNvidiaMoeStreamShadow* sh, uint32_t k, int32_t want,
    uint32_t* stall_ticks) {
  return MoeStreamAcquireEx(mb, sh, NULL, NULL, k, want, stall_ticks, NULL);
}

// The status that the device latched for the group, 0 if none: from the
// shadow, without a load of host memory. `mb` is read only by a caller that
// has no shadow.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoeStreamDeviceStatus(
    const volatile LiteRtNvidiaMoeStreamMailbox* mb,
    const LiteRtNvidiaMoeStreamShadow* sh) {
  if (sh != NULL) return sh->device_status;
  return mb != NULL ? MoeStreamLoadRelaxedU32(&mb->device_status) : 0u;
}

// Latches `error` of `slot` as the status of the device, if none is latched:
// device_status = error | (slot << 8), then a fence.
MOE_STREAM_HOST_DEVICE static inline void MoeStreamLatchDeviceStatus(
    volatile LiteRtNvidiaMoeStreamMailbox* mb, LiteRtNvidiaMoeStreamShadow* sh,
    uint32_t error, uint32_t slot) {
  if (MoeStreamDeviceStatus(mb, sh) != 0u) return;
  const uint32_t status = MoeStreamPackStatus(error, slot);
  if (sh != NULL) sh->device_status = status;
  MoeStreamStoreReleaseU32(&mb->device_status, status);
  MOE_STREAM_FENCE();
}

// Adds to one statistic of the mailbox. With a shadow the sum is made there
// and stored to the mailbox; without one the mailbox word is read.
MOE_STREAM_HOST_DEVICE static inline void MoeStreamAddStat(
    volatile uint32_t* mailbox_word, uint32_t* shadow_word, uint32_t add) {
  if (shadow_word != NULL) {
    *shadow_word += add;
    MoeStreamStoreRelaxedU32(mailbox_word, *shadow_word);
  } else {
    MoeStreamStoreRelaxedU32(mailbox_word,
                             MoeStreamLoadRelaxedU32(mailbox_word) + add);
  }
}

// Commits a single slot acquisition result (used by the arriving-slot gate).
// With the shadow of the group no word of the mailbox is read.
MOE_STREAM_HOST_DEVICE static inline void MoeStreamCommitSlotShadowed(
    volatile LiteRtNvidiaMoeStreamMailbox* mb, LiteRtNvidiaMoeStreamShadow* sh,
    uint32_t slot, uint32_t plan, uint32_t stall_ticks) {
  if (mb == NULL) return;
  if (plan >= kLiteRtNvidiaMoeStreamPlanErrorBase) {
    MoeStreamLatchDeviceStatus(mb, sh, MoeStreamPlanError(plan), slot);
    return;
  }
  if (plan == kLiteRtNvidiaMoeStreamPlanHost) {
    MoeStreamAddStat(&mb->stat_host_reads,
                     sh != NULL ? &sh->stat_host_reads : NULL, 1u);
  }
  if ((plan == kLiteRtNvidiaMoeStreamPlanDevice ||
       plan == kLiteRtNvidiaMoeStreamPlanHost) &&
      stall_ticks != 0u) {
    MoeStreamAddStat(&mb->stat_stalls, sh != NULL ? &sh->stat_stalls : NULL,
                     1u);
    MoeStreamAddStat(&mb->stat_stall_ticks,
                     sh != NULL ? &sh->stat_stall_ticks : NULL, stall_ticks);
  }
}

// Once per gate launch by one thread, after the block barrier: latches the
// lowest failing slot (device_status = error | (slot << 8), if still 0, then a
// fence) and adds the launch's stalls, stall ticks and host-ring reads to the
// mailbox statistics. Statistics have a single writer. With the shadow of the
// group no word of the mailbox is read.
MOE_STREAM_HOST_DEVICE static inline void MoeStreamCommitShadowed(
    volatile LiteRtNvidiaMoeStreamMailbox* mb, LiteRtNvidiaMoeStreamShadow* sh,
    const uint32_t* plan, const uint32_t* stall_ticks, uint32_t num_slots) {
  if (mb == NULL || plan == NULL) return;
  const uint32_t limit = num_slots <= LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS
                             ? num_slots
                             : LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS;
  uint32_t first_fail_slot = 0u;
  uint32_t first_fail_err = 0u;
  uint32_t stalls = 0u;
  uint32_t total_stall_ticks = 0u;
  uint32_t host_reads = 0u;
  for (uint32_t k = 0; k < limit; ++k) {
    const uint32_t p = plan[k];
    if (p >= kLiteRtNvidiaMoeStreamPlanErrorBase) {
      if (first_fail_err == 0u) {
        first_fail_err = MoeStreamPlanError(p);
        first_fail_slot = k;
      }
      continue;
    }
    if (p == kLiteRtNvidiaMoeStreamPlanHost) {
      ++host_reads;
    }
    if ((p == kLiteRtNvidiaMoeStreamPlanDevice ||
         p == kLiteRtNvidiaMoeStreamPlanHost) &&
        stall_ticks != NULL && stall_ticks[k] != 0u) {
      ++stalls;
      total_stall_ticks += stall_ticks[k];
    }
  }
  if (first_fail_err != 0u) {
    MoeStreamLatchDeviceStatus(mb, sh, first_fail_err, first_fail_slot);
  }
  if (stalls != 0u) {
    MoeStreamAddStat(&mb->stat_stalls, sh != NULL ? &sh->stat_stalls : NULL,
                     stalls);
    MoeStreamAddStat(&mb->stat_stall_ticks,
                     sh != NULL ? &sh->stat_stall_ticks : NULL,
                     total_stall_ticks);
  }
  if (host_reads != 0u) {
    MoeStreamAddStat(&mb->stat_host_reads,
                     sh != NULL ? &sh->stat_host_reads : NULL, host_reads);
  }
}

// --- Host-side acquire/release helpers (server thread & dispatch) -----------

static inline uint32_t MoeStreamHostLoadRequestSeq(
    const LiteRtNvidiaMoeStreamMailbox* mb) {
  return MoeStreamLoadAcquireU32(&mb->request_seq);
}

static inline int32_t MoeStreamHostLoadWantId(
    const LiteRtNvidiaMoeStreamMailbox* mb, uint32_t k) {
  return MoeStreamLoadAcquireI32(&mb->want_id[k]);
}

static inline uint32_t MoeStreamHostLoadDeviceStatus(
    const LiteRtNvidiaMoeStreamMailbox* mb) {
  return MoeStreamLoadAcquireU32(&mb->device_status);
}

static inline uint32_t MoeStreamHostLoadHostStatus(
    const LiteRtNvidiaMoeStreamMailbox* mb) {
  return MoeStreamLoadAcquireU32(&mb->host_status);
}

static inline uint32_t MoeStreamHostIncrementHeartbeat(
    LiteRtNvidiaMoeStreamMailbox* mb) {
  const uint32_t next = MoeStreamLoadRelaxedU32(&mb->heartbeat) + 1u;
  MoeStreamStoreReleaseU32(&mb->heartbeat, next);
  return next;
}

static inline void MoeStreamHostSetHostStatus(LiteRtNvidiaMoeStreamMailbox* mb,
                                              uint32_t error, uint32_t slot) {
  if (mb == NULL || error == kLiteRtNvidiaMoeStreamOk) return;
  if (MoeStreamLoadRelaxedU32(&mb->host_status) == 0u) {
    MoeStreamStoreReleaseU32(&mb->host_status,
                             MoeStreamPackStatus(error, slot));
    MOE_STREAM_FENCE();
  }
}

// Invariant I5: invalidate host_id and device_id before overwriting ring bytes.
static inline void MoeStreamHostInvalidateSlot(LiteRtNvidiaMoeStreamMailbox* mb,
                                               uint32_t k) {
  MoeStreamStoreReleaseI32(&mb->device_id[k], -1);
  MoeStreamStoreReleaseI32(&mb->host_id[k], -1);
  MOE_STREAM_FENCE();
}

// Invariant I5: publish host_id after the last byte of the host slot is written.
static inline void MoeStreamHostPublishHostSlot(
    LiteRtNvidiaMoeStreamMailbox* mb, uint32_t k, int32_t expert) {
  MoeStreamStoreReleaseI32(&mb->host_id[k], expert);
}

// Invariant I5: publish device_id after H2D migration completes.
static inline void MoeStreamHostPublishDeviceSlot(
    LiteRtNvidiaMoeStreamMailbox* mb, uint32_t k, int32_t expert) {
  MoeStreamStoreReleaseI32(&mb->device_id[k], expert);
}

static inline void MoeStreamHostStoreServedSeq(LiteRtNvidiaMoeStreamMailbox* mb,
                                               uint32_t seq) {
  MoeStreamStoreReleaseU32(&mb->served_seq, seq);
}

static inline void MoeStreamHostUpdateTiming(LiteRtNvidiaMoeStreamMailbox* mb,
                                             uint32_t wait_timeout_ticks,
                                             uint32_t stale_poll_limit) {
  MoeStreamStoreReleaseU32(&mb->wait_timeout_ticks, wait_timeout_ticks);
  MoeStreamStoreReleaseU32(&mb->stale_poll_limit, stale_poll_limit);
}

// --- Dynamic pool mailbox protocol (§7, host + device) ----------------------

static inline void MoePoolInitMailbox(LiteRtNvidiaMoePoolMailbox* mb,
                                      uint32_t num_experts, uint32_t pool_slots,
                                      uint32_t record_stride,
                                      uint32_t wait_timeout_ticks,
                                      uint32_t stale_poll_limit) {
  memset(mb, 0, sizeof(*mb));
  mb->magic = LITERT_NVIDIA_MOE_POOL_MAGIC;
  mb->layout = LITERT_NVIDIA_MOE_POOL_LAYOUT;
  mb->num_experts = num_experts;
  mb->pool_slots = pool_slots;
  mb->record_stride = record_stride;
  mb->wait_timeout_ticks = wait_timeout_ticks;
  mb->stale_poll_limit = stale_poll_limit;
  for (uint32_t i = 0; i < LITERT_NVIDIA_MOE_POOL_MAX_IDS; ++i) {
    mb->ids[i] = -1;
  }
}

MOE_STREAM_HOST_DEVICE static inline int32_t MoePoolLoadSlot(
    const volatile int32_t* pool_slot, int32_t expert) {
  if (pool_slot == NULL || expert < 0) return -1;
  return MoeStreamLoadAcquireI32(&pool_slot[expert]);
}

static inline void MoePoolHostStoreSlot(int32_t* pool_slot, int32_t expert,
                                        int32_t slot) {
  if (pool_slot == NULL || expert < 0) return;
  MoeStreamStoreReleaseI32(&pool_slot[expert], slot);
}

MOE_STREAM_HOST_DEVICE static inline void MoePoolRecordBypass(
    volatile LiteRtNvidiaMoePoolMailbox* mb) {
  if (mb == NULL) return;
  MoeStreamStoreRelaxedU32(&mb->stat_bypassed,
                           MoeStreamLoadRelaxedU32(&mb->stat_bypassed) + 1u);
}

MOE_STREAM_HOST_DEVICE static inline void MoePoolLatchDeviceError(
    volatile LiteRtNvidiaMoePoolMailbox* mb, uint32_t error, uint32_t expert) {
  if (mb == NULL || error == kLiteRtNvidiaMoeStreamOk) return;
  if (MoeStreamLoadRelaxedU32(&mb->device_status) == 0u) {
    MoeStreamStoreReleaseU32(&mb->device_status,
                             MoeStreamPackStatus(error, expert));
    MOE_STREAM_FENCE();
  }
}

// Rings the pool mailbox with `ids[0..count)` (every expert the launch will
// gather from the pool, both already resident and missing) and waits for
// `ack_seq == request_seq` with the three-way bounded wait of §6.3.
// Returns kLiteRtNvidiaMoeStreamOk on success, or a LiteRtNvidiaMoeStreamError
// code (and latches device_status) on failure.
MOE_STREAM_HOST_DEVICE static inline uint32_t MoePoolRingAndWait(
    volatile LiteRtNvidiaMoePoolMailbox* mb, const int32_t* ids,
    uint32_t count) {
  if (mb == NULL) return kLiteRtNvidiaMoeStreamProtocol;
  const uint32_t magic = MoeStreamLoadRelaxedU32(&mb->magic);
  const uint32_t layout = MoeStreamLoadRelaxedU32(&mb->layout);
  const uint32_t num_experts = MoeStreamLoadRelaxedU32(&mb->num_experts);
  const uint32_t pool_slots = MoeStreamLoadRelaxedU32(&mb->pool_slots);
  if (magic != LITERT_NVIDIA_MOE_POOL_MAGIC ||
      layout != LITERT_NVIDIA_MOE_POOL_LAYOUT || num_experts == 0u ||
      num_experts > LITERT_NVIDIA_MOE_POOL_MAX_IDS || pool_slots == 0u ||
      pool_slots > num_experts || count == 0u || count > pool_slots ||
      count > LITERT_NVIDIA_MOE_POOL_MAX_IDS || ids == NULL) {
    MoePoolLatchDeviceError(mb, kLiteRtNvidiaMoeStreamProtocol, 0u);
    return kLiteRtNvidiaMoeStreamProtocol;
  }
  const uint32_t dev_status0 = MoeStreamLoadAcquireU32(&mb->device_status);
  if (dev_status0 != 0u) {
    const uint32_t err = MoeStreamStatusError(dev_status0);
    return err != 0u ? err : kLiteRtNvidiaMoeStreamProtocol;
  }
  const uint32_t host_status0 = MoeStreamLoadAcquireU32(&mb->host_status);
  if (host_status0 != 0u) {
    MoePoolLatchDeviceError(mb, kLiteRtNvidiaMoeStreamHostFailed,
                            MoeStreamStatusSlot(host_status0));
    return kLiteRtNvidiaMoeStreamHostFailed;
  }
  for (uint32_t i = 0; i < count; ++i) {
    const int32_t id = ids[i];
    if (id < 0 || (uint32_t)id >= num_experts) {
      MoePoolLatchDeviceError(mb, kLiteRtNvidiaMoeStreamProtocol,
                              id < 0 ? 0u : (uint32_t)id);
      return kLiteRtNvidiaMoeStreamProtocol;
    }
    MoeStreamStoreRelaxedI32(&mb->ids[i], id);
  }
  MoeStreamStoreRelaxedU32(&mb->count, count);
  MOE_STREAM_FENCE();
  const uint32_t next_seq = MoeStreamLoadRelaxedU32(&mb->request_seq) + 1u;
  MoeStreamStoreReleaseU32(&mb->request_seq, next_seq);
  MOE_STREAM_FENCE();
  MoeStreamStoreRelaxedU32(&mb->stat_doorbells,
                           MoeStreamLoadRelaxedU32(&mb->stat_doorbells) + 1u);

  const uint32_t wait_timeout_ticks =
      MoeStreamLoadRelaxedU32(&mb->wait_timeout_ticks);
  const uint32_t stale_poll_limit =
      MoeStreamLoadRelaxedU32(&mb->stale_poll_limit);
#if defined(__CUDA_ARCH__)
  const uint32_t beat0 = mb->heartbeat;
#else
  const uint32_t beat0 = MoeStreamLoadAcquireU32(&mb->heartbeat);
#endif
  uint32_t last = beat0;
  uint32_t idle = 0u;
  uint32_t polls = 0u;
  for (;;) {
#if defined(__CUDA_ARCH__)
    const uint32_t dev_status = mb->device_status;
#else
    const uint32_t dev_status = MoeStreamLoadAcquireU32(&mb->device_status);
#endif
    if (dev_status != 0u) {
      const uint32_t err = MoeStreamStatusError(dev_status);
      return err != 0u ? err : kLiteRtNvidiaMoeStreamProtocol;
    }
#if defined(__CUDA_ARCH__)
    const uint32_t host_status = mb->host_status;
#else
    const uint32_t host_status = MoeStreamLoadAcquireU32(&mb->host_status);
#endif
    if (host_status != 0u) {
      MoePoolLatchDeviceError(mb, kLiteRtNvidiaMoeStreamHostFailed,
                              MoeStreamStatusSlot(host_status));
      return kLiteRtNvidiaMoeStreamHostFailed;
    }
#if defined(__CUDA_ARCH__)
    if (mb->ack_seq == next_seq) {
      __threadfence_system();
      const uint32_t post_host_status = mb->host_status;
      if (post_host_status != 0u) {
        MoePoolLatchDeviceError(mb, kLiteRtNvidiaMoeStreamHostFailed,
                                MoeStreamStatusSlot(post_host_status));
        return kLiteRtNvidiaMoeStreamHostFailed;
      }
      if (polls != 0u) {
        MoeStreamStoreRelaxedU32(&mb->stat_stalls,
                                 MoeStreamLoadRelaxedU32(&mb->stat_stalls) +
                                     1u);
        MoeStreamStoreRelaxedU32(
            &mb->stat_stall_ticks,
            MoeStreamLoadRelaxedU32(&mb->stat_stall_ticks) + 1u +
                (last - beat0));
      }
      return kLiteRtNvidiaMoeStreamOk;
    }
#else
    if (MoeStreamLoadAcquireU32(&mb->ack_seq) == next_seq) {
      const uint32_t post_host_status =
          MoeStreamLoadAcquireU32(&mb->host_status);
      if (post_host_status != 0u) {
        MoePoolLatchDeviceError(mb, kLiteRtNvidiaMoeStreamHostFailed,
                                MoeStreamStatusSlot(post_host_status));
        return kLiteRtNvidiaMoeStreamHostFailed;
      }
      if (polls != 0u) {
        MoeStreamStoreRelaxedU32(&mb->stat_stalls,
                                 MoeStreamLoadRelaxedU32(&mb->stat_stalls) +
                                     1u);
        MoeStreamStoreRelaxedU32(
            &mb->stat_stall_ticks,
            MoeStreamLoadRelaxedU32(&mb->stat_stall_ticks) + 1u +
                (last - beat0));
      }
      return kLiteRtNvidiaMoeStreamOk;
    }
#endif
    ++polls;
#if defined(__CUDA_ARCH__)
    const uint32_t beat = mb->heartbeat;
#else
    const uint32_t beat = MoeStreamLoadAcquireU32(&mb->heartbeat);
#endif
    if (beat != last) {
      last = beat;
      idle = 0u;
      if ((beat - beat0) >= wait_timeout_ticks) {
        MoePoolLatchDeviceError(mb, kLiteRtNvidiaMoeStreamTimeout,
                                (uint32_t)ids[0]);
        return kLiteRtNvidiaMoeStreamTimeout;
      }
    } else if (++idle >= stale_poll_limit) {
      MoePoolLatchDeviceError(mb, kLiteRtNvidiaMoeStreamHostDead,
                              (uint32_t)ids[0]);
      return kLiteRtNvidiaMoeStreamHostDead;
    }
    // Not acknowledged yet: give way before the next poll, as
    // MoeStreamAcquireReady() does.
    MoeStreamNanosleep();
  }
}

static inline uint32_t MoePoolHostLoadRequestSeq(
    const LiteRtNvidiaMoePoolMailbox* mb) {
  return MoeStreamLoadAcquireU32(&mb->request_seq);
}

static inline uint32_t MoePoolHostLoadCount(
    const LiteRtNvidiaMoePoolMailbox* mb) {
  return MoeStreamLoadAcquireU32(&mb->count);
}

static inline int32_t MoePoolHostLoadId(const LiteRtNvidiaMoePoolMailbox* mb,
                                        uint32_t i) {
  return MoeStreamLoadAcquireI32(&mb->ids[i]);
}

static inline uint32_t MoePoolHostLoadDeviceStatus(
    const LiteRtNvidiaMoePoolMailbox* mb) {
  return MoeStreamLoadAcquireU32(&mb->device_status);
}

static inline uint32_t MoePoolHostLoadHostStatus(
    const LiteRtNvidiaMoePoolMailbox* mb) {
  return MoeStreamLoadAcquireU32(&mb->host_status);
}

static inline uint32_t MoePoolHostIncrementHeartbeat(
    LiteRtNvidiaMoePoolMailbox* mb) {
  const uint32_t next = MoeStreamLoadRelaxedU32(&mb->heartbeat) + 1u;
  MoeStreamStoreReleaseU32(&mb->heartbeat, next);
  return next;
}

static inline void MoePoolHostSetHostStatus(LiteRtNvidiaMoePoolMailbox* mb,
                                            uint32_t error, uint32_t expert) {
  if (mb == NULL || error == kLiteRtNvidiaMoeStreamOk) return;
  if (MoeStreamLoadRelaxedU32(&mb->host_status) == 0u) {
    MoeStreamStoreReleaseU32(&mb->host_status,
                             MoeStreamPackStatus(error, expert));
    MOE_STREAM_FENCE();
  }
}

static inline void MoePoolHostStoreAckSeq(LiteRtNvidiaMoePoolMailbox* mb,
                                          uint32_t seq) {
  MoeStreamStoreReleaseU32(&mb->ack_seq, seq);
}

static inline void MoePoolHostUpdateTiming(LiteRtNvidiaMoePoolMailbox* mb,
                                           uint32_t wait_timeout_ticks,
                                           uint32_t stale_poll_limit) {
  MoeStreamStoreReleaseU32(&mb->wait_timeout_ticks, wait_timeout_ticks);
  MoeStreamStoreReleaseU32(&mb->stale_poll_limit, stale_poll_limit);
}

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_STREAM_MAILBOX_H_
