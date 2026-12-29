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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_LAYOUT_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_LAYOUT_H_

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__CUDA__)
#define LITERT_MOE_CACHE_HD __host__ __device__
#else
#define LITERT_MOE_CACHE_HD
#endif

namespace litert::nvidia::moe_cache {

constexpr int kClasses = 8;
constexpr int kDecaySize = 8192;
constexpr int kMaxFills = 1024;
constexpr int kMaxKeys = 1 << 24;
constexpr int kCacheRows = 8;
// CTAs that FillKernel stripes each inline fill across.
constexpr int kDefaultFillCtas = 16;
constexpr int kMaxFillCtas = 64;

// A copy publishes only if the slot still holds its (sequence, key) pair.
// The sequence is per fill, not per doorbell or token.
enum State : uint8_t { kEmpty = 0, kPending = 1, kReady = 2 };

LITERT_MOE_CACHE_HD constexpr uint64_t ReadyWord(uint32_t seq, int key,
                                                State state) {
  return (uint64_t{seq} << 32) | (static_cast<uint64_t>(key) << 8) | state;
}
LITERT_MOE_CACHE_HD constexpr int Key(uint64_t word) {
  return (word >> 8) & 0xffffff;
}
LITERT_MOE_CACHE_HD constexpr State GetState(uint64_t word) {
  return static_cast<State>(word & 0xff);
}
LITERT_MOE_CACHE_HD constexpr uint64_t Published(uint64_t pending) {
  return (pending & ~uint64_t{0xff}) | kReady;
}

struct Fill {
  int32_t key;
  int32_t slot;
  uint64_t ready_word;  // Expected PENDING value for compare-and-swap.
};
static_assert(sizeof(Fill) == 16);

// Same low byte as the streaming protocol. Upper 24 bits identify the slot.
enum Error : uint32_t {
  kOk = 0,
  kIoError = 1,
  kBadRecord = 2,
  kHostStopped = 3,
  kTimeout = 4,
  kHostDead = 5,
  kHostFailed = 6,
  kProtocol = 7,
};

// Mailbox::flags: the fills of the request are a wave of a prefill batch,
// which no captured graph waits for. A host may move them otherwise than the
// fills of a decode step.
constexpr uint32_t kRequestBank = 1u;

// Page-locked, device-mapped host memory. Only the first three cache lines
// have control words. Each line has exactly one writer; the device keeps its
// own shadow and never reads back its writes across the bus. The host reads
// request_seq with acquire before consuming count, flags and
// fills[0..count).
struct alignas(64) Mailbox {
  // Constants, initialized before the first launch.
  uint32_t wait_timeout_ticks = 5000;
  uint32_t stale_poll_limit = 1u << 24;
  // Host-owned.
  alignas(64) uint32_t heartbeat = 0;
  uint32_t host_status = 0;
  uint32_t served_seq = 0;
  // Device-owned.
  alignas(64) uint32_t request_seq = 0;
  uint32_t device_status = 0;
  uint32_t count = 0;
  uint32_t flags = 0;  // Of the request: kRequestBank.
  alignas(64) Fill fills[kMaxFills];
};
static_assert(offsetof(Mailbox, heartbeat) == 64);
static_assert(offsetof(Mailbox, request_seq) == 128);
static_assert(offsetof(Mailbox, fills) == 192);

// Device-resident. Region words, not the pointers they contain, have stable
// addresses across graph replays. Slots are numbered consecutively across
// regions; a region of size zero must not be read.
struct alignas(256) Control {
  uint8_t* base[2];
  int32_t slots[2];
  int32_t borrow;
  int32_t bank_active;  // Unused: a prefill batch detaches no slots.
  int32_t inline_fill_max;
  int32_t inline_count;
  int32_t n_filled;  // Attached slots occupied by keys (including pending).
  int32_t fill_count;
  uint32_t stamp;
  uint32_t seq;
  uint32_t request_seq;
  uint32_t device_status;
  uint64_t cache_hits;
  uint64_t cache_misses;
  uint64_t evictions;
  uint64_t bank_fills;
  uint64_t inline_fills;
  uint64_t doorbells;
  uint64_t bypassed_doorbells;
  uint64_t stalls;
  uint64_t stall_ticks;
  uint64_t bank_hits;  // Used experts of prefill batches found READY.
};
static_assert(sizeof(Control) == 256);

// A non-owning view over one pool of layers with identical record geometry.
// The logical key is layer * experts + expert. A cache plan is a separate
// [2, experts] tensor (hits, misses); -1 means that pass skips the expert.
// A prefill batch (more than kCacheRows rows) is planned into wave_tables
// instead: the hits, then one table per wave of misses.
struct View {
  int32_t layers;
  int32_t experts;
  int32_t num_slots;  // Metadata capacity, including borrowed slots.
  int32_t bank_width;  // Most slots that a prefill batch takes for misses.
  uint64_t slot_stride;
  Control* control;
  int32_t* slot_of;   // [layers * experts], -1 if absent
  int32_t* key_of;    // [num_slots], -1 if empty
  int32_t* prev;      // [num_slots]
  int32_t* next;      // [num_slots]
  int32_t* list_of;         // [num_slots], -1 if detached
  uint32_t* fill_arrivals;  // [num_slots], CTA arrival count during FillKernel
  int32_t* head;            // [kClasses], least recently used
  int32_t* tail;      // [kClasses], most recently used
  float* crf;         // [layers * experts]
  int64_t* last_use;  // [layers * experts]
  int64_t* clock;     // [layers], in tokens
  uint32_t* seen;     // [layers * experts]
  uint64_t* ready;    // [num_slots]
  uint64_t* t1_dir;   // [layers * experts], write-once mapped pointers
  const float* decay;  // [kDecaySize], initialized once by the host
  Fill* fills;        // [kMaxFills], plan output before splitting by mover
  int32_t* wave_tables;  // [1 + Waves(experts, bank_width), experts]
  Mailbox* mailbox;   // Mapped host pointer; not used by the pure planner.
};

// The most waves of misses of a prefill batch. A bank as wide as the layer
// takes every miss at once. A narrower one alternates between its two halves,
// so that a wave's records arrive while the wave before is computed.
LITERT_MOE_CACHE_HD constexpr int Waves(int experts, int bank_width) {
  const int half = bank_width > 1 ? bank_width / 2 : 1;
  return bank_width >= experts ? 1 : (experts + half - 1) / half;
}

// Allocate all metadata in one 256-byte-aligned block. Keep 64-bit arrays
// first so no padding is necessary between arrays. No host dereference: the
// same layout builds both a heap view and a graph-stable CUDA kernel argument.
inline size_t StorageBytes(int layers, int experts, int slots, int bank_width) {
  if (layers < 1 || experts < 1 || layers > kMaxKeys / experts || slots < 1 ||
      slots > kMaxKeys || bank_width < 1 || bank_width > slots ||
      bank_width > experts || bank_width > kMaxFills) {
    return 0;
  }
  const uint64_t keys = layers * experts;
  const uint64_t tables = 1 + Waves(experts, bank_width);
  const uint64_t bytes = sizeof(Control) + kMaxFills * sizeof(Fill) +
                         8 * (layers + slots + 2 * keys) +
                         4 * (3 * keys + 5 * slots + 2 * kClasses +
                              tables * experts);
  return bytes > SIZE_MAX ? 0 : static_cast<size_t>(bytes);
}

// Requires a nonzero StorageBytes() and a block at least that large. The
// mailbox, decay table and two regions of actual records are separate.
inline View MakeView(void* storage, int layers, int experts, int slots,
                     int bank_width, uint64_t slot_stride, const float* decay,
                     Mailbox* mailbox) {
  View v{};
  v.layers = layers;
  v.experts = experts;
  v.num_slots = slots;
  v.bank_width = bank_width;
  v.slot_stride = slot_stride;
  v.decay = decay;
  v.mailbox = mailbox;
  const int keys = layers * experts;
  v.control = static_cast<Control*>(storage);
  v.fills = reinterpret_cast<Fill*>(v.control + 1);
  v.clock = reinterpret_cast<int64_t*>(v.fills + kMaxFills);
  v.last_use = v.clock + layers;
  v.ready = reinterpret_cast<uint64_t*>(v.last_use + keys);
  v.t1_dir = v.ready + slots;
  v.crf = reinterpret_cast<float*>(v.t1_dir + keys);
  v.seen = reinterpret_cast<uint32_t*>(v.crf + keys);
  v.slot_of = reinterpret_cast<int32_t*>(v.seen + keys);
  v.key_of = v.slot_of + keys;
  v.prev = v.key_of + slots;
  v.next = v.prev + slots;
  v.list_of = v.next + slots;
  v.fill_arrivals = reinterpret_cast<uint32_t*>(v.list_of + slots);
  v.head = reinterpret_cast<int32_t*>(v.fill_arrivals + slots);
  v.tail = v.head + kClasses;
  v.wave_tables = v.tail + kClasses;
  return v;
}

}  // namespace litert::nvidia::moe_cache

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_LAYOUT_H_
