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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_CLASS_LRU_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_CLASS_LRU_H_

#include <cmath>
#include <cstdint>
#include <cstring>

#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::moe_cache {

// Build once on the host and copy the same bits to the device. Unlike exp2,
// the fused multiply-add below rounds identically on the two processors.
inline void InitDecay(float* decay) {
  for (int d = 0; d < kDecaySize; ++d) {
    decay[d] = std::exp2(-static_cast<float>(d) / 128);
  }
}

// Single writer per pool. Initialization precedes region configuration and
// the first plan. Each slot starts empty and participates in the class-0 list.
LITERT_MOE_CACHE_HD inline void Init(View v) {
  *v.control = {};
  v.control->inline_fill_max = 8;
  v.control->slots[0] = v.num_slots;
  for (int l = 0; l < v.layers; ++l) v.clock[l] = 0;
  for (int k = 0; k < v.layers * v.experts; ++k) {
    v.slot_of[k] = -1;
    v.crf[k] = 0;
    v.last_use[k] = 0;
    v.seen[k] = 0;
    v.t1_dir[k] = 0;
  }
  for (int c = 0; c < kClasses; ++c) v.head[c] = v.tail[c] = -1;
  v.head[0] = 0;
  v.tail[0] = v.num_slots - 1;
  for (int s = 0; s < v.num_slots; ++s) {
    v.key_of[s] = -1;
    v.prev[s] = s - 1;
    v.next[s] = s + 1 == v.num_slots ? -1 : s + 1;
    v.list_of[s] = 0;
    v.fill_arrivals[s] = 0;
    v.ready[s] = 0;
  }
}

// The frequency of `key` once it is used now, at its layer's clock.
LITERT_MOE_CACHE_HD inline float UsedCrf(View v, int layer, int key) {
  const int64_t age = v.clock[layer] - v.last_use[key];
  const float factor = age < kDecaySize ? v.decay[age] : 0.0f;
#ifdef __CUDA_ARCH__
  return __fmaf_rn(v.crf[key], factor, 1.0f);
#else
  return std::fma(v.crf[key], factor, 1.0f);
#endif
}

LITERT_MOE_CACHE_HD inline void Use(View v, int layer, int key) {
  v.crf[key] = UsedCrf(v, layer, key);
  v.last_use[key] = v.clock[layer];
}

// Extract floor(log2(crf)) exactly, even one ULP below a class boundary.
LITERT_MOE_CACHE_HD inline int Class(float crf) {
#ifdef __CUDA_ARCH__
  uint32_t bits = __float_as_uint(crf);
#else
  uint32_t bits;
  std::memcpy(&bits, &crf, sizeof(bits));
#endif
  const int exponent = static_cast<int>((bits >> 23) & 0xff) - 127;
  if (exponent < 0) return 0;
  return exponent < kClasses ? exponent : kClasses - 1;
}

LITERT_MOE_CACHE_HD inline void Unlink(View v, int s) {
  const int c = v.list_of[s];
  const int before = v.prev[s], after = v.next[s];
  (before < 0 ? v.head[c] : v.next[before]) = after;
  (after < 0 ? v.tail[c] : v.prev[after]) = before;
}

LITERT_MOE_CACHE_HD inline void Move(View v, int s, int c) {
  Unlink(v, s);
  const int tail = v.tail[c];
  (tail < 0 ? v.head[c] : v.next[tail]) = s;
  v.prev[s] = tail;
  v.next[s] = -1;
  v.tail[c] = s;
  v.list_of[s] = c;
}

// To the least recently used end of class c: the class's next victim.
LITERT_MOE_CACHE_HD inline void MoveToHead(View v, int s, int c) {
  Unlink(v, s);
  const int head = v.head[c];
  (head < 0 ? v.tail[c] : v.prev[head]) = s;
  v.next[s] = head;
  v.prev[s] = -1;
  v.head[c] = s;
  v.list_of[s] = c;
}

// Ordered after every consumer of the region and before its storage is reused.
// Frequency history belongs to keys, not slots, and survives detachment.
LITERT_MOE_CACHE_HD inline void DetachRange(View v, int first, int limit) {
  for (int s = first; s < limit; ++s) {
    if (v.list_of[s] < 0) continue;
    Unlink(v, s);
    if (v.key_of[s] >= 0) {
      v.slot_of[v.key_of[s]] = -1;
      --v.control->n_filled;
    }
    v.key_of[s] = v.list_of[s] = v.prev[s] = v.next[s] = -1;
    v.fill_arrivals[s] = 0;
    v.ready[s] = 0;
  }
}

LITERT_MOE_CACHE_HD inline void AttachRange(View v, int first, int limit) {
  for (int s = limit - 1; s >= first; --s) {
    if (v.list_of[s] >= 0) continue;
    const int head = v.head[0];
    (head < 0 ? v.tail[0] : v.prev[head]) = s;
    v.head[0] = s;
    v.prev[s] = -1;
    v.next[s] = head;
    v.list_of[s] = 0;
    v.fill_arrivals[s] = 0;
    v.ready[s] = 0;
  }
}

// CUDA publishers may complete while the planner is inspecting a slot. On
// the host the backing store is serialized by its owner.
LITERT_MOE_CACHE_HD inline uint64_t LoadWord(const uint64_t* address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint64_t word;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
               : "=l"(word) : "l"(address) : "memory");
  return word;
#elif defined(__CUDA_ARCH__)
  const uint64_t word = *static_cast<const volatile uint64_t*>(address);
  __threadfence();
  return word;
#elif defined(_MSC_VER)
  return *static_cast<const volatile uint64_t*>(address);
#else
  // A host that emulates the device plans while its transfer thread
  // publishes ready words and directory entries.
  return __atomic_load_n(address, __ATOMIC_ACQUIRE);
#endif
}

// Only the oldest eligible member of each class is a candidate. Comparing
// age * 2^(7-class) avoids division and rounds no ties. An empty list, or a
// list consisting entirely of protected slots, contributes no candidate.
LITERT_MOE_CACHE_HD inline int Victim(View v) {
  int best = -1;
  uint64_t best_score = 0;
  for (int c = 0; c < kClasses; ++c) {
    for (int s = v.head[c]; s >= 0; s = v.next[s]) {
      const int k = v.key_of[s];
      if (k < 0) return s;
      if (v.seen[k] == v.control->stamp ||
          GetState(LoadWord(v.ready + s)) == kPending) {
        continue;
      }
      const uint64_t age = v.clock[k / v.experts] - v.last_use[k];
      const uint64_t score = age << (kClasses - 1 - c);
      if (best < 0 || score > best_score) {
        best = s;
        best_score = score;
      }
      break;
    }
  }
  return best;
}

// Each selected key is touched once, in route order, before *any* eviction.
// Then allocate missing records in expert order. Reservations protect all the
// selected keys, including earlier misses. Returns false for bad routes or an
// undersized pool; callers must stop using this pool on failure.
//
// Plan() is the steps below, in this order. A device runs PlanClear(), and
// the search for the experts that PlanMiss() takes, on one thread per expert;
// everything that changes the pool stays one thread's work, in this order, so
// that both produce the same bits.

// Step 1, for every expert: nothing is selected.
LITERT_MOE_CACHE_HD inline void PlanClear(View v, int32_t* plan, int e) {
  plan[e] = plan[v.experts + e] = -1;
}

// Step 2: touch every selected key in route order. Hits enter the plan.
LITERT_MOE_CACHE_HD inline bool PlanRoutes(View v, int layer,
                                           const int32_t* ids, int rows,
                                           int top_k, int32_t* plan) {
  Control& ctrl = *v.control;
  ctrl.fill_count = ctrl.inline_count = 0;
  int32_t* hit = plan;
  int32_t* miss = plan + v.experts;
  if (layer < 0 || layer >= v.layers || rows < 1 || rows > kCacheRows ||
      top_k < 1 || top_k > v.experts || rows * top_k > kMaxFills) {
    return false;
  }
  if (++ctrl.stamp == 0) {
    for (int k = 0; k < v.layers * v.experts; ++k) v.seen[k] = 0;
    ++ctrl.stamp;
  }
  const int start = layer * v.experts;
  for (int i = 0; i < rows * top_k; ++i) {
    const int e = ids[i];
    if (e < 0 || e >= v.experts) return false;
    const int k = start + e;
    if (v.seen[k] == ctrl.stamp) continue;
    v.seen[k] = ctrl.stamp;
    Use(v, layer, k);
    const int s = v.slot_of[k];
    if (s < 0) continue;
    Move(v, s, Class(v.crf[k]));
    if (GetState(LoadWord(v.ready + s)) == kReady) {
      hit[e] = s;
      ++ctrl.cache_hits;
    } else {
      miss[e] = s;  // An earlier reservation already owns the fill.
      ++ctrl.cache_misses;
    }
  }
  return true;
}

// Step 2 for a plan of at most kRouteLanes routes, as a device runs it: with
// a thread ("lane") per route. What PlanRoutes() does for one route depends
// on the routes before it in two ways only: a key is used once, by its first
// route, and each used record moves to the tail of its class, in route order.
// So:
//   1. RouteBegin(), then for every route RouteRead() and for every class
//      RouteReadClass(), in any order: each reads what PlanRoutes() would
//      read for it in the pool as the plan found it, and changes nothing.
//   2. For every route RouteLink() and for every class RouteLinkClass(), in
//      any order: each finds, among the lanes, whether its key is another
//      lane's and which lanes hold the neighbours of its slot. A lane that
//      owns its key stores what belongs to the key alone.
//   3. RouteCommit(), on one thread: the moves, in route order, on the lanes'
//      copies of the links. It loads nothing from the pool and stores each
//      changed link once.
// The pool is then what PlanRoutes() leaves, bit for bit. A plan that
// RouteBegin() or any RouteLink() refuses (they all agree) has changed
// nothing, and PlanRoutes() runs instead.
constexpr int kRouteLanes = 64;

struct RouteLanes {
  // Of the plan.
  int32_t fast;    // Whether RouteBegin() took the plan.
  uint32_t stamp;  // The plan's stamp.
  int64_t now;     // The layer's clock.
  // Of lane i, for route i.
  int32_t expert[kRouteLanes];  // -1 if the route names no expert.
  int32_t owner[kRouteLanes];   // No lane before this one has its expert.
  float crf[kRouteLanes];       // The key's frequency once used.
  int32_t to[kRouteLanes];      // The class of that frequency.
  int32_t slot[kRouteLanes];    // The key's slot, -1 if it has none.
  int32_t ready[kRouteLanes];   // Whether the slot's record is READY.
  // The slot's class and neighbours, kept current by RouteCommit(), and the
  // lanes that own the neighbours (-1: a slot that is no lane's).
  int32_t list[kRouteLanes];
  int32_t prev[kRouteLanes];
  int32_t next[kRouteLanes];
  int32_t prev_lane[kRouteLanes];
  int32_t next_lane[kRouteLanes];
  // Of class c, kept current by RouteCommit().
  int32_t head[kClasses];
  int32_t tail[kClasses];
  int32_t tail_lane[kClasses];
};

// Whether the plan can take the lanes at all: PlanRoutes() would accept its
// shape, it has no more routes than lanes, and its stamp does not wrap.
LITERT_MOE_CACHE_HD inline bool RouteBegin(View v, int layer, int rows,
                                           int top_k, RouteLanes* r) {
  const bool fast = layer >= 0 && layer < v.layers && rows >= 1 &&
                    rows <= kCacheRows && top_k >= 1 && top_k <= v.experts &&
                    rows * top_k <= kRouteLanes && v.control->stamp + 1 != 0;
  r->fast = fast;
  if (!fast) return false;
  r->stamp = v.control->stamp + 1;
  r->now = v.clock[layer];
  return true;
}

LITERT_MOE_CACHE_HD inline void RouteRead(View v, int layer,
                                          const int32_t* ids, int i,
                                          RouteLanes* r) {
  const int e = ids[i];
  if (e < 0 || e >= v.experts) {
    r->expert[i] = r->slot[i] = -1;
    return;
  }
  const int k = layer * v.experts + e;
  const float crf = UsedCrf(v, layer, k);
  const int s = v.slot_of[k];
  r->expert[i] = e;
  r->crf[i] = crf;
  r->to[i] = Class(crf);
  r->slot[i] = s;
  if (s < 0) return;
  r->list[i] = v.list_of[s];
  r->prev[i] = v.prev[s];
  r->next[i] = v.next[s];
  r->ready[i] = GetState(LoadWord(v.ready + s)) == kReady;
}

LITERT_MOE_CACHE_HD inline void RouteReadClass(View v, int c, RouteLanes* r) {
  r->head[c] = v.head[c];
  r->tail[c] = v.tail[c];
}

// Returns whether the plan stays with the lanes: every lane returns the
// same. `n` is the number of routes.
LITERT_MOE_CACHE_HD inline bool RouteLink(View v, int layer, int n, int i,
                                          int32_t* plan, RouteLanes* r) {
  bool fast = r->fast;
  const int e = r->expert[i];
  const int s = r->slot[i];
  const int before = s < 0 ? -1 : r->prev[i];
  const int after = s < 0 ? -1 : r->next[i];
  int owner = 1, prev_lane = -1, next_lane = -1;
  // Downwards: of the lanes with one key, the first owns its slot.
  for (int j = n - 1; j >= 0; --j) {
    const int other = r->expert[j];
    fast &= other >= 0;
    if (j < i && other == e) owner = 0;
    const int slot = r->slot[j];
    if (slot < 0) continue;
    if (slot == before) prev_lane = j;
    if (slot == after) next_lane = j;
  }
  if (!fast) return false;
  r->owner[i] = owner;
  r->prev_lane[i] = prev_lane;
  r->next_lane[i] = next_lane;
  if (!owner) return true;
  const int k = layer * v.experts + e;
  v.seen[k] = r->stamp;
  v.crf[k] = r->crf[i];
  v.last_use[k] = r->now;
  if (s >= 0) plan[r->ready[i] ? e : v.experts + e] = s;
  return true;
}

LITERT_MOE_CACHE_HD inline void RouteLinkClass(int n, int c, RouteLanes* r) {
  const int tail = r->tail[c];
  int lane = -1;
  for (int j = n - 1; j >= 0; --j) {
    if (r->slot[j] >= 0 && r->slot[j] == tail) lane = j;
  }
  r->tail_lane[c] = lane;
}

LITERT_MOE_CACHE_HD inline void RouteCommit(View v, int n, RouteLanes* r) {
  Control& ctrl = *v.control;
  // Loaded before the first store: a device then loads nothing of the pool
  // behind one of its own stores.
  const uint64_t cache_hits = ctrl.cache_hits;
  const uint64_t cache_misses = ctrl.cache_misses;
  int hits = 0, misses = 0;
  uint32_t changed = 0;  // The classes whose head or tail may have changed.
  for (int i = 0; i < n; ++i) {
    const int s = r->slot[i];
    if (!r->owner[i] || s < 0) continue;
    // Unlink(): the neighbours close up. A neighbour that is a lane's slot
    // changes in that lane's copy, which is stored below.
    const int from = r->list[i];
    const int before = r->prev[i], before_lane = r->prev_lane[i];
    const int after = r->next[i], after_lane = r->next_lane[i];
    if (before < 0) {
      r->head[from] = after;
    } else if (before_lane >= 0) {
      r->next[before_lane] = after;
      r->next_lane[before_lane] = after_lane;
    } else {
      v.next[before] = after;
    }
    if (after < 0) {
      r->tail[from] = before;
      r->tail_lane[from] = before_lane;
    } else if (after_lane >= 0) {
      r->prev[after_lane] = before;
      r->prev_lane[after_lane] = before_lane;
    } else {
      v.prev[after] = before;
    }
    // Move(): to the tail of its class.
    const int to = r->to[i];
    const int tail = r->tail[to], tail_lane = r->tail_lane[to];
    if (tail < 0) {
      r->head[to] = s;
    } else if (tail_lane >= 0) {
      r->next[tail_lane] = s;
      r->next_lane[tail_lane] = i;
    } else {
      v.next[tail] = s;
    }
    r->list[i] = to;
    r->prev[i] = tail;
    r->prev_lane[i] = tail_lane;
    r->next[i] = -1;
    r->next_lane[i] = -1;
    r->tail[to] = s;
    r->tail_lane[to] = i;
    changed |= (1u << from) | (1u << to);
    if (r->ready[i]) {
      ++hits;
    } else {
      ++misses;  // An earlier reservation already owns the fill.
    }
  }
  for (int i = 0; i < n; ++i) {
    const int s = r->slot[i];
    if (!r->owner[i] || s < 0) continue;
    v.list_of[s] = r->list[i];
    v.prev[s] = r->prev[i];
    v.next[s] = r->next[i];
  }
  for (int c = 0; c < kClasses; ++c) {
    if (!((changed >> c) & 1)) continue;
    v.head[c] = r->head[c];
    v.tail[c] = r->tail[c];
  }
  ctrl.fill_count = ctrl.inline_count = 0;
  ctrl.stamp = r->stamp;
  ctrl.cache_hits = cache_hits + hits;
  ctrl.cache_misses = cache_misses + misses;
}

// PlanRoutes() through the lanes, each step in the order of one thread.
inline bool PlanRoutesInLanes(View v, int layer, const int32_t* ids, int rows,
                              int top_k, int32_t* plan, RouteLanes* r) {
  if (!RouteBegin(v, layer, rows, top_k, r)) {
    return PlanRoutes(v, layer, ids, rows, top_k, plan);
  }
  const int n = rows * top_k;
  for (int i = 0; i < n; ++i) RouteRead(v, layer, ids, i, r);
  for (int c = 0; c < kClasses; ++c) RouteReadClass(v, c, r);
  bool fast = true;
  for (int i = 0; i < n; ++i) fast &= RouteLink(v, layer, n, i, plan, r);
  if (!fast) return PlanRoutes(v, layer, ids, rows, top_k, plan);
  for (int c = 0; c < kClasses; ++c) RouteLinkClass(n, c, r);
  RouteCommit(v, n, r);
  return true;
}

// Whether step 3 takes expert e: it is selected and has no slot. No step 3
// changes this for another expert (a victim is never a selected key), so the
// experts can be asked in any order, or all at once, after step 2.
LITERT_MOE_CACHE_HD inline bool PlanMisses(View v, int layer, int e) {
  const int k = layer * v.experts + e;
  return v.seen[k] == v.control->stamp && v.slot_of[k] < 0;
}

// Step 3, for each such expert in ascending order: a slot and a fill.
LITERT_MOE_CACHE_HD inline bool PlanMiss(View v, int layer, int e,
                                         int32_t* plan) {
  Control& ctrl = *v.control;
  const int k = layer * v.experts + e;
  const int s = Victim(v);
  if (s < 0) return false;
  if (v.key_of[s] >= 0) {
    v.slot_of[v.key_of[s]] = -1;
    ++ctrl.evictions;
  } else {
    ++ctrl.n_filled;
  }
  ++ctrl.cache_misses;
  v.key_of[s] = k;
  v.slot_of[k] = s;
  Move(v, s, Class(v.crf[k]));
  const uint64_t pending = ReadyWord(++ctrl.seq, k, kPending);
  v.ready[s] = pending;
  plan[v.experts + e] = s;
  // Field by field: a device keeps no temporary Fill on its stack.
  Fill* fill = v.fills + ctrl.fill_count++;
  fill->key = k;
  fill->slot = s;
  fill->ready_word = pending;
  return true;
}

// Step 4: the layer's clock advances by the rows of the plan.
LITERT_MOE_CACHE_HD inline void PlanDone(View v, int layer, int rows) {
  v.clock[layer] += rows;
}

LITERT_MOE_CACHE_HD inline bool Plan(View v, int layer, const int32_t* ids,
                                     int rows, int top_k, int32_t* plan) {
  for (int e = 0; e < v.experts; ++e) PlanClear(v, plan, e);
  if (!PlanRoutes(v, layer, ids, rows, top_k, plan)) return false;
  for (int e = 0; e < v.experts; ++e) {
    if (PlanMisses(v, layer, e) && !PlanMiss(v, layer, e, plan)) return false;
  }
  PlanDone(v, layer, rows);
  return true;
}

// Divides the fills of a plan between the two movers. The first `inline_max`
// fills whose record the host has mapped stay at the front of v.fills, in
// their order, for the device to copy itself. The others (unmapped, or beyond
// `inline_max`) are written to `host`, in their order. Returns how many went
// to the host.
LITERT_MOE_CACHE_HD inline int SplitFills(View v, Fill* host, int inline_max) {
  Control& c = *v.control;
  int kept = 0, sent = 0;
  for (int i = 0; i < c.fill_count; ++i) {
    const int32_t key = v.fills[i].key;
    const int32_t slot = v.fills[i].slot;
    const uint64_t word = v.fills[i].ready_word;
    Fill* to = kept < inline_max && LoadWord(v.t1_dir + key)
                   ? v.fills + kept++
                   : host + sent++;
    to->key = key;
    to->slot = slot;
    to->ready_word = word;
  }
  c.inline_count = kept;
  c.inline_fills += kept;
  return sent;
}

// The slots that take keys: the dedicated region, and the borrowed one while
// it is attached.
LITERT_MOE_CACHE_HD inline int AttachedSlots(View v) {
  const Control& c = *v.control;
  const bool borrowed =
      c.borrow && c.slots[1] > 0 && v.list_of[c.slots[0]] >= 0;
  return c.slots[0] + (borrowed ? c.slots[1] : 0);
}

// Slot s loses its key and is empty. It keeps its place in its list.
LITERT_MOE_CACHE_HD inline void Unmap(View v, int s) {
  const int k = v.key_of[s];
  if (k < 0) return;
  v.slot_of[k] = -1;
  v.key_of[s] = -1;
  v.ready[s] = 0;
  --v.control->n_filled;
}

// Slot s is key k's, pending a fill with a fresh sequence; what it held is
// evicted. It keeps its place in its list. Returns the pending ready word.
LITERT_MOE_CACHE_HD inline uint64_t Rekey(View v, int s, int k) {
  Control& c = *v.control;
  if (v.key_of[s] >= 0) {
    v.slot_of[v.key_of[s]] = -1;
    ++c.evictions;
  } else {
    ++c.n_filled;
  }
  v.key_of[s] = k;
  v.slot_of[k] = s;
  const uint64_t pending = ReadyWord(++c.seq, k, kPending);
  v.ready[s] = pending;
  return pending;
}

// What PlanBank() keeps of its search for victims from one victim of a batch
// to the next: for each class, the first slot from the head of its list that
// the batch can still take, which is the class's candidate in Victim().
struct BankScratch {
  int32_t slot[kClasses];    // -1: the class has no candidate left.
  int32_t empty[kClasses];   // Whether slot[c] holds no key.
  uint64_t score[kClasses];  // Of a slot[c] that holds a key.
};

// Class c's candidate is the first slot from s on, in list order, that is
// empty or that Victim() would not pass over.
LITERT_MOE_CACHE_HD inline void BankSeek(View v, BankScratch* scratch, int c,
                                         int s) {
  const uint32_t stamp = v.control->stamp;
  int empty = 0;
  for (; s >= 0; s = v.next[s]) {
    const int k = v.key_of[s];
    if (k < 0) {
      empty = 1;
      break;
    }
    if (v.seen[k] == stamp || GetState(LoadWord(v.ready + s)) == kPending) {
      continue;
    }
    const uint64_t age = v.clock[k / v.experts] - v.last_use[k];
    scratch->score[c] = age << (kClasses - 1 - c);
    break;
  }
  scratch->slot[c] = s;
  scratch->empty[c] = empty;
}

// The slot that Victim() returns, for the victims of one batch, without
// Victim()'s walk past every slot that the batch has already passed over.
// Between two calls the caller gives the victim a key of the batch, which
// protects it, and moves it to either end of class 0; nothing else changes.
// Then:
//   - A slot that was passed over stays passed over: a batch only adds
//     protected keys, and no pending fill of the pool completes meanwhile.
//   - A slot that the walk has not reached is judged when it is reached, as
//     Victim() judges it: the ages do not change during a batch.
//   - What the caller adds to class 0 is protected, at either end.
// So each class's candidate changes only when it is taken, and the walk of a
// batch passes each slot once.
LITERT_MOE_CACHE_HD inline int VictimNext(View v, BankScratch* scratch) {
  int best = -1;
  for (int c = 0; c < kClasses; ++c) {
    if (scratch->slot[c] < 0) continue;
    if (scratch->empty[c]) {
      best = c;
      break;
    }
    if (best < 0 || scratch->score[c] > scratch->score[best]) best = c;
  }
  if (best < 0) return -1;
  const int s = scratch->slot[best];
  BankSeek(v, scratch, best, v.next[s]);
  return s;
}

// The plan of a prefill batch (more than kCacheRows rows): every used expert
// of the layer, once. `tables` is [1 + Waves(experts, bank_width)][experts],
// all -1 on entry:
//   tables[0]      the slot of each used expert whose record is READY (a hit)
//   tables[1 + w]  the slot of each expert whose record arrives in wave w
// A hit keeps its record and its place: no frequency, clock or list change,
// and no transfer. A miss takes a victim as in Plan(), from the whole pool,
// but a batch takes at most bank_width of them:
//   - With no more misses than that, every miss gets a slot, in one wave.
//   - With more, the victims are two halves, and the waves alternate between
//     them: wave w + 1 arrives in one half while wave w is computed from the
//     other, and wave w + 2 then replaces wave w.
// A victim that held a key moves to the front of class 0, and an empty slot
// joins class 0: a record that only a prefill batch used is among the first
// to go, and the next batch takes the same slots again. The records that the
// decode steps use stay where they are.
//
// The fills of wave 0 are left in v.fills[0, fill_count); PostBankWave() does
// the same for a later wave. Returns the number of waves (at least 1), or -1
// for a bad route, or for a pool with too few free slots for the batch;
// callers must stop using the pool then.
//
// `scratch` is the plan's own, with nothing to keep from a plan to the next:
// a device has it in shared memory, not on a stack.
LITERT_MOE_CACHE_HD inline int PlanBank(View v, int layer, const int32_t* ids,
                                        int64_t pairs, int32_t* tables,
                                        BankScratch* scratch) {
  Control& ctrl = *v.control;
  ctrl.fill_count = ctrl.inline_count = 0;
  if (layer < 0 || layer >= v.layers || pairs < 1) return -1;
  if (++ctrl.stamp == 0) {
    for (int k = 0; k < v.layers * v.experts; ++k) v.seen[k] = 0;
    ++ctrl.stamp;
  }
  const int start = layer * v.experts;
  for (int64_t i = 0; i < pairs; ++i) {
    const int e = ids[i];
    if (e < 0 || e >= v.experts) return -1;
    v.seen[start + e] = ctrl.stamp;
  }
  // Keep bank_width slots that no hit holds: in a pool hardly larger than the
  // bank, the hits of the highest experts give up their slots and are misses.
  int32_t* hit = tables;
  int32_t* wave0 = tables + v.experts;
  const int cap = AttachedSlots(v) - v.bank_width;
  int hits = 0, misses = 0;
  for (int e = 0; e < v.experts; ++e) {
    const int k = start + e;
    if (v.seen[k] != ctrl.stamp) continue;
    const int s = v.slot_of[k];
    if (s >= 0) {
      if (GetState(LoadWord(v.ready + s)) != kReady) {
        wave0[e] = s;  // An earlier reservation already owns the fill.
        continue;
      }
      if (hits < cap) {
        hit[e] = s;
        ++hits;
        continue;
      }
      Unmap(v, s);
      MoveToHead(v, s, 0);
    }
    v.fills[misses++].key = k;  // The misses, in expert order.
  }
  ctrl.bank_hits += hits;
  if (misses == 0) return 1;
  // Victims for the first misses: for all of them, or for two waves of them.
  const int limit = misses <= v.bank_width ? misses : v.bank_width & ~1;
  for (int c = 0; c < kClasses; ++c) BankSeek(v, scratch, c, v.head[c]);
  int keyed = 0;
  for (; keyed < limit; ++keyed) {
    const int s = VictimNext(v, scratch);
    if (s < 0) break;
    if (v.key_of[s] < 0) {
      Move(v, s, 0);
    } else {
      MoveToHead(v, s, 0);
    }
    v.fills[keyed].slot = s;
    v.fills[keyed].ready_word = Rekey(v, s, v.fills[keyed].key);
  }
  if (keyed == misses) {
    for (int m = 0; m < misses; ++m) {
      wave0[v.fills[m].key - start] = v.fills[m].slot;
    }
    ctrl.fill_count = misses;
    return 1;
  }
  const int width = keyed / 2;
  if (width < 1) return -1;
  const int waves = (misses + width - 1) / width;
  if (waves > Waves(v.experts, v.bank_width)) return -1;
  if (keyed & 1) {  // The odd victim out is empty again.
    Unmap(v, v.fills[keyed - 1].slot);
    MoveToHead(v, v.fills[keyed - 1].slot, 0);
  }
  for (int m = 0; m < misses; ++m) {
    const int wave = m / width;
    const int from = m % width + (wave & 1 ? width : 0);
    tables[static_cast<int64_t>(1 + wave) * v.experts + v.fills[m].key -
           start] = v.fills[from].slot;
  }
  ctrl.fill_count = width;
  return waves;
}

// On a host, with the scratch on the stack.
inline int PlanBank(View v, int layer, const int32_t* ids, int64_t pairs,
                    int32_t* tables) {
  BankScratch scratch;
  return PlanBank(v, layer, ids, pairs, tables, &scratch);
}

// Wave `wave` >= 1 of the batch that PlanBank() planned, once the wave before
// it has arrived and no pass reads the slots of wave - 2 any more: its fills
// are left in v.fills[0, fill_count). The plan gave wave 1 its slots. A later
// wave evicts the wave before last from them. A pool that failed posts
// nothing and empties the wave's table.
LITERT_MOE_CACHE_HD inline void PostBankWave(View v, int layer, int wave) {
  Control& ctrl = *v.control;
  int32_t* table = v.wave_tables + static_cast<int64_t>(1 + wave) * v.experts;
  const int start = layer * v.experts;
  int count = 0;
  for (int e = 0; e < v.experts; ++e) {
    if (ctrl.device_status) table[e] = -1;
    const int s = table[e];
    if (s < 0) continue;
    const int k = start + e;
    const uint64_t word = v.key_of[s] == k ? v.ready[s] : Rekey(v, s, k);
    Fill* fill = v.fills + count++;
    fill->key = k;
    fill->slot = s;
    fill->ready_word = word;
  }
  ctrl.fill_count = count;
  ctrl.inline_count = 0;
}

// Hands the fills of a wave, v.fills[0, fill_count), to the host: copies them
// to `host` in their order. Returns their number.
LITERT_MOE_CACHE_HD inline int SendBankFills(View v, Fill* host) {
  Control& c = *v.control;
  for (int i = 0; i < c.fill_count; ++i) {
    host[i].key = v.fills[i].key;
    host[i].slot = v.fills[i].slot;
    host[i].ready_word = v.fills[i].ready_word;
  }
  c.bank_fills += c.fill_count;
  return c.fill_count;
}

}  // namespace litert::nvidia::moe_cache

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_CLASS_LRU_H_
