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
    v.ready[s] = 0;
  }
}

LITERT_MOE_CACHE_HD inline void Use(View v, int layer, int key) {
  const int64_t age = v.clock[layer] - v.last_use[key];
  const float factor = age < kDecaySize ? v.decay[age] : 0.0f;
#ifdef __CUDA_ARCH__
  v.crf[key] = __fmaf_rn(v.crf[key], factor, 1.0f);
#else
  v.crf[key] = std::fma(v.crf[key], factor, 1.0f);
#endif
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
#else
  return *address;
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
LITERT_MOE_CACHE_HD inline bool Plan(View v, int layer, const int32_t* ids,
                                     int rows, int top_k, int32_t* plan) {
  Control& ctrl = *v.control;
  ctrl.fill_count = ctrl.inline_count = 0;
  int32_t* hit = plan;
  int32_t* miss = plan + v.experts;
  for (int e = 0; e < v.experts; ++e) hit[e] = miss[e] = -1;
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
  for (int e = 0; e < v.experts; ++e) {
    const int k = start + e;
    if (v.seen[k] != ctrl.stamp || v.slot_of[k] >= 0) continue;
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
    miss[e] = s;
    v.fills[ctrl.fill_count++] = {k, s, pending};
  }
  v.clock[layer] += rows;
  return true;
}

}  // namespace litert::nvidia::moe_cache

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_CLASS_LRU_H_
