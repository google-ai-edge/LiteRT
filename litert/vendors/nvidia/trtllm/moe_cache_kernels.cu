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

#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/lut_moe.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::moe_cache {
namespace {

// CUDA's 64-bit atomicCAS and atomicAdd overloads take ULL pointers, which
// differ from uint64_t* on LP64 targets.
using CudaWord = decltype(0ULL);
static_assert(sizeof(CudaWord) == sizeof(uint64_t));

__device__ void Latch(View v, Error error, int slot) {
  const uint32_t status = (static_cast<uint32_t>(slot) << 8) | error;
  if (atomicCAS(&v.control->device_status, 0u, status) == 0) {
    v.mailbox->device_status = status;
    __threadfence_system();
  }
}

__global__ void InitKernel(View v) { Init(v); }

__global__ void RegionsKernel(View v, uint8_t* dedicated, int n0,
                              uint8_t* borrowed, int nb, bool borrow,
                              int inline_fill_max) {
  Control& c = *v.control;
  if (c.base[0] && (c.base[0] != dedicated || c.slots[0] != n0)) {
    Latch(v, kProtocol, 0);
    return;
  }
  if (c.base[0] == nullptr || !borrow || c.base[1] != borrowed ||
      c.slots[1] != nb) {
    DetachRange(v, n0, v.num_slots);
  }
  c.base[0] = dedicated;
  c.slots[0] = n0;
  c.base[1] = borrowed;
  c.slots[1] = nb;
  c.borrow = borrow;
  c.inline_fill_max = inline_fill_max;
}

__global__ void DetachKernel(View v, int first, int limit) {
  DetachRange(v, first, limit);
  v.control->borrow = 0;
}

// The threads of a plan: at least the experts of a layer.
constexpr int kPlanThreads = kMaxFills;

// Publish exactly one request per batch. No mapped read-modify-write: all
// control words written by the device have a shadow in device memory.
__device__ void Post(View v, int count, uint32_t flags) {
  Control& c = *v.control;
  if (count == 0) {
    ++c.bypassed_doorbells;
    return;
  }
  ++c.doorbells;
  v.mailbox->count = count;
  v.mailbox->flags = flags;
  __threadfence_system();
  v.mailbox->request_seq = ++c.request_seq;
  __threadfence_system();
}

// A load that is made for its effect on the cache: the value may be unused.
template <typename T>
__device__ __forceinline__ T Peek(const T* address) {
  return *static_cast<const volatile T*>(address);
}

// What a plan reads of slot s to unlink it from its list or to judge it as a
// victim.
__device__ void TouchSlot(View v, int s) {
  if (s < 0 || s >= v.num_slots) return;
  const int before = Peek(v.prev + s);
  const int after = Peek(v.next + s);
  static_cast<void>(Peek(v.list_of + s));
  static_cast<void>(Peek(v.key_of + s));
  static_cast<void>(Peek(v.ready + s));
  if (before >= 0 && before < v.num_slots) {
    static_cast<void>(Peek(v.next + before));
  }
  if (after >= 0 && after < v.num_slots) {
    static_cast<void>(Peek(v.prev + after));
  }
}

// What the plan reads for one routed expert.
__device__ void TouchRoute(View v, int layer, int e) {
  if (e < 0 || e >= v.experts) return;
  const int k = layer * v.experts + e;
  static_cast<void>(Peek(v.seen + k));
  static_cast<void>(Peek(v.crf + k));
  const int64_t age = Peek(v.clock + layer) - Peek(v.last_use + k);
  if (age >= 0 && age < kDecaySize) static_cast<void>(Peek(v.decay + age));
  TouchSlot(v, Peek(v.slot_of + k));
}

// The two ends of class c's list: the tail, where the plan appends a used
// record, and the first few records from the head, among which the victim
// search finds this class's candidate.
constexpr int kTouchDepth = 4;
__device__ void TouchClass(View v, int c) {
  const int tail = Peek(v.tail + c);
  if (tail >= 0 && tail < v.num_slots) static_cast<void>(Peek(v.next + tail));
  int s = Peek(v.head + c);
  for (int i = 0; i < kTouchDepth && s >= 0 && s < v.num_slots; ++i) {
    const int k = Peek(v.key_of + s);
    static_cast<void>(Peek(v.ready + s));
    static_cast<void>(Peek(v.prev + s));
    static_cast<void>(Peek(v.list_of + s));
    if (k >= 0 && k < v.layers * v.experts) {
      static_cast<void>(Peek(v.seen + k));
      static_cast<void>(Peek(v.last_use + k));
      static_cast<void>(Peek(v.slot_of + k));
      static_cast<void>(Peek(v.clock + k / v.experts));
    }
    s = Peek(v.next + s);
  }
}

// One CTA with a thread for every expert of the layer, and at least
// kRouteLanes of them. The plan is what Plan() does, bit for bit, and what
// changes the lists of the pool is one thread's work, in Plan()'s order:
//   - Each thread clears its expert's two entries of the plan.
//   - A plan of at most kRouteLanes routes (every decode step) touches its
//     selected keys with a thread per route: RouteRead(), RouteLink() and
//     RouteCommit() of the planner. Thread 0 then moves the used records
//     without a load from the pool. A plan that the lanes refuse (a route
//     that is no expert, a stamp that wraps, a latched pool, a region to
//     attach) has changed nothing by then and takes the path below.
//   - A longer plan is PlanRoutes() on thread 0, after the other threads
//     have loaded what it will read for each routed expert: thread 0 makes
//     these loads one after another, each dependent on the last, and in a
//     full pool few of them are still in the cache after the weights of the
//     layers before.
//   - The last kClasses threads load the first few records of each class,
//     among which the victim search finds its candidates.
//   - Each thread tells whether its expert is a miss without a slot. Thread
//     0 takes them from a bit mask, in ascending order.
__global__ void __launch_bounds__(kPlanThreads)
    PlanKernel(View v, int layer, const int32_t* ids, int rows, int top_k,
               int32_t* plan, int32_t* token, bool inline_fills) {
  __shared__ uint32_t missing[kPlanThreads / 32];
  __shared__ int planned;
  __shared__ RouteLanes lanes;
  Control& c = *v.control;
  const int t = threadIdx.x;
  const int n = rows * top_k;
  const int threads = blockDim.x;
  const bool few = n <= kRouteLanes && n <= threads;
  // The threads with other work than a route are the last ones: in a decode
  // step they are not the lanes, which the block then waits for.
  const int klass = threads - 1 - t;
  if (t < v.experts) PlanClear(v, plan, t);
  if (few) {
    if (klass == kClasses) {
      const bool attach =
          c.borrow && c.slots[1] && v.list_of[c.slots[0]] < 0;
      if (!RouteBegin(v, layer, rows, top_k, &lanes) || attach ||
          c.device_status) {
        lanes.fast = 0;
      }
    }
    if (t < n) RouteRead(v, layer, ids, t, &lanes);
    if (klass < kClasses) RouteReadClass(v, klass, &lanes);
  } else {
    for (int i = t; i < n; i += threads) {
      TouchRoute(v, layer, Peek(ids + i));
    }
  }
  if (klass < kClasses) TouchClass(v, klass);
  __syncthreads();
  bool fast = false;
  if (few) {
    if (t < n) fast = RouteLink(v, layer, n, t, plan, &lanes);
    if (klass < kClasses) RouteLinkClass(n, klass, &lanes);
    __syncthreads();
  }
  if (t == 0) {
    if (token) *token = 0;
    if (fast) {
      RouteCommit(v, n, &lanes);
      planned = 1;
    } else {
      c.inline_count = 0;
      if (c.borrow && c.slots[1] && v.list_of[c.slots[0]] < 0) {
        AttachRange(v, c.slots[0], c.slots[0] + c.slots[1]);
      }
      planned =
          !c.device_status && PlanRoutes(v, layer, ids, rows, top_k, plan);
    }
  }
  __syncthreads();
  // The block is a whole number of warps, so every lane votes.
  const uint32_t mask = __ballot_sync(
      0xffffffffu, planned && t < v.experts && PlanMisses(v, layer, t));
  if (t % 32 == 0) missing[t / 32] = mask;
  __syncthreads();
  if (t != 0) return;
  bool ok = planned;
  for (int w = 0; ok && 32 * w < v.experts; ++w) {
    for (uint32_t bits = missing[w]; ok && bits; bits &= bits - 1) {
      ok = PlanMiss(v, layer, 32 * w + __ffs(bits) - 1, plan);
    }
  }
  if (!ok) {
    Latch(v, kProtocol, 0);
    for (int i = 0; i < 2 * v.experts; ++i) plan[i] = -1;
    return;
  }
  PlanDone(v, layer, rows);
  // Without a fill kernel behind this plan, every fill is the host's.
  Post(v, SplitFills(v, v.mailbox->fills, inline_fills ? c.inline_fill_max : 0),
       /*flags=*/0);
}

__device__ void Publish(View v, Fill f) {
  __threadfence();
  atomicCAS(reinterpret_cast<CudaWord*>(v.ready + f.slot),
            f.ready_word, Published(f.ready_word));
}

// Every inline fill is striped across all CTAs in the grid so even a single
// miss can saturate PCIe reads. Each CTA fences its stores and increments the
// slot's arrival counter; the last CTA resets the counter to zero before
// publishing READY so the slot is clean for any later reuse. A captured empty
// fill reads no host memory and writes no metadata.
__global__ void FillKernel(View v) {
  const Control& c = *v.control;
  const int count = c.inline_count;
  if (count <= 0) return;
  const uint64_t vecs = v.slot_stride / 16;
  const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint64_t tid =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (int i = 0; i < count; ++i) {
    const Fill f = v.fills[i];
    const int region = f.slot >= c.slots[0];
    const int offset = region ? f.slot - c.slots[0] : f.slot;
    auto* out = reinterpret_cast<uint4*>(
        c.base[region] + static_cast<uint64_t>(offset) * v.slot_stride);
    const auto* src =
        reinterpret_cast<const uint4*>(LoadWord(v.t1_dir + f.key));
    for (uint64_t j = tid; j < vecs; j += step) {
      uint4 value;
      asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                   : "l"(src + j)
                   : "memory");
      out[j] = value;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      if (gridDim.x == 1) {
        Publish(v, f);
      } else {
        __threadfence();
        if (atomicAdd(v.fill_arrivals + f.slot, 1u) + 1u == gridDim.x) {
          atomicExch(v.fill_arrivals + f.slot, 0u);
          Publish(v, f);
        }
      }
    }
  }
}

__global__ void PushCopyKernel(View v, Fill f, const void* mapped_src) {
  const Control& c = *v.control;
  const int region = f.slot >= c.slots[0];
  const int offset = region ? f.slot - c.slots[0] : f.slot;
  if (offset < 0 || offset >= c.slots[region] || !c.base[region]) return;
  if (LoadWord(v.ready + f.slot) != f.ready_word) return;
  auto* out = reinterpret_cast<uint4*>(
      c.base[region] + static_cast<uint64_t>(offset) * v.slot_stride);
  const auto* src = reinterpret_cast<const uint4*>(mapped_src);
  const uint64_t count = v.slot_stride / 16;
  const uint64_t step = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint64_t tid =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (uint64_t j = tid; j < count; j += step) {
    uint4 value;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(src + j)
                 : "memory");
    out[j] = value;
  }
}

__global__ void PublishKernel(View v, Fill f) { Publish(v, f); }

__global__ void ZeroBytesKernel(uint8_t* dst, size_t bytes) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0 && (bytes & 3u) == 0) {
    auto* words = reinterpret_cast<uint32_t*>(dst);
    const size_t n = bytes / 4;
    for (size_t i = tid; i < n; i += step) words[i] = 0u;
  } else {
    for (size_t i = tid; i < bytes; i += step) dst[i] = 0u;
  }
}

__global__ void PublishHostKernel(View v, int key, const uint8_t* record) {
  __threadfence_system();
  atomicCAS(reinterpret_cast<CudaWord*>(v.t1_dir + key), 0ULL,
            reinterpret_cast<CudaWord>(record));
}

__device__ uint32_t LoadDeviceStatus(const uint32_t* address) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t word;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(word) : "l"(address) : "memory");
  return word;
#else
  const uint32_t word = *static_cast<const volatile uint32_t*>(address);
  __threadfence();
  return word;
#endif
}

// First check device memory only. A successful inline fill or a host push
// completed during the hit pass therefore incurs no PCIe read. On a stall,
// bound the wait even if the server cannot update its heartbeat anymore.
__device__ Error Wait(View v, int key, int s) {
  if (s >= v.num_slots) return kProtocol;
  uint64_t word = LoadWord(v.ready + s);
  if (Key(word) != key) return kProtocol;
  if (GetState(word) == kReady) return kOk;
  if (GetState(word) != kPending) return kProtocol;
  const volatile Mailbox* m = v.mailbox;
  const uint32_t initial = m->heartbeat;
  const uint32_t timeout = m->wait_timeout_ticks;
  const uint32_t stale_limit = m->stale_poll_limit;
  uint32_t last = initial;
  uint32_t idle = 0;
  atomicAdd(reinterpret_cast<CudaWord*>(&v.control->stalls), 1ULL);
  for (;;) {
    if (const uint32_t d = LoadDeviceStatus(&v.control->device_status);
        d != 0) {
      return (d & 0xffu) ? static_cast<Error>(d & 0xffu) : kProtocol;
    }
    if (m->host_status) return kHostFailed;
    const uint64_t current = LoadWord(v.ready + s);
    if (current == Published(word)) {
      atomicAdd(reinterpret_cast<CudaWord*>(&v.control->stall_ticks),
                static_cast<CudaWord>(last - initial));
      return kOk;
    }
    if (current != word) return kProtocol;
    const uint32_t beat = m->heartbeat;
    if (beat - initial >= timeout) return kTimeout;
    if (beat != last) {
      last = beat;
      idle = 0;
    } else if (++idle >= stale_limit) {
      return kHostDead;
    }
    // Match the cadence used to calibrate stale_poll_limit. This also
    // leaves bandwidth for the transfer whose completion we are polling.
#if __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 500;");
#endif
  }
}

__global__ void WaitKernel(View v, int layer, int32_t* slots, int32_t* token) {
  if (token && threadIdx.x == 0) *token = 0;
  for (int e = threadIdx.x; e < v.experts; e += blockDim.x) {
    const int s = slots[e];
    if (s < 0) continue;
    const Error status = Wait(v, layer * v.experts + e, s);
    if (status != kOk) {
      slots[e] = -1;
      Latch(v, status, s);
    }
  }
}

// The wait of a decode step. The plan [hits, misses] is TensorRT's tensor,
// which no kernel may change: the tables that the miss pass and the combine
// read are this kernel's copy of it, in which a miss that did not arrive is
// masked. With `merge`, the misses that arrived join the hits in the first
// table and the second is empty, for a single pass.
__global__ void WaitPlanKernel(View v, int layer, const int32_t* plan,
                               int32_t* tables, bool merge, int32_t* token) {
  if (token && threadIdx.x == 0) *token = 0;
  for (int e = threadIdx.x; e < v.experts; e += blockDim.x) {
    const int hit = plan[e];
    int s = plan[v.experts + e];
    if (s >= 0) {
      const Error status = Wait(v, layer * v.experts + e, s);
      if (status != kOk) {
        Latch(v, status, s);
        s = -1;
      }
    }
    tables[e] = merge && hit < 0 ? s : hit;
    tables[v.experts + e] = merge ? -1 : s;
  }
}

__global__ void MergeKernel(int experts, int32_t* plan) {
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    if (plan[e] < 0) plan[e] = plan[experts + e];
    plan[experts + e] = -1;
  }
}

// The fills of a wave ring the host. An empty wave rings nobody.
__device__ void BankSend(View v) {
  const int count = SendBankFills(v, v.mailbox->fills);
  if (count) Post(v, count, kRequestBank);
}

__global__ void BankPostKernel(View v, int layer, int wave) {
  PostBankWave(v, layer, wave);
  BankSend(v);
}

// One CTA. Its threads empty the tables of the batch (and zero `plan`, the
// [2, experts] plan output that a prefetch does not use for a batch); thread
// 0 then plans, as PlanBank() does on a host, and posts wave 0.
constexpr int kBankPlanThreads = 256;
__global__ void __launch_bounds__(kBankPlanThreads)
    BankPlanKernel(View v, int layer, const int32_t* ids, int64_t pairs,
                   int32_t* token, int32_t* plan) {
  __shared__ BankScratch scratch;
  Control& c = *v.control;
  const int tables = 1 + Waves(v.experts, v.bank_width);
  const int t = threadIdx.x;
  for (int e = t; e < v.experts; e += blockDim.x) {
    for (int i = 0; i < tables; ++i) {
      v.wave_tables[static_cast<int64_t>(i) * v.experts + e] = -1;
    }
    if (plan) plan[e] = plan[v.experts + e] = 0;
  }
  __syncthreads();
  if (t != 0) return;
  if (token) *token = 0;
  if (c.device_status ||
      PlanBank(v, layer, ids, pairs, v.wave_tables, &scratch) < 0) {
    Latch(v, kProtocol, 0);
    for (int64_t i = 0; i < static_cast<int64_t>(tables) * v.experts; ++i) {
      v.wave_tables[i] = -1;
    }
    c.fill_count = c.inline_count = 0;
    return;
  }
  BankSend(v);
}

bool ValidLayer(View v, int layer) {
  return v.control && v.mailbox && layer >= 0 && layer < v.layers;
}

}  // namespace

cudaError_t Preload() {
  cudaFuncAttributes attrs{};
  cudaError_t status = cudaSuccess;
  const auto load = [&](auto kernel) {
    if (status == cudaSuccess) status = cudaFuncGetAttributes(&attrs, kernel);
  };
  load(InitKernel);
  load(RegionsKernel);
  load(DetachKernel);
  load(PlanKernel);
  load(FillKernel);
  load(PushCopyKernel);
  load(PublishKernel);
  load(PublishHostKernel);
  load(ZeroBytesKernel);
  load(WaitKernel);
  load(WaitPlanKernel);
  load(MergeKernel);
  load(BankPlanKernel);
  load(BankPostKernel);
  return status;
}

cudaError_t LaunchInit(View v, cudaStream_t stream) {
  if (!v.control || !v.mailbox || !v.decay || !v.slot_stride ||
      v.slot_stride % 16 ||
      !StorageBytes(v.layers, v.experts, v.num_slots, v.bank_width)) {
    return cudaErrorInvalidValue;
  }
  // Lazy loading can synchronize the entire context. Load all kernels before
  // a cross-stream wait can block its own publisher, even without capture.
  cudaError_t status = Preload();
  if (status != cudaSuccess) return status;
  status = LiteRtNvidiaLutMoePreload();
  if (status != cudaSuccess) return status;
  InitKernel<<<1, 1, 0, stream>>>(v);
  return cudaGetLastError();
}

cudaError_t LaunchSetRegions(View v, uint8_t* dedicated, int n0,
                             uint8_t* borrowed, int nb, bool borrow,
                             cudaStream_t stream, int inline_fill_max) {
  if (!v.control || !dedicated || n0 < v.bank_width || n0 > v.num_slots ||
      nb < 0 || nb > v.num_slots - n0 || (nb && !borrowed) ||
      inline_fill_max < 0 || inline_fill_max > kMaxFills) {
    return cudaErrorInvalidValue;
  }
  RegionsKernel<<<1, 1, 0, stream>>>(v, dedicated, n0, borrowed, nb, borrow,
                                     inline_fill_max);
  return cudaGetLastError();
}

cudaError_t LaunchDetach(View v, int first, int limit, cudaStream_t stream) {
  if (!v.control || first < 0 || first > limit || limit > v.num_slots) {
    return cudaErrorInvalidValue;
  }
  DetachKernel<<<1, 1, 0, stream>>>(v, first, limit);
  return cudaGetLastError();
}

cudaError_t LaunchPlan(View v, int layer, const int32_t* ids, int rows,
                       int top_k, int32_t* plan, cudaStream_t stream,
                       int32_t* token, bool inline_fills) {
  if (!ValidLayer(v, layer) || !ids || !plan || rows < 1 || rows > kCacheRows ||
      top_k < 1 || top_k > v.experts || rows * top_k > kMaxFills ||
      v.experts > kPlanThreads) {
    return cudaErrorInvalidValue;
  }
  // A thread for every expert, in whole warps, and for every route of a
  // decode step.
  uint32_t threads = (static_cast<uint32_t>(v.experts) + 31u) & ~31u;
  if (threads < kRouteLanes) threads = kRouteLanes;
  PlanKernel<<<1, threads, 0, stream>>>(v, layer, ids, rows, top_k, plan,
                                        token, inline_fills);
  return cudaGetLastError();
}

cudaError_t LaunchFill(View v, cudaStream_t stream, int fill_ctas) {
  if (!v.control || !v.fill_arrivals || fill_ctas < 1 ||
      fill_ctas > kMaxFillCtas) {
    return cudaErrorInvalidValue;
  }
  FillKernel<<<static_cast<uint32_t>(fill_ctas), 256, 0, stream>>>(v);
  return cudaGetLastError();
}

cudaError_t LaunchWait(View v, int layer, int32_t* slots, cudaStream_t stream,
                       int32_t* token) {
  if (!ValidLayer(v, layer) || !slots) return cudaErrorInvalidValue;
  WaitKernel<<<1, 256, 0, stream>>>(v, layer, slots, token);
  return cudaGetLastError();
}

cudaError_t LaunchWaitPlan(View v, int layer, const int32_t* plan,
                           int32_t* tables, bool merge, cudaStream_t stream,
                           int32_t* token) {
  if (!ValidLayer(v, layer) || !plan || !tables) return cudaErrorInvalidValue;
  WaitPlanKernel<<<1, 256, 0, stream>>>(v, layer, plan, tables, merge, token);
  return cudaGetLastError();
}

cudaError_t LaunchMerge(View v, int32_t* plan, cudaStream_t stream) {
  if (!plan) return cudaErrorInvalidValue;
  MergeKernel<<<1, 256, 0, stream>>>(v.experts, plan);
  return cudaGetLastError();
}

// A batch alternates between the two halves of its bank: a layer of more
// than one expert needs a bank of at least two slots.
static bool ValidBank(View v) {
  return v.wave_tables && v.bank_width >= (v.experts > 1 ? 2 : 1) &&
         v.experts <= kMaxFills;
}

cudaError_t LaunchBankPlan(View v, int layer, const int32_t* ids, int rows,
                           int top_k, cudaStream_t stream, int32_t* token,
                           int32_t* plan) {
  if (!ValidLayer(v, layer) || !ids || !ValidBank(v) || rows <= kCacheRows ||
      top_k < 1 || top_k > v.experts) {
    return cudaErrorInvalidValue;
  }
  BankPlanKernel<<<1, kBankPlanThreads, 0, stream>>>(
      v, layer, ids, static_cast<int64_t>(rows) * top_k, token, plan);
  return cudaGetLastError();
}

cudaError_t LaunchBankPost(View v, int layer, int wave, cudaStream_t stream) {
  if (!ValidLayer(v, layer) || !ValidBank(v) || wave < 1 ||
      wave >= Waves(v.experts, v.bank_width)) {
    return cudaErrorInvalidValue;
  }
  BankPostKernel<<<1, 1, 0, stream>>>(v, layer, wave);
  return cudaGetLastError();
}

cudaError_t LaunchPush(View v, Fill fill, const void* mapped_src,
                       cudaStream_t stream) {
  if (!v.control || !v.ready || !mapped_src || !v.slot_stride ||
      v.slot_stride % 16 || reinterpret_cast<uintptr_t>(mapped_src) % 16 ||
      fill.slot < 0 || fill.slot >= v.num_slots || fill.key < 0 ||
      fill.key >= v.layers * v.experts || Key(fill.ready_word) != fill.key ||
      GetState(fill.ready_word) != kPending) {
    return cudaErrorInvalidValue;
  }
  const uint64_t count = v.slot_stride / 16;
  uint64_t blocks = (count + 1023u) / 1024u;
  if (blocks < 1u) blocks = 1u;
  if (blocks > 16u) blocks = 16u;
  PushCopyKernel<<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
      v, fill, mapped_src);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;
  PublishKernel<<<1, 1, 0, stream>>>(v, fill);
  return cudaGetLastError();
}

cudaError_t LaunchPublish(View v, Fill fill, cudaStream_t stream) {
  if (fill.slot < 0 || fill.slot >= v.num_slots || fill.key < 0 ||
      fill.key >= v.layers * v.experts || Key(fill.ready_word) != fill.key ||
      GetState(fill.ready_word) != kPending) {
    return cudaErrorInvalidValue;
  }
  PublishKernel<<<1, 1, 0, stream>>>(v, fill);
  return cudaGetLastError();
}

cudaError_t LaunchPublishHost(View v, int key, const uint8_t* mapped_record,
                              cudaStream_t stream) {
  if (key < 0 || key >= v.layers * v.experts || !mapped_record ||
      reinterpret_cast<uintptr_t>(mapped_record) % 16) {
    return cudaErrorInvalidValue;
  }
  PublishHostKernel<<<1, 1, 0, stream>>>(v, key, mapped_record);
  return cudaGetLastError();
}

cudaError_t LaunchZeroBytes(void* dst, size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return cudaSuccess;
  if (!dst) return cudaErrorInvalidValue;
  const size_t elems =
      ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0 && (bytes & 3u) == 0)
          ? bytes / 4
          : bytes;
  size_t blocks = (elems + 255u) / 256u;
  if (blocks > 64u) blocks = 64u;
  ZeroBytesKernel<<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
      static_cast<uint8_t*>(dst), bytes);
  return cudaGetLastError();
}

}  // namespace litert::nvidia::moe_cache
