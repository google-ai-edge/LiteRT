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

// Publish exactly one request per batch. No mapped read-modify-write: all
// control words written by the device have a shadow in device memory.
__device__ void Post(View v, int count) {
  Control& c = *v.control;
  if (count == 0) {
    ++c.bypassed_doorbells;
    return;
  }
  ++c.doorbells;
  v.mailbox->count = count;
  __threadfence_system();
  v.mailbox->request_seq = ++c.request_seq;
  __threadfence_system();
}

__global__ void PlanKernel(View v, int layer, const int32_t* ids, int rows,
                           int top_k, int32_t* plan) {
  Control& c = *v.control;
  c.inline_count = 0;
  if (c.bank_active) {
    AttachRange(v, c.slots[0] - v.bank_width, c.slots[0]);
    c.bank_active = 0;
  }
  if (c.borrow && c.slots[1] && v.list_of[c.slots[0]] < 0) {
    AttachRange(v, c.slots[0], c.slots[0] + c.slots[1]);
  }
  if (c.device_status || !Plan(v, layer, ids, rows, top_k, plan)) {
    Latch(v, kProtocol, 0);
    for (int i = 0; i < 2 * v.experts; ++i) plan[i] = -1;
    return;
  }
  int host_count = 0;
  for (int i = 0; i < c.fill_count; ++i) {
    const Fill f = v.fills[i];
    if (c.fill_count <= c.inline_fill_max && LoadWord(v.t1_dir + f.key)) {
      v.fills[c.inline_count++] = f;
    } else {
      v.mailbox->fills[host_count++] = f;
    }
  }
  c.inline_fills += c.inline_count;
  Post(v, host_count);
}

__device__ void Publish(View v, Fill f) {
  __threadfence();
  atomicCAS(reinterpret_cast<CudaWord*>(v.ready + f.slot),
            f.ready_word, Published(f.ready_word));
}

// A whole record is owned by one CTA. Threads finish their streaming reads
// before the CTA leader releases the ready word. A captured empty fill does
// not read host memory or write any metadata.
__global__ void FillKernel(View v) {
  const Control& c = *v.control;
  for (int i = blockIdx.x; i < c.inline_count; i += gridDim.x) {
    const Fill f = v.fills[i];
    const int region = f.slot >= c.slots[0];
    const int offset = region ? f.slot - c.slots[0] : f.slot;
    auto* out = reinterpret_cast<uint4*>(c.base[region] + offset * v.slot_stride);
    const auto* src = reinterpret_cast<const uint4*>(LoadWord(v.t1_dir + f.key));
    for (uint64_t j = threadIdx.x; j < v.slot_stride / 16; j += blockDim.x) {
      uint4 value;
      asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                   : "l"(src + j) : "memory");
      out[j] = value;
    }
    __syncthreads();
    if (threadIdx.x == 0) Publish(v, f);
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

__global__ void FillInt32Kernel(int32_t* dst, int32_t value, size_t count) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = tid; i < count; i += step) dst[i] = value;
}

__global__ void CopyInt32Kernel(int32_t* dst, const int32_t* src,
                                size_t count) {
  const size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = tid; i < count; i += step) dst[i] = src[i];
}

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

__global__ void WaitKernel(View v, int layer, int32_t* slots) {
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

__global__ void MergeKernel(int experts, int32_t* plan) {
  for (int e = threadIdx.x; e < experts; e += blockDim.x) {
    if (plan[e] < 0) plan[e] = plan[experts + e];
    plan[experts + e] = -1;
  }
}

__device__ void BankPost(View v, int layer, int wave) {
  Control& c = *v.control;
  int32_t* table = v.wave_tables + static_cast<uint64_t>(wave) * v.experts;
  int count = 0;
  for (int e = 0; e < v.experts; ++e) {
    if (c.device_status) table[e] = -1;
    const int s = table[e];
    if (s < 0) continue;
    const int key = layer * v.experts + e;
    const uint64_t pending = ReadyWord(++c.seq, key, kPending);
    v.ready[s] = pending;
    v.mailbox->fills[count++] = {key, s, pending};
  }
  c.bank_fills += count;
  if (count) Post(v, count);
}

__global__ void BankPostKernel(View v, int layer, int wave) {
  BankPost(v, layer, wave);
}

__global__ void BankPlanKernel(View v, int layer, const int32_t* ids,
                               int64_t pairs) {
  Control& c = *v.control;
  const int first = c.slots[0] - v.bank_width;
  if (!c.bank_active) {
    DetachRange(v, first, c.slots[0]);
    c.bank_active = 1;
  }
  // Mark used experts in wave zero, then replace each mark with either its
  // slot in that wave or -1. No changes to decayed frequencies or clocks.
  for (int64_t i = 0; i < pairs; ++i) {
    const int e = ids[i];
    if (e < 0 || e >= v.experts) {
      Latch(v, kProtocol, 0);
      break;
    }
    v.wave_tables[e] = 0;
  }
  int index = 0;
  for (int e = 0; e < v.experts; ++e) {
    if (v.wave_tables[e] < 0) continue;
    v.wave_tables[e] = -1;
    const uint64_t wave = index / v.bank_width;
    v.wave_tables[wave * v.experts + e] = first + index % v.bank_width;
    ++index;
  }
  BankPost(v, layer, 0);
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
  load(FillInt32Kernel);
  load(CopyInt32Kernel);
  load(ZeroBytesKernel);
  load(WaitKernel);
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
                       int top_k, int32_t* plan, cudaStream_t stream) {
  if (!ValidLayer(v, layer) || !ids || !plan || rows < 1 || rows > kCacheRows ||
      top_k < 1 || top_k > v.experts || rows * top_k > kMaxFills) {
    return cudaErrorInvalidValue;
  }
  PlanKernel<<<1, 1, 0, stream>>>(v, layer, ids, rows, top_k, plan);
  return cudaGetLastError();
}

cudaError_t LaunchFill(View v, cudaStream_t stream) {
  if (!v.control) return cudaErrorInvalidValue;
  FillKernel<<<8, 256, 0, stream>>>(v);
  return cudaGetLastError();
}

cudaError_t LaunchWait(View v, int layer, int32_t* slots, cudaStream_t stream) {
  if (!ValidLayer(v, layer) || !slots) return cudaErrorInvalidValue;
  WaitKernel<<<1, 256, 0, stream>>>(v, layer, slots);
  return cudaGetLastError();
}

cudaError_t LaunchMerge(View v, int32_t* plan, cudaStream_t stream) {
  if (!plan) return cudaErrorInvalidValue;
  MergeKernel<<<1, 256, 0, stream>>>(v.experts, plan);
  return cudaGetLastError();
}

cudaError_t LaunchBankPlan(View v, int layer, const int32_t* ids, int rows,
                           int top_k, cudaStream_t stream) {
  if (!ValidLayer(v, layer) || !ids || !v.wave_tables || rows <= kCacheRows ||
      top_k < 1 || top_k > v.experts || v.bank_width < 1) {
    return cudaErrorInvalidValue;
  }
  const size_t waves = (v.experts + v.bank_width - 1) / v.bank_width;
  const size_t total = waves * static_cast<size_t>(v.experts);
  size_t blocks = (total + 255u) / 256u;
  if (blocks < 1u) blocks = 1u;
  if (blocks > 32u) blocks = 32u;
  FillInt32Kernel<<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
      v.wave_tables, -1, total);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  BankPlanKernel<<<1, 1, 0, stream>>>(v, layer, ids,
                                     static_cast<int64_t>(rows) * top_k);
  return cudaGetLastError();
}

cudaError_t LaunchBankPost(View v, int layer, int wave, cudaStream_t stream) {
  if (!ValidLayer(v, layer) || v.bank_width < 1 || wave < 0 ||
      wave >= (v.experts + v.bank_width - 1) / v.bank_width) {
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

cudaError_t LaunchCopyInt32(int32_t* dst, const int32_t* src, size_t count,
                            cudaStream_t stream) {
  if (count == 0) return cudaSuccess;
  if (!dst || !src) return cudaErrorInvalidValue;
  size_t blocks = (count + 255u) / 256u;
  if (blocks > 32u) blocks = 32u;
  CopyInt32Kernel<<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
      dst, src, count);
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
