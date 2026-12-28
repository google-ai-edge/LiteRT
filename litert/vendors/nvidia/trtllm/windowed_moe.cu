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

#include "litert/vendors/nvidia/trtllm/windowed_moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>

#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"

namespace {

constexpr int32_t kRouterThreads = 512;
constexpr int32_t kProtSetSize = 1024;
constexpr uint32_t kProtSetMask = kProtSetSize - 1;
constexpr int32_t kMaxRows = 4096;
constexpr int32_t kComputeThreads = 128;  // 4 warps per block
constexpr int32_t kWarpsPerBlock = kComputeThreads / 32;

struct RouterKernelArgs {
  int32_t rows;
  int32_t experts;
  int32_t window;
  int32_t combine;
  // Not 0: the result of the scan is dropped and every slot keeps its expert.
  int32_t freeze;
  int32_t initial_ids[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];
};

struct MoeComputeArgs {
  int32_t experts;
  int32_t window;
  int32_t latent;
  int32_t ffw;
  int32_t weight_bits;
  float zero_point_offset;
  int32_t record_stride;
  int32_t gate_offset;
  int32_t down_offset;
  int32_t gate_scale_offset;
  int32_t down_scale_offset;
  // Format 2 resident scale table (null for format 1: scales live in record).
  const uint8_t* resident_scales;
  uint32_t scale_entry_bytes;
};

struct RouterSharedMem {
  int32_t ids[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];  // 1024 B
  int32_t prot_set[kProtSetSize];                   // 4096 B
  float best_key[kRouterThreads];                   // 2048 B
  int32_t best_id[kRouterThreads];                  // 2048 B
  float u[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];      // 1024 B
  float max_u;                                      // 4 B
  float sum_exp;                                    // 4 B
  int32_t changed;                                  // 4 B
  uint32_t step;                                    // 4 B
  // How many wanted ids the post changed, and the highest slot of them: the
  // slot, if it is one.
  int32_t changed_count;                            // 4 B
  int32_t changed_slot;                             // 4 B
};

static_assert(sizeof(RouterSharedMem) <= 16384,
              "Router kernel shared memory must be constant and <= 16 KiB");

size_t AlignUp256(size_t value) { return (value + 255u) & ~size_t{255u}; }

struct WorkspaceLayout {
  size_t plan_offset = 0;
  size_t hidden_offset = 0;
  size_t z_acc_offset = 0;
  size_t total_bytes = 0;
};

WorkspaceLayout ComputeWorkspaceLayout(
    const LiteRtNvidiaWindowedMoeShape& shape) {
  WorkspaceLayout wl;
  // Allocate (window + 1) uint32 entries per row: [0..window-1] hold slot plan
  // codes and [window] holds the GPU-cached device_status failure flag so
  // compute grids never poll volatile PCIe-mapped mailbox memory.
  const size_t plan_bytes = static_cast<size_t>(shape.rows) *
                            static_cast<size_t>(shape.window + 1) *
                            sizeof(uint32_t);
  const size_t hidden_bytes = static_cast<size_t>(shape.window) *
                              static_cast<size_t>(shape.ffw) * sizeof(float);
  const size_t z_acc_bytes = static_cast<size_t>(shape.latent) * sizeof(float);
  wl.plan_offset = 0;
  wl.hidden_offset = AlignUp256(plan_bytes);
  wl.z_acc_offset = wl.hidden_offset + AlignUp256(hidden_bytes);
  wl.total_bytes = wl.z_acc_offset + AlignUp256(z_acc_bytes);
  return wl;
}

template <typename T>
__device__ __forceinline__ float LoadFloat(const T* ptr, size_t idx);

template <>
__device__ __forceinline__ float LoadFloat<float>(const float* ptr,
                                                  size_t idx) {
  return ptr[idx];
}

template <>
__device__ __forceinline__ float LoadFloat<__half>(const __half* ptr,
                                                   size_t idx) {
  return __half2float(ptr[idx]);
}

template <>
__device__ __forceinline__ float LoadFloat<__nv_bfloat16>(
    const __nv_bfloat16* ptr, size_t idx) {
  return __bfloat162float(ptr[idx]);
}

template <typename T>
__device__ __forceinline__ void StoreFloat(T* ptr, size_t idx, float value);

template <>
__device__ __forceinline__ void StoreFloat<float>(float* ptr, size_t idx,
                                                  float value) {
  ptr[idx] = value;
}

template <>
__device__ __forceinline__ void StoreFloat<__half>(__half* ptr, size_t idx,
                                                   float value) {
  ptr[idx] = __float2half(value);
}

template <>
__device__ __forceinline__ void StoreFloat<__nv_bfloat16>(__nv_bfloat16* ptr,
                                                          size_t idx,
                                                          float value) {
  ptr[idx] = __float2bfloat16(value);
}

__device__ __forceinline__ float LoadLittleEndianFp16(const uint8_t* ptr,
                                                      size_t index) {
  const size_t byte_off = index * 2u;
  const uint16_t raw = static_cast<uint16_t>(ptr[byte_off]) |
                       (static_cast<uint16_t>(ptr[byte_off + 1u]) << 8);
  return __half2float(__ushort_as_half(raw));
}

// Base pointer of the scales of one expert: the record itself in format 1, or
// expert `raw_id`'s entry in the resident scale table in format 2.
__device__ __forceinline__ const uint8_t* ScaleBase(const MoeComputeArgs& args,
                                                    const uint8_t* rec,
                                                    int32_t raw_id) {
  if (args.resident_scales == nullptr) return rec;
  int32_t id = raw_id;
  if (id < 0) id = 0;
  if (id >= args.experts) id = args.experts - 1;
  return args.resident_scales +
         static_cast<size_t>(id) * static_cast<size_t>(args.scale_entry_bytes);
}

__device__ __forceinline__ bool IsInProtectedSet(const int32_t* set,
                                                 int32_t id) {
  uint32_t h = (static_cast<uint32_t>(id) * 2654435761u) >> 22;
  for (;;) {
    const int32_t cur = set[h];
    if (cur == -1) return false;
    if (cur == id) return true;
    h = (h + 1u) & kProtSetMask;
  }
}

__device__ __forceinline__ bool IsBetterCandidate(float key_a, int32_t id_a,
                                                  float key_b, int32_t id_b) {
  if (id_b < 0) return false;
  if (id_a < 0) return true;
  if (key_b > key_a) return true;
  if (key_b == key_a && id_b < id_a) return true;
  return false;
}

__device__ __forceinline__ float WarpSum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Single-block router-select kernel: 512 threads, constant shared memory
// independent of E, exact match to WindowedRouterSelect.
template <typename LogitT>
__global__ void WindowedRouterSelectKernel(
    RouterKernelArgs args, volatile LiteRtNvidiaMoeStreamMailbox* mailbox,
    LiteRtNvidiaMoeStreamShadow* shadow, uint64_t* device_ready,
    const LogitT* __restrict__ logits,
    const int32_t* __restrict__ state_in, int32_t* __restrict__ state_out,
    int32_t* __restrict__ trace, float* __restrict__ weights) {
  __shared__ RouterSharedMem smem;

  const int32_t t = static_cast<int32_t>(threadIdx.x);
  const int32_t K = args.window;
  const int32_t E = args.experts;

  // Step 1: read all state_in before writing anything to state_out (in-place).
  if (t == 0) {
    smem.step = static_cast<uint32_t>(state_in[K]);
  }
  __syncthreads();

  if (t < K) {
    int32_t id = (smem.step == 0u) ? args.initial_ids[t] : state_in[t];
    if (id < 0) id = 0;
    if (id >= E) id = E - 1;
    smem.ids[t] = id;
  }
  __syncthreads();

  for (int32_t r = 0; r < args.rows; ++r) {
    // Clear 1024-entry open-addressing hash set (2 entries per thread).
    smem.prot_set[t] = -1;
    smem.prot_set[t + kRouterThreads] = -1;
    __syncthreads();

    const uint32_t slot = smem.step % static_cast<uint32_t>(K);
    if (t == 0) {
      for (int32_t i = 0; i < K; ++i) {
        if (static_cast<uint32_t>(i) == slot) continue;
        const int32_t key = smem.ids[i];
        uint32_t h = (static_cast<uint32_t>(key) * 2654435761u) >> 22;
        for (;;) {
          const int32_t cur = smem.prot_set[h];
          if (cur == -1 || cur == key) {
            smem.prot_set[h] = key;
            break;
          }
          h = (h + 1u) & kProtSetMask;
        }
      }
    }
    __syncthreads();

    // Strided scan over all E experts in 32-bit index arithmetic.
    const LogitT* row_logits =
        logits + static_cast<size_t>(r) * static_cast<size_t>(E);
    int32_t local_id = -1;
    float local_key = -INFINITY;
    const uint32_t uE = static_cast<uint32_t>(E);
    for (uint32_t ue = static_cast<uint32_t>(t); ue < uE;
         ue += static_cast<uint32_t>(kRouterThreads)) {
      const int32_t e = static_cast<int32_t>(ue);
      if (IsInProtectedSet(smem.prot_set, e)) continue;
      float key = LoadFloat(row_logits, static_cast<size_t>(e));
      if (isnan(key)) key = -INFINITY;
      if (local_id < 0 || key > local_key) {
        local_id = e;
        local_key = key;
      }
    }
    smem.best_id[t] = local_id;
    smem.best_key[t] = local_key;
    __syncthreads();

    // Block reduction ordered by (key descending, id ascending).
    for (int32_t stride = kRouterThreads / 2; stride > 0; stride >>= 1) {
      if (t < stride) {
        if (IsBetterCandidate(smem.best_key[t], smem.best_id[t],
                              smem.best_key[t + stride],
                              smem.best_id[t + stride])) {
          smem.best_key[t] = smem.best_key[t + stride];
          smem.best_id[t] = smem.best_id[t + stride];
        }
      }
      __syncthreads();
    }

    if (t == 0 && args.freeze == 0) {
      smem.ids[slot] = smem.best_id[0];
    }
    __syncthreads();

    // Gather post-update window logits.
    if (t < K) {
      smem.u[t] =
          LoadFloat(row_logits, static_cast<size_t>(smem.ids[t]));
    }
    __syncthreads();

    // Compute combine weights in fp32.
    float* w_row = weights + static_cast<size_t>(r) * static_cast<size_t>(K);
    if (args.combine == 2) {
      if (t < K) {
        w_row[t] = 1.0f / (1.0f + expf(-smem.u[t]));
      }
    } else {
      if (t == 0) {
        float m = smem.u[0];
        for (int32_t k = 1; k < K; ++k) {
          if (smem.u[k] > m) m = smem.u[k];
        }
        smem.max_u = m;
      }
      __syncthreads();
      const float max_u = smem.max_u;
      if (t < K) {
        smem.best_key[t] = expf(smem.u[t] - max_u);
      }
      __syncthreads();
      if (t == 0) {
        float sum = 0.0f;
        for (int32_t k = 0; k < K; ++k) {
          sum += smem.best_key[k];
        }
        smem.sum_exp = sum;
      }
      __syncthreads();
      if (t < K) {
        if (args.combine == 1) {
          w_row[t] = smem.best_key[t] / smem.sum_exp;
        } else {
          w_row[t] = expf(0.5f * (smem.u[t] - max_u)) / sqrtf(smem.sum_exp);
        }
      }
    }

    const uint32_t next_step = smem.step + 1u;
    int32_t* trace_row =
        trace + static_cast<size_t>(r) * static_cast<size_t>(K + 1);
    if (t < K) {
      trace_row[t] = smem.ids[t];
    }
    if (t == 0) {
      trace_row[K] = static_cast<int32_t>(next_step);
      smem.step = next_step;
    }
    __syncthreads();
  }

  // Write final state_out.
  if (t < K) {
    state_out[t] = smem.ids[t];
  }
  if (t == 0) {
    state_out[K] = static_cast<int32_t>(smem.step);
  }

  // Decode prefetch doorbell for T == 1 when bound to a stream group. The
  // doorbell says which slot changed when it is one, so that the host reads
  // one wanted id instead of the window.
  if (args.rows == 1 && mailbox != nullptr && shadow != nullptr) {
    if (t == 0) {
      smem.changed = 0;
      smem.changed_count = 0;
      smem.changed_slot = -1;
    }
    __syncthreads();
    if (t < K) {
      if (MoeStreamPostSlotReady(mailbox, shadow, device_ready,
                                 static_cast<uint32_t>(t), smem.ids[t])) {
        atomicOr(&smem.changed, 1);
        atomicAdd(&smem.changed_count, 1);
        atomicMax(&smem.changed_slot, t);
      }
    }
    __syncthreads();
    if (t == 0) {
      MoeStreamRingHinted(
          mailbox, shadow, smem.changed, smem.step, /*primary=*/1,
          MoeStreamHintCode(static_cast<uint32_t>(smem.changed_count),
                            static_cast<uint32_t>(smem.changed_slot)));
    }
  }
}

// Launch 1 (per row): post all K wanted ids (idempotent), ring if any changed,
// and acquire the K - 1 resident slots in parallel.
__global__ void WindowedMoeResidentsGateKernel(
    volatile LiteRtNvidiaMoeStreamMailbox* mailbox,
    LiteRtNvidiaMoeStreamShadow* shadow, uint64_t* device_ready,
    const uint64_t* host_ready, const int32_t* __restrict__ trace_row,
    uint32_t* __restrict__ plan_row, int32_t experts, int32_t window,
    int32_t primary_post) {
  __shared__ uint32_t s_plan[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];
  __shared__ uint32_t s_stalls[LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS];
  __shared__ int32_t s_changed;
  // How many wanted ids the post changed, and the highest slot of them.
  __shared__ int32_t s_changed_count;
  __shared__ int32_t s_changed_slot;

  const uint32_t k = static_cast<uint32_t>(threadIdx.x);
  if (k == 0u) {
    s_changed = 0;
    s_changed_count = 0;
    s_changed_slot = -1;
  }
  __syncthreads();

  int32_t id = trace_row[k];
  if (id < 0) id = 0;
  if (id >= experts) id = experts - 1;
  const uint32_t step = static_cast<uint32_t>(trace_row[window]);
  const uint32_t slot_t = (step - 1u) % static_cast<uint32_t>(window);

  if (MoeStreamPostSlotReady(mailbox, shadow, device_ready, k, id)) {
    atomicOr(&s_changed, 1);
    atomicAdd(&s_changed_count, 1);
    atomicMax(&s_changed_slot, static_cast<int32_t>(k));
  }
  __syncthreads();

  if (k == 0u) {
    MoeStreamRingHinted(
        mailbox, shadow, s_changed, step, primary_post,
        MoeStreamHintCode(static_cast<uint32_t>(s_changed_count),
                          static_cast<uint32_t>(s_changed_slot)));
  }
  __syncthreads();

  uint32_t ticks = 0u;
  uint32_t phys = k;
  uint32_t p = kLiteRtNvidiaMoeStreamPlanDeferred;
  if (k != slot_t) {
    // A record that the ready table says is on the device ring is acquired
    // without a load of the mailbox.
    p = MoeStreamAcquireEx(mailbox, shadow, device_ready, host_ready, k, id,
                           &ticks, &phys);
  }
  s_plan[k] = p;
  s_stalls[k] = ticks;
  plan_row[k] = MoeStreamPackPlan(p, phys);
  __syncthreads();

  if (k == 0u) {
    // The status and the statistics go through the shadow: no load of the
    // mailbox, which is host memory.
    MoeStreamCommitShadowed(mailbox, shadow, s_plan, s_stalls,
                            static_cast<uint32_t>(window));
    plan_row[window] =
        (MoeStreamDeviceStatus(mailbox, shadow) != 0u) ? 1u : 0u;
  }
}

// Launch 3 (per row): acquire only the arriving slot `slot_t` under bounded
// wait, and commit its status/stats.
__global__ void WindowedMoeArrivingGateKernel(
    volatile LiteRtNvidiaMoeStreamMailbox* mailbox,
    LiteRtNvidiaMoeStreamShadow* shadow, const uint64_t* device_ready,
    const uint64_t* host_ready, const int32_t* __restrict__ trace_row,
    uint32_t* __restrict__ plan_row, int32_t experts, int32_t window) {
  const uint32_t step = static_cast<uint32_t>(trace_row[window]);
  const uint32_t slot_t = (step - 1u) % static_cast<uint32_t>(window);
  int32_t id = trace_row[slot_t];
  if (id < 0) id = 0;
  if (id >= experts) id = experts - 1;

  uint32_t ticks = 0u;
  uint32_t phys = slot_t;
  const uint32_t p = MoeStreamAcquireEx(mailbox, shadow, device_ready,
                                        host_ready, slot_t, id, &ticks, &phys);
  plan_row[slot_t] = MoeStreamPackPlan(p, phys);
  MoeStreamCommitSlotShadowed(mailbox, shadow, slot_t, p, ticks);
  plan_row[window] = (MoeStreamDeviceStatus(mailbox, shadow) != 0u) ? 1u : 0u;
}

__device__ __forceinline__ float DotPacked2RowU32(const uint32_t* w32,
                                                  const float* x,
                                                  int32_t num_words,
                                                  int32_t lane, float zp) {
  float dot = 0.0f;
  for (int32_t wi = lane; wi < num_words; wi += 32) {
    const uint32_t packed = w32[wi];
    const int32_t base = wi << 4;
    const float4 x0 = *reinterpret_cast<const float4*>(x + base);
    const float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(x + base + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(x + base + 12);
    dot = fmaf(x0.x, static_cast<float>(packed & 3u) - zp, dot);
    dot = fmaf(x0.y, static_cast<float>((packed >> 2) & 3u) - zp, dot);
    dot = fmaf(x0.z, static_cast<float>((packed >> 4) & 3u) - zp, dot);
    dot = fmaf(x0.w, static_cast<float>((packed >> 6) & 3u) - zp, dot);
    dot = fmaf(x1.x, static_cast<float>((packed >> 8) & 3u) - zp, dot);
    dot = fmaf(x1.y, static_cast<float>((packed >> 10) & 3u) - zp, dot);
    dot = fmaf(x1.z, static_cast<float>((packed >> 12) & 3u) - zp, dot);
    dot = fmaf(x1.w, static_cast<float>((packed >> 14) & 3u) - zp, dot);
    dot = fmaf(x2.x, static_cast<float>((packed >> 16) & 3u) - zp, dot);
    dot = fmaf(x2.y, static_cast<float>((packed >> 18) & 3u) - zp, dot);
    dot = fmaf(x2.z, static_cast<float>((packed >> 20) & 3u) - zp, dot);
    dot = fmaf(x2.w, static_cast<float>((packed >> 22) & 3u) - zp, dot);
    dot = fmaf(x3.x, static_cast<float>((packed >> 24) & 3u) - zp, dot);
    dot = fmaf(x3.y, static_cast<float>((packed >> 26) & 3u) - zp, dot);
    dot = fmaf(x3.z, static_cast<float>((packed >> 28) & 3u) - zp, dot);
    dot = fmaf(x3.w, static_cast<float>((packed >> 30) & 3u) - zp, dot);
  }
  return dot;
}

__device__ __forceinline__ float DotPacked2RowU16(const uint16_t* w16,
                                                  const float* x,
                                                  int32_t num_u16, int32_t lane,
                                                  float zp) {
  float dot = 0.0f;
  for (int32_t wi = lane; wi < num_u16; wi += 32) {
    const uint32_t packed = static_cast<uint32_t>(w16[wi]);
    const int32_t base = wi << 3;
    const float4 x0 = *reinterpret_cast<const float4*>(x + base);
    const float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
    dot = fmaf(x0.x, static_cast<float>(packed & 3u) - zp, dot);
    dot = fmaf(x0.y, static_cast<float>((packed >> 2) & 3u) - zp, dot);
    dot = fmaf(x0.z, static_cast<float>((packed >> 4) & 3u) - zp, dot);
    dot = fmaf(x0.w, static_cast<float>((packed >> 6) & 3u) - zp, dot);
    dot = fmaf(x1.x, static_cast<float>((packed >> 8) & 3u) - zp, dot);
    dot = fmaf(x1.y, static_cast<float>((packed >> 10) & 3u) - zp, dot);
    dot = fmaf(x1.z, static_cast<float>((packed >> 12) & 3u) - zp, dot);
    dot = fmaf(x1.w, static_cast<float>((packed >> 14) & 3u) - zp, dot);
  }
  return dot;
}

__device__ __forceinline__ float DotPacked4RowU32(const uint32_t* w32,
                                                  const float* x,
                                                  int32_t num_words,
                                                  int32_t lane, float zp) {
  float dot = 0.0f;
  for (int32_t wi = lane; wi < num_words; wi += 32) {
    const uint32_t packed = w32[wi];
    const int32_t base = wi << 3;
    const float4 x0 = *reinterpret_cast<const float4*>(x + base);
    const float4 x1 = *reinterpret_cast<const float4*>(x + base + 4);
    dot = fmaf(x0.x, static_cast<float>(packed & 15u) - zp, dot);
    dot = fmaf(x0.y, static_cast<float>((packed >> 4) & 15u) - zp, dot);
    dot = fmaf(x0.z, static_cast<float>((packed >> 8) & 15u) - zp, dot);
    dot = fmaf(x0.w, static_cast<float>((packed >> 12) & 15u) - zp, dot);
    dot = fmaf(x1.x, static_cast<float>((packed >> 16) & 15u) - zp, dot);
    dot = fmaf(x1.y, static_cast<float>((packed >> 20) & 15u) - zp, dot);
    dot = fmaf(x1.z, static_cast<float>((packed >> 24) & 15u) - zp, dot);
    dot = fmaf(x1.w, static_cast<float>((packed >> 28) & 15u) - zp, dot);
  }
  return dot;
}

// Gate projection + SiLU for either residents (`arriving_only == false`,
// grid.y == K) or arriving slot (`arriving_only == true`, grid.y == 1).
// Never touches PCIe-mapped mailbox memory; reads GPU-cached plan_row[window].
template <typename ActT, int WeightBits, bool ArrivingOnly>
__global__ void WindowedMoeGateComputeKernel(
    MoeComputeArgs args, const uint8_t* __restrict__ host_ring,
    const uint8_t* __restrict__ device_ring, const ActT* __restrict__ z_in_row,
    const int32_t* __restrict__ trace_row,
    const float* __restrict__ weights_row, const uint32_t* __restrict__ plan_row,
    float* __restrict__ hidden, bool use_smem_z) {
  extern __shared__ float s_z[];
  if (plan_row[args.window] != 0u) return;

  const uint32_t step = static_cast<uint32_t>(trace_row[args.window]);
  const uint32_t slot_t = (step - 1u) % static_cast<uint32_t>(args.window);
  const uint32_t k = ArrivingOnly ? slot_t : static_cast<uint32_t>(blockIdx.y);
  if (!ArrivingOnly && k == slot_t) return;
  if (weights_row[k] == 0.0f) return;

  const uint32_t raw_plan = plan_row[k];
  const uint32_t p = MoeStreamPlanCode(raw_plan);
  if (p >= kLiteRtNvidiaMoeStreamPlanErrorBase) return;
  const uint32_t phys = MoeStreamPlanPhys(raw_plan);

  const int32_t L = args.latent;
  if (use_smem_z) {
    for (int32_t l = static_cast<int32_t>(threadIdx.x); l < L;
         l += kComputeThreads) {
      s_z[l] = LoadFloat(z_in_row, static_cast<size_t>(l));
    }
    __syncthreads();
  }

  const uint8_t* ring =
      (p == kLiteRtNvidiaMoeStreamPlanDevice && device_ring != nullptr)
          ? device_ring
          : host_ring;
  const uint8_t* rec =
      ring +
      static_cast<size_t>(phys) * static_cast<size_t>(args.record_stride);

  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t f = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (f >= args.ffw) return;

  const float zp = args.zero_point_offset;
  const size_t row_bytes =
      static_cast<size_t>(L) * static_cast<size_t>(WeightBits) / 8u;
  const uint8_t* w_row =
      rec + args.gate_offset + static_cast<size_t>(f) * row_bytes;

  float dot = 0.0f;
  const bool u32_aligned =
      use_smem_z && ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u);
  if constexpr (WeightBits == 2) {
    if (u32_aligned) {
      dot = DotPacked2RowU32(reinterpret_cast<const uint32_t*>(w_row), s_z,
                             L >> 4, lane, zp);
    } else {
      for (int32_t l = lane * 4; l < L; l += 128) {
        const uint8_t byte = w_row[l >> 2];
        const float c0 = static_cast<float>(byte & 3u) - zp;
        const float c1 = static_cast<float>((byte >> 2) & 3u) - zp;
        const float c2 = static_cast<float>((byte >> 4) & 3u) - zp;
        const float c3 = static_cast<float>((byte >> 6) & 3u) - zp;
        dot += LoadFloat(z_in_row, static_cast<size_t>(l + 0)) * c0;
        dot += LoadFloat(z_in_row, static_cast<size_t>(l + 1)) * c1;
        dot += LoadFloat(z_in_row, static_cast<size_t>(l + 2)) * c2;
        dot += LoadFloat(z_in_row, static_cast<size_t>(l + 3)) * c3;
      }
    }
  } else {
    if (u32_aligned) {
      dot = DotPacked4RowU32(reinterpret_cast<const uint32_t*>(w_row), s_z,
                             L >> 3, lane, zp);
    } else {
      for (int32_t l = lane * 2; l < L; l += 64) {
        const uint8_t byte = w_row[l >> 1];
        const float c0 = static_cast<float>(byte & 15u) - zp;
        const float c1 = static_cast<float>((byte >> 4) & 15u) - zp;
        dot += LoadFloat(z_in_row, static_cast<size_t>(l + 0)) * c0;
        dot += LoadFloat(z_in_row, static_cast<size_t>(l + 1)) * c1;
      }
    }
  }

  dot = WarpSum(dot);
  if (lane == 0) {
    const uint8_t* scale_base = ScaleBase(args, rec, trace_row[k]);
    const float scale = LoadLittleEndianFp16(
        scale_base + args.gate_scale_offset, static_cast<size_t>(f));
    const float x = dot * scale;
    hidden[static_cast<size_t>(k) * static_cast<size_t>(args.ffw) +
           static_cast<size_t>(f)] = x / (1.0f + expf(-x));
  }
}

// Launch 2 down projection: 1 block per output latent dim `l` (L blocks total),
// 4 warps per block cooperating across K experts with deterministic shared-mem
// reduction and coalesced 16/32-bit packed loads. Zero PCIe mailbox reads.
template <int WeightBits>
__global__ void WindowedMoeResidentsDownKernel(
    MoeComputeArgs args, const uint8_t* __restrict__ host_ring,
    const uint8_t* __restrict__ device_ring,
    const int32_t* __restrict__ trace_row,
    const float* __restrict__ weights_row, const uint32_t* __restrict__ plan_row,
    const float* __restrict__ hidden, float* __restrict__ z_acc) {
  __shared__ float s_warp_acc[kWarpsPerBlock];
  __shared__ int32_t s_any_error;

  const int32_t l = static_cast<int32_t>(blockIdx.x);
  if (l >= args.latent) return;
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);

  if (plan_row[args.window] != 0u) {
    if (threadIdx.x == 0) z_acc[l] = 0.0f;
    return;
  }

  if (threadIdx.x == 0) s_any_error = 0;
  __syncthreads();

  const uint32_t step = static_cast<uint32_t>(trace_row[args.window]);
  const uint32_t slot_t = (step - 1u) % static_cast<uint32_t>(args.window);
  const int32_t F = args.ffw;
  const float zp = args.zero_point_offset;
  const size_t row_bytes =
      static_cast<size_t>(F) * static_cast<size_t>(WeightBits) / 8u;

  float acc = 0.0f;
  for (int32_t k = warp; k < args.window; k += kWarpsPerBlock) {
    if (static_cast<uint32_t>(k) == slot_t) continue;
    const float weight = weights_row[k];
    if (weight == 0.0f) continue;
    const uint32_t raw_plan = plan_row[k];
    const uint32_t p = MoeStreamPlanCode(raw_plan);
    if (p >= kLiteRtNvidiaMoeStreamPlanErrorBase) {
      if (lane == 0) s_any_error = 1;
      break;
    }
    const uint32_t phys = MoeStreamPlanPhys(raw_plan);
    const uint8_t* ring =
        (p == kLiteRtNvidiaMoeStreamPlanDevice && device_ring != nullptr)
            ? device_ring
            : host_ring;
    const uint8_t* rec =
        ring +
        static_cast<size_t>(phys) * static_cast<size_t>(args.record_stride);
    const uint8_t* w_row =
        rec + args.down_offset + static_cast<size_t>(l) * row_bytes;
    const float* h_row =
        hidden + static_cast<size_t>(k) * static_cast<size_t>(F);

    float dot = 0.0f;
    if constexpr (WeightBits == 2) {
      if ((reinterpret_cast<uintptr_t>(w_row) & 1u) == 0u) {
        dot = DotPacked2RowU16(reinterpret_cast<const uint16_t*>(w_row), h_row,
                               F >> 3, lane, zp);
      } else {
        for (int32_t f = lane * 4; f < F; f += 128) {
          const uint8_t byte = w_row[f >> 2];
          const float c0 = static_cast<float>(byte & 3u) - zp;
          const float c1 = static_cast<float>((byte >> 2) & 3u) - zp;
          const float c2 = static_cast<float>((byte >> 4) & 3u) - zp;
          const float c3 = static_cast<float>((byte >> 6) & 3u) - zp;
          dot += h_row[f + 0] * c0;
          dot += h_row[f + 1] * c1;
          dot += h_row[f + 2] * c2;
          dot += h_row[f + 3] * c3;
        }
      }
    } else {
      if ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
        dot = DotPacked4RowU32(reinterpret_cast<const uint32_t*>(w_row), h_row,
                               F >> 3, lane, zp);
      } else {
        for (int32_t f = lane * 2; f < F; f += 64) {
          const uint8_t byte = w_row[f >> 1];
          const float c0 = static_cast<float>(byte & 15u) - zp;
          const float c1 = static_cast<float>((byte >> 4) & 15u) - zp;
          dot += h_row[f + 0] * c0;
          dot += h_row[f + 1] * c1;
        }
      }
    }
    dot = WarpSum(dot);
    if (lane == 0) {
      const uint8_t* scale_base = ScaleBase(args, rec, trace_row[k]);
      const float scale = LoadLittleEndianFp16(
          scale_base + args.down_scale_offset, static_cast<size_t>(l));
      acc += weight * (dot * scale);
    }
  }

  if (lane == 0) {
    s_warp_acc[warp] = acc;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    if (s_any_error != 0) {
      z_acc[l] = 0.0f;
    } else {
      float total = 0.0f;
      for (int w = 0; w < kWarpsPerBlock; ++w) total += s_warp_acc[w];
      z_acc[l] = total;
    }
  }
}

// Launch 4 down projection + final output store: adds the arriving slot `slot_t`
// onto `z_acc` and writes `z_out_row`. On ANY failure (plan_row[window] != 0 or
// plan_row[slot_t] >= 16), writes zeros and reads no ring memory (Invariant I6).
template <typename ActT, int WeightBits>
__global__ void WindowedMoeArrivingDownStoreKernel(
    MoeComputeArgs args, const uint8_t* __restrict__ host_ring,
    const uint8_t* __restrict__ device_ring,
    const int32_t* __restrict__ trace_row,
    const float* __restrict__ weights_row, const uint32_t* __restrict__ plan_row,
    const float* __restrict__ hidden, const float* __restrict__ z_acc,
    ActT* __restrict__ z_out_row) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t l = static_cast<int32_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (l >= args.latent) return;

  const uint32_t step = static_cast<uint32_t>(trace_row[args.window]);
  const uint32_t slot_t = (step - 1u) % static_cast<uint32_t>(args.window);
  const uint32_t raw_plan = plan_row[slot_t];
  const uint32_t p = MoeStreamPlanCode(raw_plan);
  if (plan_row[args.window] != 0u || p >= kLiteRtNvidiaMoeStreamPlanErrorBase) {
    if (lane == 0) {
      StoreFloat(z_out_row, static_cast<size_t>(l), 0.0f);
    }
    return;
  }
  const uint32_t phys = MoeStreamPlanPhys(raw_plan);

  float acc = (args.window > 1) ? z_acc[l] : 0.0f;
  const float weight = weights_row[slot_t];
  if (weight != 0.0f) {
    const int32_t F = args.ffw;
    const float zp = args.zero_point_offset;
    const size_t row_bytes =
        static_cast<size_t>(F) * static_cast<size_t>(WeightBits) / 8u;
    const uint8_t* ring =
        (p == kLiteRtNvidiaMoeStreamPlanDevice && device_ring != nullptr)
            ? device_ring
            : host_ring;
    const uint8_t* rec =
        ring +
        static_cast<size_t>(phys) * static_cast<size_t>(args.record_stride);
    const uint8_t* w_row =
        rec + args.down_offset + static_cast<size_t>(l) * row_bytes;
    const float* h_row =
        hidden + static_cast<size_t>(slot_t) * static_cast<size_t>(F);

    float dot = 0.0f;
    if constexpr (WeightBits == 2) {
      if ((reinterpret_cast<uintptr_t>(w_row) & 1u) == 0u) {
        dot = DotPacked2RowU16(reinterpret_cast<const uint16_t*>(w_row), h_row,
                               F >> 3, lane, zp);
      } else {
        for (int32_t f = lane * 4; f < F; f += 128) {
          const uint8_t byte = w_row[f >> 2];
          const float c0 = static_cast<float>(byte & 3u) - zp;
          const float c1 = static_cast<float>((byte >> 2) & 3u) - zp;
          const float c2 = static_cast<float>((byte >> 4) & 3u) - zp;
          const float c3 = static_cast<float>((byte >> 6) & 3u) - zp;
          dot += h_row[f + 0] * c0;
          dot += h_row[f + 1] * c1;
          dot += h_row[f + 2] * c2;
          dot += h_row[f + 3] * c3;
        }
      }
    } else {
      if ((reinterpret_cast<uintptr_t>(w_row) & 3u) == 0u) {
        dot = DotPacked4RowU32(reinterpret_cast<const uint32_t*>(w_row), h_row,
                               F >> 3, lane, zp);
      } else {
        for (int32_t f = lane * 2; f < F; f += 64) {
          const uint8_t byte = w_row[f >> 1];
          const float c0 = static_cast<float>(byte & 15u) - zp;
          const float c1 = static_cast<float>((byte >> 4) & 15u) - zp;
          dot += h_row[f + 0] * c0;
          dot += h_row[f + 1] * c1;
        }
      }
    }
    dot = WarpSum(dot);
    if (lane == 0) {
      const uint8_t* scale_base = ScaleBase(args, rec, trace_row[slot_t]);
      const float scale = LoadLittleEndianFp16(
          scale_base + args.down_scale_offset, static_cast<size_t>(l));
      acc += weight * (dot * scale);
    }
  }

  if (lane == 0) {
    StoreFloat(z_out_row, static_cast<size_t>(l), acc);
  }
}

template <typename ActT, int WeightBits>
cudaError_t LaunchWindowedMoeTyped(const LiteRtNvidiaWindowedMoeShape& shape,
                                   const LiteRtNvidiaMoeStreamGroup& group,
                                   int32_t primary_post, const void* z_in,
                                   const int32_t* trace, const float* weights,
                                   void* workspace, void* z_out,
                                   cudaStream_t stream) {
  const WorkspaceLayout wl = ComputeWorkspaceLayout(shape);
  auto* ws_bytes = static_cast<uint8_t*>(workspace);
  auto* plan_base = reinterpret_cast<uint32_t*>(ws_bytes + wl.plan_offset);
  auto* hidden_buf = reinterpret_cast<float*>(ws_bytes + wl.hidden_offset);
  auto* z_acc_buf = reinterpret_cast<float*>(ws_bytes + wl.z_acc_offset);

  MoeComputeArgs args{};
  args.experts = shape.experts;
  args.window = shape.window;
  args.latent = shape.latent;
  args.ffw = shape.ffw;
  args.weight_bits = shape.weight_bits;
  args.zero_point_offset = shape.zero_point_offset;
  args.record_stride = shape.record_stride;
  args.gate_offset = shape.gate_offset;
  args.down_offset = shape.down_offset;
  args.gate_scale_offset = shape.gate_scale_offset;
  args.down_scale_offset = shape.down_scale_offset;
  args.resident_scales =
      shape.resident_scales != 0 ? group.resident_scales : nullptr;
  args.scale_entry_bytes =
      shape.resident_scales != 0 ? group.scale_entry_bytes : 0u;

  const auto* z_in_typed = static_cast<const ActT*>(z_in);
  auto* z_out_typed = static_cast<ActT*>(z_out);

  const uint32_t gate_blocks_x =
      static_cast<uint32_t>((shape.ffw + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const uint32_t down_blocks_x = static_cast<uint32_t>(
      (shape.latent + kWarpsPerBlock - 1) / kWarpsPerBlock);
  const bool use_smem_z = (shape.latent <= 4096);
  const size_t gate_smem_bytes =
      use_smem_z ? static_cast<size_t>(shape.latent) * sizeof(float) : 0u;

  // Row-serial execution (T == 1 is decode; T > 1 runs consecutive rows on the
  // same stream so Invariant I4 holds with a K-slot ring).
  for (int32_t r = 0; r < shape.rows; ++r) {
    const ActT* z_in_row =
        z_in_typed + static_cast<size_t>(r) * static_cast<size_t>(shape.latent);
    ActT* z_out_row =
        z_out_typed +
        static_cast<size_t>(r) * static_cast<size_t>(shape.latent);
    const int32_t* trace_row =
        trace + static_cast<size_t>(r) * static_cast<size_t>(shape.window + 1);
    const float* weights_row =
        weights + static_cast<size_t>(r) * static_cast<size_t>(shape.window);
    uint32_t* plan_row = plan_base + static_cast<size_t>(r) *
                                         static_cast<size_t>(shape.window + 1);

    // Launch 1: post + acquire K-1 resident slots in parallel.
    WindowedMoeResidentsGateKernel<<<1, static_cast<uint32_t>(shape.window), 0,
                                     stream>>>(
        group.mailbox, group.shadow, group.device_ready, group.host_ready,
        trace_row, plan_row, shape.experts, shape.window, primary_post);

    // Launch 2: compute K-1 resident experts into z_acc (overlaps with I/O of
    // the arriving slot).
    if (shape.window > 1) {
      dim3 gate_grid(gate_blocks_x, static_cast<uint32_t>(shape.window));
      WindowedMoeGateComputeKernel<ActT, WeightBits, /*ArrivingOnly=*/false>
          <<<gate_grid, kComputeThreads, gate_smem_bytes, stream>>>(
              args, group.host_ring, group.device_ring, z_in_row, trace_row,
              weights_row, plan_row, hidden_buf, use_smem_z);
      WindowedMoeResidentsDownKernel<WeightBits>
          <<<static_cast<uint32_t>(shape.latent), kComputeThreads, 0, stream>>>(
              args, group.host_ring, group.device_ring, trace_row, weights_row,
              plan_row, hidden_buf, z_acc_buf);
    }

    // Launch 3: acquire arriving slot `slot_t` under bounded wait.
    WindowedMoeArrivingGateKernel<<<1, 1, 0, stream>>>(
        group.mailbox, group.shadow, group.device_ready, group.host_ready,
        trace_row, plan_row, shape.experts, shape.window);

    // Launch 4: compute arriving slot and store final z_out (or zeros on fail).
    WindowedMoeGateComputeKernel<ActT, WeightBits, /*ArrivingOnly=*/true>
        <<<dim3(gate_blocks_x, 1), kComputeThreads, gate_smem_bytes, stream>>>(
            args, group.host_ring, group.device_ring, z_in_row, trace_row,
            weights_row, plan_row, hidden_buf, use_smem_z);
    WindowedMoeArrivingDownStoreKernel<ActT, WeightBits>
        <<<down_blocks_x, kComputeThreads, 0, stream>>>(
            args, group.host_ring, group.device_ring, trace_row, weights_row,
            plan_row, hidden_buf, z_acc_buf, z_out_row);
  }
  return cudaGetLastError();
}

}  // namespace

extern "C" bool LiteRtNvidiaWindowedRouterSupports(
    const LiteRtNvidiaWindowedMoeShape* shape) {
  if (shape == nullptr) return false;
  if (shape->rows < 1 || shape->rows > kMaxRows) return false;
  if (shape->experts < 2) return false;
  if (shape->window < 1 || shape->window > LITERT_NVIDIA_MOE_STREAM_MAX_SLOTS ||
      shape->window >= shape->experts) {
    return false;
  }
  if (shape->combine < 0 || shape->combine > 2) return false;
  if (shape->logits_type < 0 || shape->logits_type > 2) return false;
  return true;
}

extern "C" bool LiteRtNvidiaWindowedMoeSupports(
    const LiteRtNvidiaWindowedMoeShape* shape) {
  if (!LiteRtNvidiaWindowedRouterSupports(shape)) return false;
  if (shape->activation_type < 0 || shape->activation_type > 2) return false;
  if (shape->latent < 32 || (shape->latent % 32) != 0) return false;
  if (shape->ffw < 32 || (shape->ffw % 32) != 0) return false;
  if (shape->weight_bits != 2 && shape->weight_bits != 4) return false;
  if (!std::isfinite(shape->zero_point_offset)) return false;
  if (shape->record_stride < 4096 || (shape->record_stride % 4096) != 0) {
    return false;
  }
  if (shape->resident_scales != 0 && shape->resident_scales != 1) return false;
  if (shape->gate_offset < 0 || shape->down_offset < 0 ||
      shape->gate_scale_offset < 0 || shape->down_scale_offset < 0) {
    return false;
  }
  const uint64_t stride = static_cast<uint64_t>(shape->record_stride);
  const uint64_t packed = static_cast<uint64_t>(shape->ffw) *
                          static_cast<uint64_t>(shape->latent) *
                          static_cast<uint64_t>(shape->weight_bits) / 8u;
  const uint64_t g_scale = static_cast<uint64_t>(shape->ffw) * 2u;
  const uint64_t d_scale = static_cast<uint64_t>(shape->latent) * 2u;

  struct Span {
    uint64_t begin;
    uint64_t end;
  };
  const auto check_non_overlapping = [](const Span* spans, int count,
                                        uint64_t limit) {
    for (int i = 0; i < count; ++i) {
      if (spans[i].end < spans[i].begin || spans[i].end > limit) return false;
      for (int j = i + 1; j < count; ++j) {
        if (spans[i].begin < spans[j].end && spans[j].begin < spans[i].end) {
          return false;
        }
      }
    }
    return true;
  };
  if (shape->resident_scales != 0) {
    const Span weight_spans[2] = {
        {static_cast<uint64_t>(shape->gate_offset),
         static_cast<uint64_t>(shape->gate_offset) + packed},
        {static_cast<uint64_t>(shape->down_offset),
         static_cast<uint64_t>(shape->down_offset) + packed},
    };
    const uint64_t scale_entry = g_scale + d_scale;
    const Span scale_spans[2] = {
        {static_cast<uint64_t>(shape->gate_scale_offset),
         static_cast<uint64_t>(shape->gate_scale_offset) + g_scale},
        {static_cast<uint64_t>(shape->down_scale_offset),
         static_cast<uint64_t>(shape->down_scale_offset) + d_scale},
    };
    return check_non_overlapping(weight_spans, 2, stride) &&
           check_non_overlapping(scale_spans, 2, scale_entry);
  }
  const Span spans[4] = {
      {static_cast<uint64_t>(shape->gate_offset),
       static_cast<uint64_t>(shape->gate_offset) + packed},
      {static_cast<uint64_t>(shape->down_offset),
       static_cast<uint64_t>(shape->down_offset) + packed},
      {static_cast<uint64_t>(shape->gate_scale_offset),
       static_cast<uint64_t>(shape->gate_scale_offset) + g_scale},
      {static_cast<uint64_t>(shape->down_scale_offset),
       static_cast<uint64_t>(shape->down_scale_offset) + d_scale},
  };
  return check_non_overlapping(spans, 4, stride);
}

extern "C" size_t LiteRtNvidiaWindowedMoeWorkspaceBytes(
    const LiteRtNvidiaWindowedMoeShape* shape) {
  if (!LiteRtNvidiaWindowedMoeSupports(shape)) return 0u;
  return ComputeWorkspaceLayout(*shape).total_bytes;
}

extern "C" cudaError_t LiteRtNvidiaWindowedRouterKernelInfo(
    int32_t logits_type, cudaFuncAttributes* attrs, int32_t* grid_blocks,
    int32_t* block_threads) {
  if (attrs == nullptr) return cudaErrorInvalidValue;
  if (grid_blocks != nullptr) *grid_blocks = 1;
  if (block_threads != nullptr) *block_threads = kRouterThreads;
  switch (logits_type) {
    case 0:
      return cudaFuncGetAttributes(attrs, WindowedRouterSelectKernel<float>);
    case 1:
      return cudaFuncGetAttributes(attrs, WindowedRouterSelectKernel<__half>);
    case 2:
      return cudaFuncGetAttributes(attrs,
                                   WindowedRouterSelectKernel<__nv_bfloat16>);
    default:
      return cudaErrorInvalidValue;
  }
}

extern "C" cudaError_t LiteRtNvidiaLaunchWindowedRouterSelectEx(
    const LiteRtNvidiaWindowedMoeShape* shape,
    const LiteRtNvidiaMoeStreamGroup* group, int32_t freeze_window,
    const void* logits, const int32_t* state_in, int32_t* state_out,
    int32_t* trace, float* weights, cudaStream_t stream) {
  if (!LiteRtNvidiaWindowedRouterSupports(shape) || logits == nullptr ||
      state_in == nullptr || state_out == nullptr || trace == nullptr ||
      weights == nullptr) {
    return cudaErrorInvalidValue;
  }

  RouterKernelArgs args{};
  args.rows = shape->rows;
  args.experts = shape->experts;
  args.window = shape->window;
  args.combine = shape->combine;
  args.freeze = freeze_window != 0 ? 1 : 0;
  for (int32_t k = 0; k < shape->window; ++k) {
    args.initial_ids[k] = shape->initial_ids[k];
  }

  volatile LiteRtNvidiaMoeStreamMailbox* mailbox =
      group != nullptr ? group->mailbox : nullptr;
  LiteRtNvidiaMoeStreamShadow* shadow =
      group != nullptr ? group->shadow : nullptr;
  uint64_t* device_ready = group != nullptr ? group->device_ready : nullptr;

  switch (shape->logits_type) {
    case 0:
      WindowedRouterSelectKernel<float><<<1, kRouterThreads, 0, stream>>>(
          args, mailbox, shadow, device_ready,
          static_cast<const float*>(logits), state_in, state_out, trace,
          weights);
      break;
    case 1:
      WindowedRouterSelectKernel<__half><<<1, kRouterThreads, 0, stream>>>(
          args, mailbox, shadow, device_ready,
          static_cast<const __half*>(logits), state_in, state_out, trace,
          weights);
      break;
    case 2:
      WindowedRouterSelectKernel<__nv_bfloat16>
          <<<1, kRouterThreads, 0, stream>>>(
              args, mailbox, shadow, device_ready,
              static_cast<const __nv_bfloat16*>(logits), state_in, state_out,
              trace, weights);
      break;
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchWindowedRouterSelect(
    const LiteRtNvidiaWindowedMoeShape* shape,
    const LiteRtNvidiaMoeStreamGroup* group, const void* logits,
    const int32_t* state_in, int32_t* state_out, int32_t* trace, float* weights,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchWindowedRouterSelectEx(
      shape, group, /*freeze_window=*/0, logits, state_in, state_out, trace,
      weights, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchWindowedMoeEx(
    const LiteRtNvidiaWindowedMoeShape* shape,
    const LiteRtNvidiaMoeStreamGroup* group, int32_t router_bound,
    const void* z_in, const int32_t* trace, const float* weights,
    void* workspace, void* z_out, cudaStream_t stream) {
  if (!LiteRtNvidiaWindowedMoeSupports(shape) || group == nullptr ||
      group->mailbox == nullptr || group->shadow == nullptr ||
      group->host_ring == nullptr || z_in == nullptr || trace == nullptr ||
      weights == nullptr || workspace == nullptr || z_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  if (shape->resident_scales != 0) {
    const uint64_t expected_entry =
        static_cast<uint64_t>(shape->ffw) * 2u +
        static_cast<uint64_t>(shape->latent) * 2u;
    if (group->resident_scales == nullptr ||
        static_cast<uint64_t>(group->scale_entry_bytes) != expected_entry) {
      return cudaErrorInvalidValue;
    }
  }

  // For T > 1 the router kernel never posts, so every row of MoE is primary.
  // For T == 1 the MoE gate is primary only when the router op was unbound.
  const int32_t primary_post = (shape->rows > 1 || router_bound == 0) ? 1 : 0;

  if (shape->weight_bits == 2) {
    switch (shape->activation_type) {
      case 0:
        return LaunchWindowedMoeTyped<float, 2>(*shape, *group, primary_post,
                                                z_in, trace, weights, workspace,
                                                z_out, stream);
      case 1:
        return LaunchWindowedMoeTyped<__half, 2>(*shape, *group, primary_post,
                                                 z_in, trace, weights,
                                                 workspace, z_out, stream);
      case 2:
        return LaunchWindowedMoeTyped<__nv_bfloat16, 2>(
            *shape, *group, primary_post, z_in, trace, weights, workspace,
            z_out, stream);
      default:
        return cudaErrorInvalidValue;
    }
  } else if (shape->weight_bits == 4) {
    switch (shape->activation_type) {
      case 0:
        return LaunchWindowedMoeTyped<float, 4>(*shape, *group, primary_post,
                                                z_in, trace, weights, workspace,
                                                z_out, stream);
      case 1:
        return LaunchWindowedMoeTyped<__half, 4>(*shape, *group, primary_post,
                                                 z_in, trace, weights,
                                                 workspace, z_out, stream);
      case 2:
        return LaunchWindowedMoeTyped<__nv_bfloat16, 4>(
            *shape, *group, primary_post, z_in, trace, weights, workspace,
            z_out, stream);
      default:
        return cudaErrorInvalidValue;
    }
  }
  return cudaErrorInvalidValue;
}

extern "C" cudaError_t LiteRtNvidiaLaunchWindowedMoe(
    const LiteRtNvidiaWindowedMoeShape* shape,
    const LiteRtNvidiaMoeStreamGroup* group, const void* z_in,
    const int32_t* trace, const float* weights, void* workspace, void* z_out,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchWindowedMoeEx(shape, group, /*router_bound=*/1, z_in,
                                         trace, weights, workspace, z_out,
                                         stream);
}
