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

// Test-only host emulation of trtllm/moe_cache_kernels.cu over the heap
// device backend, paired with lut::LutMoeReference. Mirrors the device
// protocol step for step with host atomic ops so CPU and TSan tests can
// exercise the full streaming cache stack without CUDA.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_CACHE_TEST_DEVICE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_CACHE_TEST_DEVICE_H_

#include <algorithm>
#include <chrono>  // NOLINT(build/c++11)
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"
#include "litert/vendors/nvidia/trtllm/lut_moe_reference.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_stream_mailbox.h"

namespace litert::nvidia::moe_cache_test {

inline void Latch(moe_cache::View v, moe_cache::Error error, int slot) {
  const uint32_t status =
      (static_cast<uint32_t>(slot) << 8) | static_cast<uint32_t>(error);
  if (v.control->device_status == 0u) {
    v.control->device_status = status;
    MoeStreamStoreReleaseU32(&v.mailbox->device_status, status);
  }
}

inline void Post(moe_cache::View v, int count, uint32_t flags = 0) {
  moe_cache::Control& c = *v.control;
  if (count == 0) {
    ++c.bypassed_doorbells;
    return;
  }
  ++c.doorbells;
  v.mailbox->count = static_cast<uint32_t>(count);
  v.mailbox->flags = flags;
  MoeStreamStoreReleaseU32(&v.mailbox->request_seq, ++c.request_seq);
}

inline void SetRegions(moe_cache::View v, uint8_t* dedicated, int n0,
                       uint8_t* borrowed, int nb, bool borrow,
                       int inline_fill_max = 8) {
  moe_cache::Control& c = *v.control;
  if (c.base[0] && (c.base[0] != dedicated || c.slots[0] != n0)) {
    Latch(v, moe_cache::kProtocol, 0);
    return;
  }
  if (c.base[0] == nullptr || !borrow || c.base[1] != borrowed ||
      c.slots[1] != nb) {
    moe_cache::DetachRange(v, n0, v.num_slots);
  }
  c.base[0] = dedicated;
  c.slots[0] = n0;
  c.base[1] = borrowed;
  c.slots[1] = nb;
  c.borrow = borrow ? 1 : 0;
  c.inline_fill_max = inline_fill_max;
}

inline void Detach(moe_cache::View v, int first, int limit) {
  moe_cache::DetachRange(v, first, limit);
  v.control->borrow = 0;
}

// Mirrors PlanKernel in moe_cache_kernels.cu, whose threads only spread the
// steps of moe_cache::Plan(). The planner reads t1_dir and the ready words
// atomically, so concurrent write-once background warming is race-free under
// TSan. As there, a plan made with `inline_fills` false keeps no fill for
// Fill().
inline void Plan(moe_cache::View v, int layer, const int32_t* ids, int rows,
                 int top_k, int32_t* plan, bool inline_fills = true) {
  moe_cache::Control& c = *v.control;
  c.inline_count = 0;
  if (c.borrow && c.slots[1] && v.list_of[c.slots[0]] < 0) {
    moe_cache::AttachRange(v, c.slots[0], c.slots[0] + c.slots[1]);
  }
  if (c.device_status || !moe_cache::Plan(v, layer, ids, rows, top_k, plan)) {
    Latch(v, moe_cache::kProtocol, 0);
    for (int i = 0; i < 2 * v.experts; ++i) plan[i] = -1;
    return;
  }
  Post(v, moe_cache::SplitFills(v, v.mailbox->fills,
                                inline_fills ? c.inline_fill_max : 0));
}

// Mirrors FillKernel in moe_cache_kernels.cu.
inline void Fill(moe_cache::View v) {
  const moe_cache::Control& c = *v.control;
  for (int i = 0; i < c.inline_count; ++i) {
    const moe_cache::Fill f = v.fills[i];
    const int region = f.slot >= c.slots[0] ? 1 : 0;
    const int offset = region ? f.slot - c.slots[0] : f.slot;
    uint8_t* out =
        c.base[region] + static_cast<size_t>(offset) * v.slot_stride;
    const uint64_t src_addr = MoeStreamReadyLoad(v.t1_dir + f.key);
    const auto* src =
        reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(src_addr));
    std::memcpy(out, src, v.slot_stride);
    static_cast<void>(MoeStreamReadyCas(
        v.ready + f.slot, f.ready_word, moe_cache::Published(f.ready_word)));
  }
}

// Mirrors Wait in moe_cache_kernels.cu using host atomics.
inline moe_cache::Error WaitSlot(moe_cache::View v, int key, int s,
                                 uint32_t stale_limit_override = 0) {
  if (s < 0 || s >= v.num_slots) return moe_cache::kProtocol;
  const uint64_t word = MoeStreamReadyLoad(v.ready + s);
  if (moe_cache::Key(word) != key) return moe_cache::kProtocol;
  if (moe_cache::GetState(word) == moe_cache::kReady) return moe_cache::kOk;
  if (moe_cache::GetState(word) != moe_cache::kPending) {
    return moe_cache::kProtocol;
  }
  const moe_cache::Mailbox* m = v.mailbox;
  const uint32_t initial = MoeStreamLoadAcquireU32(&m->heartbeat);
  const uint32_t timeout = MoeStreamLoadAcquireU32(&m->wait_timeout_ticks);
  const uint32_t stale_limit =
      stale_limit_override != 0u
          ? stale_limit_override
          : MoeStreamLoadAcquireU32(&m->stale_poll_limit);
  uint32_t last = initial;
  uint32_t idle = 0;
  ++v.control->stalls;
  for (;;) {
    if (const uint32_t d = MoeStreamLoadAcquireU32(&v.control->device_status);
        d != 0u) {
      return (d & 0xffu) ? static_cast<moe_cache::Error>(d & 0xffu)
                         : moe_cache::kProtocol;
    }
    if (MoeStreamLoadAcquireU32(&m->host_status) != 0u) {
      return moe_cache::kHostFailed;
    }
    const uint64_t current = MoeStreamReadyLoad(v.ready + s);
    if (current == moe_cache::Published(word)) {
      v.control->stall_ticks += static_cast<uint64_t>(last - initial);
      return moe_cache::kOk;
    }
    if (current != word) return moe_cache::kProtocol;
    const uint32_t beat = MoeStreamLoadAcquireU32(&m->heartbeat);
    if (beat - initial >= timeout) return moe_cache::kTimeout;
    if (beat != last) {
      last = beat;
      idle = 0;
    } else if (++idle >= stale_limit) {
      return moe_cache::kHostDead;
    }
    if (idle < 16u) {
      std::this_thread::yield();
    } else {
      std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
  }
}

// Mirrors WaitKernel in moe_cache_kernels.cu.
inline moe_cache::Error Wait(moe_cache::View v, int layer, int32_t* slots,
                             uint32_t stale_limit_override = 0) {
  moe_cache::Error first = moe_cache::kOk;
  for (int e = 0; e < v.experts; ++e) {
    const int s = slots[e];
    if (s < 0) continue;
    const moe_cache::Error status =
        WaitSlot(v, layer * v.experts + e, s, stale_limit_override);
    if (status != moe_cache::kOk) {
      slots[e] = -1;
      Latch(v, status, s);
      if (first == moe_cache::kOk) first = status;
    }
  }
  return first;
}

// Mirrors WaitPlanKernel in moe_cache_kernels.cu: the plan stays as it is,
// and `tables` gets what the miss pass and the combine read.
inline moe_cache::Error WaitPlan(moe_cache::View v, int layer,
                                 const int32_t* plan, int32_t* tables,
                                 bool merge,
                                 uint32_t stale_limit_override = 0) {
  moe_cache::Error first = moe_cache::kOk;
  for (int e = 0; e < v.experts; ++e) {
    const int hit = plan[e];
    int s = plan[v.experts + e];
    if (s >= 0) {
      const moe_cache::Error status =
          WaitSlot(v, layer * v.experts + e, s, stale_limit_override);
      if (status != moe_cache::kOk) {
        Latch(v, status, s);
        s = -1;
        if (first == moe_cache::kOk) first = status;
      }
    }
    tables[e] = merge && hit < 0 ? s : hit;
    tables[v.experts + e] = merge ? -1 : s;
  }
  return first;
}

// Mirrors MergeKernel in moe_cache_kernels.cu.
inline void Merge(moe_cache::View v, int32_t* plan) {
  for (int e = 0; e < v.experts; ++e) {
    if (plan[e] < 0) plan[e] = plan[v.experts + e];
    plan[v.experts + e] = -1;
  }
}

// Mirrors BankSend in moe_cache_kernels.cu.
inline void BankSend(moe_cache::View v) {
  const int count = moe_cache::SendBankFills(v, v.mailbox->fills);
  if (count) Post(v, count, moe_cache::kRequestBank);
}

// Mirrors BankPostKernel in moe_cache_kernels.cu: wave >= 1.
inline void BankPost(moe_cache::View v, int layer, int wave) {
  moe_cache::PostBankWave(v, layer, wave);
  BankSend(v);
}

// Mirrors LaunchBankPlan + BankPlanKernel in moe_cache_kernels.cu.
inline void BankPlan(moe_cache::View v, int layer, const int32_t* ids, int rows,
                     int top_k) {
  const size_t tables = 1 + moe_cache::Waves(v.experts, v.bank_width);
  std::fill_n(v.wave_tables, tables * v.experts, -1);
  moe_cache::Control& c = *v.control;
  if (c.device_status ||
      moe_cache::PlanBank(v, layer, ids, static_cast<int64_t>(rows) * top_k,
                          v.wave_tables) < 0) {
    Latch(v, moe_cache::kProtocol, 0);
    std::fill_n(v.wave_tables, tables * v.experts, -1);
    c.fill_count = c.inline_count = 0;
    return;
  }
  BankSend(v);
}

// Builds slot -> host-accessible record pointers from control region words.
inline std::vector<const uint8_t*> SlotRecords(moe_cache::View v) {
  const moe_cache::Control& c = *v.control;
  std::vector<const uint8_t*> records(static_cast<size_t>(v.num_slots),
                                      nullptr);
  for (int s = 0; s < c.slots[0] && s < v.num_slots; ++s) {
    records[s] = c.base[0] + static_cast<size_t>(s) * v.slot_stride;
  }
  for (int s = 0; s < c.slots[1] && c.slots[0] + s < v.num_slots; ++s) {
    records[c.slots[0] + s] =
        c.base[1] + static_cast<size_t>(s) * v.slot_stride;
  }
  return records;
}

// Runs one complete MoE layer (cache mode for rows <= kCacheRows, bank mode
// for rows > kCacheRows) and computes outputs with LutMoeReference.
inline moe_cache::Error RunLayer(
    moe_cache::View v, int layer, const lut::LutMoeReference& ref,
    const LiteRtNvidiaLutTables& tables, const float* x,
    const int32_t* top_indices, const float* top_weights, float* output,
    bool two_pass = true, uint32_t stale_limit_override = 0,
    bool inline_fills = true) {
  std::vector<float> partial(
      static_cast<size_t>(ref.rows) * ref.top_k * ref.model_dim, 0.0f);
  const auto records = SlotRecords(v);
  if (ref.rows <= moe_cache::kCacheRows) {
    std::vector<int32_t> plan(static_cast<size_t>(2) * v.experts, -1);
    // As the plugin does: without inline fills, no fill follows the plan.
    moe_cache_test::Plan(v, layer, top_indices, ref.rows, ref.top_k,
                         plan.data(), inline_fills);
    if (inline_fills) moe_cache_test::Fill(v);
    // As the stream plugin: the hit pass reads the plan, which stays as it
    // is; the wait writes the tables of the miss pass and the combine.
    const std::vector<int32_t> planned = plan;
    std::vector<int32_t> slots(static_cast<size_t>(2) * v.experts, -2);
    if (two_pass) {
      ref.Pass(tables, x, top_indices, top_weights, records.data(), plan.data(),
               partial.data());
    }
    const moe_cache::Error err = moe_cache_test::WaitPlan(
        v, layer, plan.data(), slots.data(), /*merge=*/!two_pass,
        stale_limit_override);
    ref.Pass(tables, x, top_indices, top_weights, records.data(),
             two_pass ? slots.data() + v.experts : slots.data(),
             partial.data());
    ref.Combine(top_indices, slots.data(), 2, partial.data(), output);
    // No step changed the plan.
    if (plan != planned) return moe_cache::kProtocol;
    return err;
  }

  // As the stream plugin: the hits first, then for each wave its wait, the
  // post of the next wave, and its pass.
  moe_cache_test::BankPlan(v, layer, top_indices, ref.rows, ref.top_k);
  const int waves = moe_cache::Waves(v.experts, v.bank_width);
  ref.Pass(tables, x, top_indices, top_weights, records.data(), v.wave_tables,
           partial.data());
  moe_cache::Error first = moe_cache::kOk;
  for (int w = 0; w < waves; ++w) {
    int32_t* table = v.wave_tables + static_cast<size_t>(1 + w) * v.experts;
    const moe_cache::Error err =
        moe_cache_test::Wait(v, layer, table, stale_limit_override);
    if (err != moe_cache::kOk && first == moe_cache::kOk) first = err;
    if (w + 1 < waves) moe_cache_test::BankPost(v, layer, w + 1);
    ref.Pass(tables, x, top_indices, top_weights, records.data(), table,
             partial.data());
  }
  ref.Combine(top_indices, v.wave_tables, 1 + waves, partial.data(), output);
  return first;
}

}  // namespace litert::nvidia::moe_cache_test

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_MOE_STREAM_CACHE_TEST_DEVICE_H_
