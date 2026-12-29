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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_GPU_TEST_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_GPU_TEST_UTIL_H_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_class_lru.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_kernels.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_test_service.h"

namespace litert::nvidia::moe_cache::test {

class MoeCacheGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
  }
};

template <class T>
class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() {
    if (data) cudaFree(data);
  }
  void Allocate(size_t count) {
    ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)),
              cudaSuccess);
    ASSERT_EQ(cudaMemset(data, 0, count * sizeof(T)), cudaSuccess);
  }
  void Upload(const T* values, size_t count) {
    ASSERT_EQ(cudaMemcpy(data, values, count * sizeof(T), cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  T* data = nullptr;
};

template <class T>
std::vector<T> Read(const T* device, size_t count) {
  std::vector<T> host(count);
  EXPECT_EQ(cudaMemcpy(host.data(), device, count * sizeof(T),
                       cudaMemcpyDeviceToHost), cudaSuccess);
  return host;
}

// Mirror every array in a second, aligned allocation, with the same mapped
// pointer values in both. All data are synthetic; no file service is needed.
class Cache {
 public:
  ~Cache() {
    if (mail) cudaFreeHost(mail);
    if (record) cudaFreeHost(record);
  }

  void Create(int experts, int slots, int width, int stride = 16,
              int layers = 3) {
    const int kLayers = layers;
    bytes = StorageBytes(kLayers, experts, slots, width);
    ASSERT_GT(bytes, 0);
    host.resize((bytes + sizeof(Control) - 1) / sizeof(Control));
    std::memset(host.data(), 0, bytes);
    ASSERT_NO_FATAL_FAILURE(storage.Allocate(bytes));
    ASSERT_NO_FATAL_FAILURE(arena.Allocate(slots * stride));
    ASSERT_NO_FATAL_FAILURE(plan.Allocate(2 * experts));
    ASSERT_NO_FATAL_FAILURE(ids.Allocate(kMaxFills));
    ASSERT_NO_FATAL_FAILURE(decay.Allocate(kDecaySize));
    InitDecay(host_decay);
    ASSERT_NO_FATAL_FAILURE(decay.Upload(host_decay, kDecaySize));
    ASSERT_EQ(cudaHostAlloc(reinterpret_cast<void**>(&mail), sizeof(Mailbox),
                            cudaHostAllocMapped), cudaSuccess);
    new (mail) Mailbox{};
    Mailbox* mapped = nullptr;
    ASSERT_EQ(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), mail, 0),
              cudaSuccess);
    ASSERT_EQ(cudaHostAlloc(reinterpret_cast<void**>(&record), stride,
                            cudaHostAllocMapped), cudaSuccess);
    ASSERT_EQ(cudaHostGetDevicePointer(reinterpret_cast<void**>(&source), record,
                                       0), cudaSuccess);
    for (int i = 0; i < stride; ++i) record[i] = 13 * i + 5;
    cpu = MakeView(host.data(), kLayers, experts, slots, width, stride, host_decay,
                   nullptr);
    gpu = MakeView(storage.data, kLayers, experts, slots, width, stride, decay.data,
                   mapped);
    Init(cpu);
    cpu.control->base[0] = arena.data;
    cpu.control->inline_fill_max = kMaxFills;
    ASSERT_EQ(LaunchInit(gpu, nullptr), cudaSuccess);
    ASSERT_EQ(LaunchSetRegions(gpu, arena.data, slots, nullptr, 0, false,
                               nullptr, kMaxFills), cudaSuccess);
  }

  void PinAll() {
    const int keys = cpu.layers * cpu.experts;
    std::fill_n(cpu.t1_dir, keys, reinterpret_cast<uint64_t>(source));
    ASSERT_EQ(cudaMemcpy(gpu.t1_dir, cpu.t1_dir, keys * sizeof(uint64_t),
                         cudaMemcpyHostToDevice), cudaSuccess);
  }

  void Reference(int layer, const int32_t* route, int rows, int top_k) {
    expected.resize(2 * cpu.experts);
    ASSERT_TRUE(Plan(cpu, layer, route, rows, top_k, expected.data()));
    for (int i = 0; i < cpu.control->fill_count; ++i) {
      const Fill f = cpu.fills[i];
      cpu.ready[f.slot] = Published(f.ready_word);
    }
    cpu.control->inline_count = cpu.control->fill_count;
    cpu.control->inline_fills += cpu.control->fill_count;
    ++cpu.control->bypassed_doorbells;
  }

  void Compare() const {
    // Compare every control word (not the struct's alignment padding), then
    // slot_of, key_of, linked lists, crf, last_use, clock, seen, ready, t1_dir,
    // all fills and the wave table, including bytes not used this step.
    const auto actual = Read(storage.data, bytes);
    const auto* reference = reinterpret_cast<const uint8_t*>(host.data());
    EXPECT_EQ(std::memcmp(reference, actual.data(),
                          offsetof(Control, stall_ticks) + sizeof(uint64_t)), 0);
    const size_t start = sizeof(Control);
    if (std::memcmp(reference + start, actual.data() + start, bytes - start)) {
      const auto first = std::mismatch(actual.begin() + start, actual.end(),
                                       reference + start);
      FAIL() << "First differing cache byte: " << first.first - actual.begin();
    }
    const auto table = Read(gpu.decay, kDecaySize);
    EXPECT_EQ(std::memcmp(host_decay, table.data(), sizeof(host_decay)), 0);
    EXPECT_EQ(Read(plan.data, expected.size()), expected);
    EXPECT_EQ(mail->request_seq, 0);
    EXPECT_EQ(mail->device_status, 0);
  }

  View gpu{}, cpu{};
  Buffer<uint8_t> storage, arena;
  Buffer<int32_t> plan, ids;
  Buffer<float> decay;
  Mailbox* mail = nullptr;
  uint8_t* record = nullptr;
  uint8_t* source = nullptr;
  size_t bytes = 0;
  float host_decay[kDecaySize];
  std::vector<Control> host;
  std::vector<int32_t> expected;
};

// The host of a pool whose plans keep no fill for the device. While a
// heartbeat ticks, it serves each doorbell on a stream of its own: every
// requested record is copied from page-locked host memory into its slot of
// the dedicated region `arena` and published. `record_of(key)` is the host
// address of a key's record.
class HostFillServer {
 public:
  template <typename RecordOf>
  HostFillServer(View gpu, Mailbox* mail, uint8_t* arena, int device,
                 RecordOf record_of)
      : service_(mail, device,
                 [this, gpu, mail, arena,
                  record_of](const std::atomic<bool>& stop) {
                   cudaStream_t transfer = nullptr;
                   if (cudaStreamCreateWithFlags(&transfer,
                                                 cudaStreamNonBlocking) !=
                       cudaSuccess) {
                     failed_.store(true);
                     return;
                   }
                   std::atomic_ref<uint32_t> request_seq(mail->request_seq);
                   std::atomic_ref<uint32_t> served_seq(mail->served_seq);
                   uint32_t served = 0;
                   while (!stop.load(std::memory_order_acquire)) {
                     const uint32_t request =
                         request_seq.load(std::memory_order_acquire);
                     if (request == served) continue;
                     const uint32_t count = mail->count;
                     for (uint32_t i = 0; i < count; ++i) {
                       const Fill f = mail->fills[i];
                       if (cudaMemcpyAsync(arena + f.slot * gpu.slot_stride,
                                           record_of(f.key), gpu.slot_stride,
                                           cudaMemcpyHostToDevice,
                                           transfer) != cudaSuccess ||
                           LaunchPublish(gpu, f, transfer) != cudaSuccess) {
                         failed_.store(true);
                       }
                     }
                     fills_.fetch_add(count);
                     requests_.fetch_add(1);
                     served = request;
                     served_seq.store(served, std::memory_order_release);
                   }
                   if (cudaStreamSynchronize(transfer) != cudaSuccess ||
                       cudaStreamDestroy(transfer) != cudaSuccess) {
                     failed_.store(true);
                   }
                 }) {}

  // Joins the server. Call it after the streams that wait on it are idle.
  void Stop() { service_.Stop(); }
  bool ok() const {
    return service_.status() == cudaSuccess && !failed_.load();
  }
  int requests() const { return requests_.load(); }
  int fills() const { return fills_.load(); }

 private:
  // Before the service, whose thread uses them from its first instruction.
  std::atomic<bool> failed_{false};
  std::atomic<int> requests_{0};
  std::atomic<int> fills_{0};
  TestService service_;
};

// The transfer worker is already attached to this context when the wait
// starts. It deliberately withholds a pinned copy and the ready CAS until
// the waiter is enqueued. The heartbeat remains independent of both CUDA
// streams, including a potentially blocking first call to LaunchPublish.
inline void CheckConcurrentPublication(int delay_ms) {
  Cache c;
  ASSERT_NO_FATAL_FAILURE(c.Create(8, 8, 4, 16384));
  const int32_t id = 3;
  c.ids.Upload(&id, 1);
  int device;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  cudaStream_t transfer;
  ASSERT_EQ(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(LaunchPlan(c.gpu, 0, c.ids.data, 1, 1, c.plan.data, nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  ASSERT_EQ(c.mail->count, 1);
  const Fill fill = c.mail->fills[0];
  ASSERT_EQ(fill.slot, 0);
  ASSERT_EQ(fill.key, id);

  std::atomic<bool> submitted{false};
  TestService service(c.mail, device, [&](const std::atomic<bool>& stop) {
    while (!submitted.load()) {
      if (stop.load()) return;
    }
    TestService::DelayMs(delay_ms);
    ASSERT_EQ(cudaMemcpyAsync(c.arena.data, c.record, 16384,
                              cudaMemcpyHostToDevice, transfer), cudaSuccess);
    ASSERT_EQ(LaunchPublish(c.gpu, fill, transfer), cudaSuccess);
  });
  ASSERT_EQ(service.status(), cudaSuccess);
  ASSERT_EQ(LaunchWait(c.gpu, 0, c.plan.data + 8, nullptr), cudaSuccess);
  submitted.store(true);
  ASSERT_EQ(cudaStreamSynchronize(nullptr), cudaSuccess);
  service.Stop();
  ASSERT_EQ(cudaStreamSynchronize(transfer), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(transfer), cudaSuccess);
  EXPECT_EQ(c.mail->device_status, 0);
  EXPECT_EQ(Read(c.plan.data + 8 + id, 1)[0], 0);
  EXPECT_EQ(Read(c.gpu.ready, 1)[0], Published(fill.ready_word));
  const auto control = Read(c.gpu.control, 1);
  EXPECT_EQ(control[0].stalls, 1);
  EXPECT_GT(control[0].stall_ticks, 0);
  const auto bytes = Read(c.arena.data, 16384);
  EXPECT_EQ(std::memcmp(c.record, bytes.data(), bytes.size()), 0);
}

}  // namespace litert::nvidia::moe_cache::test

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_GPU_TEST_UTIL_H_
