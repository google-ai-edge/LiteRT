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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_TEST_SERVICE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_TEST_SERVICE_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/moe_cache_layout.h"

namespace litert::nvidia::moe_cache {

// Keep the watchdog running independently of CUDA calls in both the transfer
// worker and enqueue thread. Launches are allowed to block during first use.
// Neither can therefore be responsible for proving the host is alive.
class TestService {
 public:
  template <typename Serve>
  TestService(Mailbox* mailbox, int device, Serve serve)
      : ticker_([this, mailbox] {
          using Clock = std::chrono::steady_clock;
          const auto start = Clock::now();
          uint32_t tick = 0;
          std::atomic_ref<uint32_t> heartbeat(mailbox->heartbeat);
          while (!stop_.load()) {
            heartbeat.store(++tick, std::memory_order_release);
            if (tick == 1) SignalReady();
            std::this_thread::sleep_until(start + std::chrono::milliseconds(tick));
          }
        }),
        worker_([this, device, serve] {
          status_ = cudaSetDevice(device);
          SignalReady();
          if (status_ == cudaSuccess) serve(stop_);
        }) {
    for (int n = ready_.load(); n < 2; n = ready_.load()) ready_.wait(n);
  }

  ~TestService() { Stop(); }
  cudaError_t status() const { return status_; }
  void Stop() {
    stop_.store(true);
    if (worker_.joinable()) worker_.join();
    if (ticker_.joinable()) ticker_.join();
  }

  // Simulate real I/O latency while the independent heartbeat advances.
  static void DelayMs(int delay) {
    std::this_thread::sleep_for(std::chrono::milliseconds(delay));
  }

 private:
  void SignalReady() {
    ++ready_;
    ready_.notify_one();
  }

  std::atomic<bool> stop_{false};
  std::atomic<int> ready_{0};
  cudaError_t status_ = cudaSuccess;
  std::thread ticker_;
  std::thread worker_;
};

}  // namespace litert::nvidia::moe_cache

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_MOE_CACHE_TEST_SERVICE_H_
