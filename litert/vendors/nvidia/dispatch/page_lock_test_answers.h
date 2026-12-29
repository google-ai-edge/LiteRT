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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PAGE_LOCK_TEST_ANSWERS_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PAGE_LOCK_TEST_ANSWERS_H_

#include <atomic>
#include <cstddef>
#include <limits>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/upload_buffer.h"

// For the GPU tests of the dispatch library: a driver that refuses
// page-locked memory, or fails to give it, when a test says so. The library
// asks for the memory of its small host buffers through CudaPageLock
// (upload_buffer.h), which makes the call of CudaPageLockCallForTest in the
// driver's place.

namespace litert::nvidia {

// While it lives, the library's requests for page-locked memory from request
// `first_answered` on, counted from 0, get `answer`, the status of a
// cudaMallocHost that failed, and no memory. The requests before them are the
// driver's own. It starts with a library that remembers no refusal and a
// thread with no CUDA error pending, and leaves both as it found them, with
// the driver's call back in place.
class ScopedPageLockAnswers {
 public:
  explicit ScopedPageLockAnswers(int answer, int first_answered = 0)
      : refused_(PinnedUploadBuffersRefused().exchange(false)) {
    static_cast<void>(cudaGetLastError());
    Answer(answer, first_answered);
  }
  ~ScopedPageLockAnswers() {
    CudaPageLockCallForTest().store(nullptr);
    PinnedUploadBuffersRefused().store(refused_);
    static_cast<void>(cudaGetLastError());
  }
  ScopedPageLockAnswers(const ScopedPageLockAnswers&) = delete;
  ScopedPageLockAnswers& operator=(const ScopedPageLockAnswers&) = delete;

  // `answer` from request `first_answered` on, with the counts starting over.
  void Answer(int answer, int first_answered = 0) {
    State& state = GetState();
    state.answer.store(answer);
    state.first_answered.store(first_answered);
    state.requests.store(0);
    state.driver_failures.store(0);
    state.left_error.store(false);
    CudaPageLockCallForTest().store(&Call);
  }

  // The driver's own call for every request, with the counts starting over.
  void AskTheDriver() {
    Answer(kCudaSuccess, std::numeric_limits<int>::max());
  }

  // The requests so far, and those among the driver's own that failed.
  int requests() const { return GetState().requests.load(); }
  int driver_failures() const { return GetState().driver_failures.load(); }
  // Whether an answered request left a CUDA error pending, as a
  // cudaMallocHost that fails does.
  bool left_error() const { return GetState().left_error.load(); }

 private:
  struct State {
    std::atomic<int> answer{kCudaSuccess};
    std::atomic<int> first_answered{0};
    std::atomic<int> requests{0};
    std::atomic<int> driver_failures{0};
    std::atomic<bool> left_error{false};
  };

  static State& GetState() {
    static State state;
    return state;
  }

  static int Call(void** data, size_t bytes) {
    State& state = GetState();
    if (state.requests.fetch_add(1) < state.first_answered.load()) {
      const cudaError_t status = cudaMallocHost(data, bytes);
      if (status != cudaSuccess) state.driver_failures.fetch_add(1);
      return static_cast<int>(status);
    }
    *data = nullptr;
    // More than any host has: the driver refuses at once, and the failed call
    // leaves its error pending.
    void* unused = nullptr;
    if (cudaMallocHost(&unused, size_t{1} << 60) == cudaSuccess) {
      cudaFreeHost(unused);
    }
    state.left_error.store(cudaPeekAtLastError() != cudaSuccess);
    return state.answer.load();
  }

  const bool refused_;
};

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_PAGE_LOCK_TEST_ANSWERS_H_
