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

#include "litert/vendors/nvidia/upload_buffer.h"

#include <atomic>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

// Stands in for the driver and the C library: hands out its own two blocks
// and records what it was asked for.
class FakeMemory {
 public:
  PageLockAttempt Lock(size_t bytes) {
    lock_requests.push_back(bytes);
    if (lock_outcome == PageLockOutcome::kLocked) {
      return {PageLockOutcome::kLocked, locked_block_};
    }
    return {lock_outcome, nullptr};
  }
  void* Pageable(size_t bytes) {
    pageable_requests.push_back(bytes);
    return pageable_succeeds ? pageable_block_ : nullptr;
  }
  void Unlock(void* data) { unlocked.push_back(data); }
  void Release(void* data) { released.push_back(data); }

  UploadBuffer Allocate(size_t bytes, bool use_locked,
                        std::atomic<bool>* lock_failed) {
    return AllocateUploadBuffer(
        bytes, use_locked, lock_failed,
        [this](size_t size) { return Lock(size); },
        [this](size_t size) { return Pageable(size); });
  }
  void Free(UploadBuffer* buffer) {
    FreeUploadBuffer(
        buffer, [this](void* data) { Unlock(data); },
        [this](void* data) { Release(data); });
  }

  void* locked_block() { return locked_block_; }
  void* pageable_block() { return pageable_block_; }

  PageLockOutcome lock_outcome = PageLockOutcome::kLocked;
  bool pageable_succeeds = true;
  std::vector<size_t> lock_requests;
  std::vector<size_t> pageable_requests;
  std::vector<void*> unlocked;
  std::vector<void*> released;

 private:
  char locked_block_[1] = {};
  char pageable_block_[1] = {};
};

TEST(UploadBufferTest, IsPageLockedWhenTheLockSucceeds) {
  FakeMemory memory;
  std::atomic<bool> lock_failed{false};

  const UploadBuffer buffer =
      memory.Allocate(4096, /*use_locked=*/true, &lock_failed);

  EXPECT_EQ(buffer.data, memory.locked_block());
  EXPECT_TRUE(buffer.page_locked);
  EXPECT_FALSE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, std::vector<size_t>{4096});
  EXPECT_TRUE(memory.pageable_requests.empty());
}

TEST(UploadBufferTest, IsPageableWhenTheLockFailsAndRemembersIt) {
  FakeMemory memory;
  memory.lock_outcome = PageLockOutcome::kRefused;
  std::atomic<bool> lock_failed{false};

  const UploadBuffer buffer =
      memory.Allocate(4096, /*use_locked=*/true, &lock_failed);

  EXPECT_EQ(buffer.data, memory.pageable_block());
  EXPECT_FALSE(buffer.page_locked);
  EXPECT_TRUE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, std::vector<size_t>{4096});
  EXPECT_EQ(memory.pageable_requests, std::vector<size_t>{4096});
}

TEST(UploadBufferTest, DoesNotAskForALockAgainAfterAFailure) {
  FakeMemory memory;
  memory.lock_outcome = PageLockOutcome::kRefused;
  std::atomic<bool> lock_failed{false};
  static_cast<void>(memory.Allocate(4096, /*use_locked=*/true, &lock_failed));
  ASSERT_TRUE(lock_failed.load());
  // The driver would give page-locked memory now; it is not asked.
  memory.lock_outcome = PageLockOutcome::kLocked;

  const UploadBuffer buffer =
      memory.Allocate(8192, /*use_locked=*/true, &lock_failed);

  EXPECT_EQ(buffer.data, memory.pageable_block());
  EXPECT_FALSE(buffer.page_locked);
  EXPECT_TRUE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, std::vector<size_t>{4096});
  EXPECT_EQ(memory.pageable_requests, (std::vector<size_t>{4096, 8192}));
}

TEST(UploadBufferTest, PropagatesNonRefusalFailureWithoutFallbackOrLatch) {
  FakeMemory memory;
  memory.lock_outcome = PageLockOutcome::kFailed;
  std::atomic<bool> lock_failed{false};

  const UploadBuffer failed =
      memory.Allocate(4096, /*use_locked=*/true, &lock_failed);

  EXPECT_EQ(failed.data, nullptr);
  EXPECT_FALSE(failed.page_locked);
  EXPECT_FALSE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, std::vector<size_t>{4096});
  EXPECT_TRUE(memory.pageable_requests.empty());

  // Pinning stays enabled for subsequent allocations.
  memory.lock_outcome = PageLockOutcome::kLocked;
  const UploadBuffer ok =
      memory.Allocate(8192, /*use_locked=*/true, &lock_failed);

  EXPECT_EQ(ok.data, memory.locked_block());
  EXPECT_TRUE(ok.page_locked);
  EXPECT_FALSE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, (std::vector<size_t>{4096, 8192}));
  EXPECT_TRUE(memory.pageable_requests.empty());
}

TEST(UploadBufferTest, ClassifiesCudaPageLockRefusalStatuses) {
  EXPECT_TRUE(IsCudaPageLockRefusal(kCudaErrorMemoryAllocation));
  EXPECT_TRUE(IsCudaPageLockRefusal(kCudaErrorAlreadyMapped));
  EXPECT_FALSE(IsCudaPageLockRefusal(0));    // cudaSuccess
  EXPECT_FALSE(IsCudaPageLockRefusal(1));    // cudaErrorInvalidValue
  EXPECT_FALSE(IsCudaPageLockRefusal(700));  // cudaErrorIllegalAddress
  EXPECT_FALSE(IsCudaPageLockRefusal(719));  // cudaErrorLaunchFailure
  EXPECT_FALSE(IsCudaPageLockRefusal(801));  // cudaErrorNotSupported
}

TEST(UploadBufferTest, DoesNotAskForALockWhenTurnedOff) {
  FakeMemory memory;
  std::atomic<bool> lock_failed{false};

  const UploadBuffer buffer =
      memory.Allocate(4096, /*use_locked=*/false, &lock_failed);

  EXPECT_EQ(buffer.data, memory.pageable_block());
  EXPECT_FALSE(buffer.page_locked);
  // Nothing failed: the buffers are page-locked again once it is turned on.
  EXPECT_FALSE(lock_failed.load());
  EXPECT_TRUE(memory.lock_requests.empty());
  EXPECT_EQ(memory.pageable_requests, std::vector<size_t>{4096});
}

TEST(UploadBufferTest, IsEmptyWhenNeitherKindOfMemoryIsGiven) {
  FakeMemory memory;
  memory.lock_outcome = PageLockOutcome::kRefused;
  memory.pageable_succeeds = false;
  std::atomic<bool> lock_failed{false};

  const UploadBuffer buffer =
      memory.Allocate(4096, /*use_locked=*/true, &lock_failed);

  EXPECT_EQ(buffer.data, nullptr);
  EXPECT_FALSE(buffer.page_locked);
  EXPECT_TRUE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, std::vector<size_t>{4096});
  EXPECT_EQ(memory.pageable_requests, std::vector<size_t>{4096});
}

TEST(UploadBufferTest, FreesPageLockedMemoryWithTheUnlock) {
  FakeMemory memory;
  std::atomic<bool> lock_failed{false};
  UploadBuffer buffer =
      memory.Allocate(4096, /*use_locked=*/true, &lock_failed);
  ASSERT_TRUE(buffer.page_locked);

  memory.Free(&buffer);

  EXPECT_EQ(memory.unlocked, std::vector<void*>{memory.locked_block()});
  EXPECT_TRUE(memory.released.empty());
  EXPECT_EQ(buffer.data, nullptr);
  EXPECT_FALSE(buffer.page_locked);
}

TEST(UploadBufferTest, FreesPageableMemoryWithTheRelease) {
  FakeMemory memory;
  memory.lock_outcome = PageLockOutcome::kRefused;
  std::atomic<bool> lock_failed{false};
  UploadBuffer buffer =
      memory.Allocate(4096, /*use_locked=*/true, &lock_failed);
  ASSERT_FALSE(buffer.page_locked);

  memory.Free(&buffer);

  EXPECT_TRUE(memory.unlocked.empty());
  EXPECT_EQ(memory.released, std::vector<void*>{memory.pageable_block()});
  EXPECT_EQ(buffer.data, nullptr);
}

TEST(UploadBufferTest, FreeingAnEmptyBufferCallsNothing) {
  FakeMemory memory;
  UploadBuffer buffer;

  memory.Free(&buffer);
  // And a buffer that was freed is empty.
  std::atomic<bool> lock_failed{false};
  buffer = memory.Allocate(4096, /*use_locked=*/true, &lock_failed);
  memory.Free(&buffer);
  memory.Free(&buffer);

  EXPECT_EQ(memory.unlocked.size(), 1u);
  EXPECT_TRUE(memory.released.empty());
}

TEST(UploadBufferTest, PageableMemoryIsWritableAndReleasable) {
  for (const size_t bytes : {size_t{0}, size_t{1}, size_t{1} << 20}) {
    SCOPED_TRACE(bytes);
    void* const data = AllocatePageableUploadMemory(bytes);
    ASSERT_NE(data, nullptr);
    std::memset(data, 0x5a, bytes);
    FreePageableUploadMemory(data);
  }
}

TEST(UploadBufferTest, TheRefusalIsRememberedInOnePlace) {
  EXPECT_EQ(&PinnedUploadBuffersRefused(), &PinnedUploadBuffersRefused());
}

// What a status of cudaMallocHost becomes: the callers have no answer of
// their own.
TEST(CudaPageLockTest, SuccessIsTheLockedMemory) {
  char block[1] = {};
  int cleared = 0;
  const PageLockAttempt attempt = ClassifyCudaPageLockResult(
      kCudaSuccess, block, [&cleared] { ++cleared; });

  EXPECT_EQ(attempt.outcome, PageLockOutcome::kLocked);
  EXPECT_EQ(attempt.data, static_cast<void*>(block));
  EXPECT_EQ(cleared, 0);
}

TEST(CudaPageLockTest, TheTwoRefusalsAreClearedAndGiveNoMemory) {
  for (const int status :
       {kCudaErrorMemoryAllocation, kCudaErrorAlreadyMapped}) {
    SCOPED_TRACE(status);
    char block[1] = {};
    int cleared = 0;
    const PageLockAttempt attempt =
        ClassifyCudaPageLockResult(status, block, [&cleared] { ++cleared; });

    EXPECT_EQ(attempt.outcome, PageLockOutcome::kRefused);
    EXPECT_EQ(attempt.data, nullptr);
    EXPECT_EQ(cleared, 1);
  }
}

TEST(CudaPageLockTest, AnyOtherErrorFailsAndIsLeftForTheCaller) {
  // cudaErrorInvalidValue, cudaErrorIllegalAddress (the fault of an earlier
  // launch), cudaErrorLaunchFailure, cudaErrorNotSupported, and a status
  // that CUDA does not have.
  for (const int status : {1, 700, 719, 801, -1}) {
    SCOPED_TRACE(status);
    char block[1] = {};
    int cleared = 0;
    const PageLockAttempt attempt =
        ClassifyCudaPageLockResult(status, block, [&cleared] { ++cleared; });

    EXPECT_EQ(attempt.outcome, PageLockOutcome::kFailed);
    EXPECT_EQ(attempt.data, nullptr);
    EXPECT_EQ(cleared, 0);
  }
}

// Stands in for cudaMallocHost and cudaGetLastError as a caller passes them
// to CudaPageLock: answers `status`, with its block when that is success,
// and counts.
class FakeCuda {
 public:
  PageLockAttempt Lock(size_t size, int* cuda_error) {
    return CudaPageLock(
        size,
        [this](void** data, size_t bytes) {
          ++asked;
          asked_bytes = bytes;
          *data = status == kCudaSuccess ? block() : nullptr;
          return status;
        },
        [this] { ++cleared; }, cuda_error);
  }

  void* block() { return block_; }

  int status = kCudaSuccess;
  int asked = 0;
  size_t asked_bytes = 0;
  int cleared = 0;

 private:
  char block_[1] = {};
};

TEST(CudaPageLockTest, AsksTheDriverAndClassifiesItsAnswer) {
  struct Case {
    int status;
    PageLockOutcome outcome;
    int cleared;
  };
  for (const Case& c :
       {Case{kCudaSuccess, PageLockOutcome::kLocked, 0},
        Case{kCudaErrorMemoryAllocation, PageLockOutcome::kRefused, 1},
        Case{kCudaErrorAlreadyMapped, PageLockOutcome::kRefused, 1},
        Case{1, PageLockOutcome::kFailed, 0}}) {
    SCOPED_TRACE(c.status);
    FakeCuda driver;
    driver.status = c.status;
    int cuda_error = -1;

    const PageLockAttempt attempt = driver.Lock(4096, &cuda_error);

    EXPECT_EQ(attempt.outcome, c.outcome);
    EXPECT_EQ(attempt.data,
              c.status == kCudaSuccess ? driver.block() : nullptr);
    EXPECT_EQ(cuda_error, c.status);
    EXPECT_EQ(driver.asked, 1);
    EXPECT_EQ(driver.asked_bytes, 4096u);
    EXPECT_EQ(driver.cleared, c.cleared);
  }
}

// The call of a test, which is a plain function: what it answers and how
// often it was made.
int g_test_call_status = kCudaSuccess;
int g_test_call_asked = 0;
int TestPageLockCall(void** data, size_t bytes) {
  static_cast<void>(bytes);
  ++g_test_call_asked;
  *data = nullptr;
  return g_test_call_status;
}

TEST(CudaPageLockTest, TheCallOfATestIsMadeInTheDriversPlace) {
  struct ScopedCall {
    ScopedCall() { CudaPageLockCallForTest().store(TestPageLockCall); }
    ~ScopedCall() { CudaPageLockCallForTest().store(nullptr); }
  };
  FakeCuda driver;
  g_test_call_status = kCudaErrorAlreadyMapped;
  g_test_call_asked = 0;
  int cuda_error = kCudaSuccess;
  {
    ScopedCall call;
    const PageLockAttempt attempt = driver.Lock(4096, &cuda_error);

    EXPECT_EQ(attempt.outcome, PageLockOutcome::kRefused);
    EXPECT_EQ(attempt.data, nullptr);
  }
  EXPECT_EQ(cuda_error, kCudaErrorAlreadyMapped);
  EXPECT_EQ(g_test_call_asked, 1);
  // The driver was not asked, and the error was cleared the caller's way.
  EXPECT_EQ(driver.asked, 0);
  EXPECT_EQ(driver.cleared, 1);

  // Without the call of the test the driver is asked.
  const PageLockAttempt attempt = driver.Lock(4096, &cuda_error);

  EXPECT_EQ(attempt.outcome, PageLockOutcome::kLocked);
  EXPECT_EQ(attempt.data, driver.block());
  EXPECT_EQ(cuda_error, kCudaSuccess);
  EXPECT_EQ(g_test_call_asked, 1);
  EXPECT_EQ(driver.asked, 1);
}

// The whole of what a caller does: an error that is no refusal leaves no
// buffer and nothing remembered, so the buffer after it is page-locked; a
// refusal leaves the buffer in pageable memory, cleared and remembered.
TEST(CudaPageLockTest, DecidesWhatBecomesOfTheUploadBuffer) {
  FakeCuda driver;
  FakeMemory memory;
  std::atomic<bool> lock_failed{false};
  int cuda_error = kCudaSuccess;
  const auto allocate = [&](size_t bytes) {
    return AllocateUploadBuffer(
        bytes, /*use_locked=*/true, &lock_failed,
        [&](size_t size) { return driver.Lock(size, &cuda_error); },
        [&](size_t size) { return memory.Pageable(size); });
  };

  driver.status = 1;  // cudaErrorInvalidValue
  UploadBuffer buffer = allocate(4096);
  EXPECT_EQ(buffer.data, nullptr);
  EXPECT_FALSE(lock_failed.load());
  EXPECT_EQ(cuda_error, 1);
  EXPECT_EQ(driver.cleared, 0);
  EXPECT_TRUE(memory.pageable_requests.empty());

  driver.status = kCudaSuccess;
  buffer = allocate(4096);
  EXPECT_EQ(buffer.data, driver.block());
  EXPECT_TRUE(buffer.page_locked);
  EXPECT_FALSE(lock_failed.load());
  EXPECT_EQ(driver.asked, 2);

  driver.status = kCudaErrorMemoryAllocation;
  buffer = allocate(8192);
  EXPECT_EQ(buffer.data, memory.pageable_block());
  EXPECT_FALSE(buffer.page_locked);
  EXPECT_TRUE(lock_failed.load());
  EXPECT_EQ(cuda_error, kCudaErrorMemoryAllocation);
  EXPECT_EQ(driver.cleared, 1);
  EXPECT_EQ(memory.pageable_requests, std::vector<size_t>{8192});

  // Remembered: the driver, which would page-lock now, is not asked.
  driver.status = kCudaSuccess;
  buffer = allocate(8192);
  EXPECT_EQ(buffer.data, memory.pageable_block());
  EXPECT_FALSE(buffer.page_locked);
  EXPECT_EQ(driver.asked, 3);
}

TEST(PinnedUploadBuffersEnvTest, IsOnUnlessTheValueIsZero) {
  EXPECT_TRUE(ParsePinnedUploadBuffersEnv(nullptr));
  EXPECT_TRUE(ParsePinnedUploadBuffersEnv(""));
  EXPECT_TRUE(ParsePinnedUploadBuffersEnv("1"));
  EXPECT_FALSE(ParsePinnedUploadBuffersEnv("0"));
}

TEST(PinnedUploadBuffersEnvTest, NamesTheVariable) {
  EXPECT_STREQ(kPinnedUploadBuffersEnv, "LITERT_NVIDIA_PINNED_UPLOAD_BUFFERS");
}

// Tracks distinct fake allocations for multi-buffer group tests, with fault
// injection on individual lock, pageable, and unlock calls.
class FakeGroupMemory {
 public:
  static constexpr int kOk = 0;
  static constexpr int kInvalid = 1;
  static constexpr int kOom = 2;
  static constexpr int kFreeError = 99;

  PageLockAttempt Lock(size_t bytes, int* status) {
    const size_t call = lock_requests.size();
    lock_requests.push_back(bytes);
    const int code = call < lock_statuses.size() ? lock_statuses[call] : kOk;
    *status = code;
    if (code == kOk) {
      void* const ptr = &locked_slots_[next_locked_++];
      return {PageLockOutcome::kLocked, ptr};
    }
    if (IsCudaPageLockRefusal(code)) {
      return {PageLockOutcome::kRefused, nullptr};
    }
    return {PageLockOutcome::kFailed, nullptr};
  }

  void* Pageable(size_t bytes) {
    const size_t call = pageable_requests.size();
    pageable_requests.push_back(bytes);
    if (call < pageable_succeeds.size() && !pageable_succeeds[call]) {
      return nullptr;
    }
    return &pageable_slots_[next_pageable_++];
  }

  int Unlock(void* data) {
    const size_t call = unlocked.size();
    unlocked.push_back(data);
    return call < unlock_statuses.size() ? unlock_statuses[call] : kOk;
  }

  void Release(void* data) { released.push_back(data); }

  UploadBufferError AllocateGroup(const size_t* bytes, size_t count,
                                  std::atomic<bool>* lock_failed,
                                  UploadBuffer* out, bool* all_page_locked) {
    return AllocateUniformUploadBuffers(
        bytes, count,
        [this, lock_failed](size_t size,
                            UploadBuffer* buffer) -> UploadBufferError {
          int lock_status = kOk;
          *buffer = AllocateUploadBuffer(
              size, /*use_locked=*/true, lock_failed,
              [this, &lock_status](size_t req) {
                return Lock(req, &lock_status);
              },
              [this](size_t req) { return Pageable(req); });
          if (buffer->data != nullptr) return {};
          return ClassifyUploadBufferFailure(size, lock_status);
        },
        [this](size_t size) { return Pageable(size); },
        [this](void* data) { return Unlock(data); },
        [this](void* data) { Release(data); }, out, all_page_locked);
  }

  void* locked_slot(size_t index) { return &locked_slots_[index]; }
  void* pageable_slot(size_t index) { return &pageable_slots_[index]; }

  std::vector<int> lock_statuses;
  std::vector<bool> pageable_succeeds;
  std::vector<int> unlock_statuses;
  std::vector<size_t> lock_requests;
  std::vector<size_t> pageable_requests;
  std::vector<void*> unlocked;
  std::vector<void*> released;

 private:
  char locked_slots_[8] = {};
  char pageable_slots_[8] = {};
  size_t next_locked_ = 0;
  size_t next_pageable_ = 0;
};

const char* FakeCudaErrorString(int code) {
  switch (code) {
    case 0:
      return "no error";
    case 1:
      return "invalid argument";
    case kCudaErrorMemoryAllocation:
      return "out of memory";
    case kCudaErrorAlreadyMapped:
      return "resource already mapped";
    case 99:
      return "free host failed";
    case 700:
      return "an illegal memory access was encountered";
    default:
      return "unknown CUDA error";
  }
}

TEST(UploadBufferErrorTest,
     ReportsPageableFailureWithCudaErrorAfterRefusalAndMallocFailure) {
  for (const int refusal :
       {kCudaErrorAlreadyMapped, kCudaErrorMemoryAllocation}) {
    SCOPED_TRACE(refusal);
    FakeGroupMemory memory;
    memory.lock_statuses = {refusal};
    memory.pageable_succeeds = {false};
    std::atomic<bool> lock_failed{false};
    int lock_status = 0;

    const UploadBuffer buffer = AllocateUploadBuffer(
        1032, /*use_locked=*/true, &lock_failed,
        [&](size_t size) { return memory.Lock(size, &lock_status); },
        [&](size_t size) { return memory.Pageable(size); });

    EXPECT_EQ(buffer.data, nullptr);
    EXPECT_TRUE(lock_failed.load());
    EXPECT_EQ(memory.lock_requests, std::vector<size_t>{1032});
    EXPECT_EQ(memory.pageable_requests, std::vector<size_t>{1032});

    const UploadBufferError error =
        ClassifyUploadBufferFailure(1032, lock_status);
    EXPECT_EQ(error.kind, UploadBufferErrorKind::kPageableAllocation);
    EXPECT_EQ(error.bytes, 1032u);
    EXPECT_EQ(error.cuda_error, refusal);
    const std::string formatted = FormatUploadBufferError(
        error, "bounds mask slot", FakeCudaErrorString);
    EXPECT_EQ(formatted,
              std::string("failed to allocate 1032 bytes of pageable host "
                          "memory for bounds mask slot (after cudaMallocHost "
                          "failed: ") +
                  FakeCudaErrorString(refusal) + ")");
  }
}

TEST(UploadBufferErrorTest,
     ReportsPageableFailureWithoutCudaErrorWhenPinningIsSkipped) {
  // Prior refusal latched: driver is not asked and must not be blamed.
  {
    FakeGroupMemory memory;
    memory.pageable_succeeds = {false};
    std::atomic<bool> lock_failed{true};
    int lock_status = 0;

    const UploadBuffer buffer = AllocateUploadBuffer(
        1032, /*use_locked=*/true, &lock_failed,
        [&](size_t size) { return memory.Lock(size, &lock_status); },
        [&](size_t size) { return memory.Pageable(size); });

    EXPECT_EQ(buffer.data, nullptr);
    EXPECT_TRUE(memory.lock_requests.empty());
    EXPECT_EQ(memory.pageable_requests, std::vector<size_t>{1032});

    const UploadBufferError error =
        ClassifyUploadBufferFailure(1032, lock_status);
    EXPECT_EQ(error.kind, UploadBufferErrorKind::kPageableAllocation);
    EXPECT_EQ(error.bytes, 1032u);
    EXPECT_EQ(error.cuda_error, 0);
    const std::string formatted = FormatUploadBufferError(
        error, "bounds mask slot", FakeCudaErrorString);
    EXPECT_EQ(formatted,
              "failed to allocate 1032 bytes of pageable host memory for "
              "bounds mask slot");
    EXPECT_EQ(formatted.find("cudaMallocHost"), std::string::npos);
  }

  // Pinning explicitly disabled (use_locked = false): driver is not asked.
  {
    FakeGroupMemory memory;
    memory.pageable_succeeds = {false};
    std::atomic<bool> lock_failed{false};
    int lock_status = 0;

    const UploadBuffer buffer = AllocateUploadBuffer(
        2048, /*use_locked=*/false, &lock_failed,
        [&](size_t size) { return memory.Lock(size, &lock_status); },
        [&](size_t size) { return memory.Pageable(size); });

    EXPECT_EQ(buffer.data, nullptr);
    EXPECT_FALSE(lock_failed.load());
    EXPECT_TRUE(memory.lock_requests.empty());
    EXPECT_EQ(memory.pageable_requests, std::vector<size_t>{2048});

    const UploadBufferError error =
        ClassifyUploadBufferFailure(2048, lock_status);
    EXPECT_EQ(error.kind, UploadBufferErrorKind::kPageableAllocation);
    EXPECT_EQ(error.bytes, 2048u);
    EXPECT_EQ(error.cuda_error, 0);
    const std::string formatted = FormatUploadBufferError(
        error, "CUDA greedy sampler result", FakeCudaErrorString);
    EXPECT_EQ(formatted,
              "failed to allocate 2048 bytes of pageable host memory for "
              "CUDA greedy sampler result");
    EXPECT_EQ(formatted.find("cudaMallocHost"), std::string::npos);
  }
}

TEST(UploadBufferErrorTest,
     KeepsNonRefusalCudaAndFreeFailuresDistinctFromPageableAllocation) {
  FakeGroupMemory memory;
  memory.lock_statuses = {700};
  std::atomic<bool> lock_failed{false};
  int lock_status = 0;

  const UploadBuffer buffer = AllocateUploadBuffer(
      1032, /*use_locked=*/true, &lock_failed,
      [&](size_t size) { return memory.Lock(size, &lock_status); },
      [&](size_t size) { return memory.Pageable(size); });

  EXPECT_EQ(buffer.data, nullptr);
  EXPECT_FALSE(lock_failed.load());
  EXPECT_TRUE(memory.pageable_requests.empty());

  const UploadBufferError lock_error =
      ClassifyUploadBufferFailure(1032, lock_status);
  EXPECT_EQ(lock_error.kind, UploadBufferErrorKind::kCudaLock);
  EXPECT_EQ(lock_error.bytes, 1032u);
  EXPECT_EQ(lock_error.cuda_error, 700);
  const std::string lock_msg = FormatUploadBufferError(
      lock_error, "bounds mask slot", FakeCudaErrorString);
  EXPECT_EQ(lock_msg,
            "cudaMallocHost bounds mask slot: an illegal memory access was "
            "encountered");
  EXPECT_EQ(lock_msg.find("pageable"), std::string::npos);

  const UploadBufferError free_error{UploadBufferErrorKind::kCudaFree, 100, 1};
  const std::string free_msg = FormatUploadBufferError(
      free_error, "CUDA top-k candidate host results", FakeCudaErrorString);
  EXPECT_EQ(free_msg,
            "cudaFreeHost CUDA top-k candidate host results: invalid argument");
  EXPECT_EQ(free_msg.find("cudaMallocHost"), std::string::npos);
  EXPECT_EQ(free_msg.find("pageable"), std::string::npos);

  EXPECT_EQ(FormatUploadBufferError(UploadBufferError{}, "bounds mask slot",
                                    FakeCudaErrorString),
            "");
}

TEST(UploadBufferGroupTest, KeepsAllPageLockedWhenEveryPinSucceeds) {
  FakeGroupMemory memory;
  std::atomic<bool> lock_failed{false};
  const size_t bytes[3] = {100, 200, 300};
  UploadBuffer out[3];
  bool all_page_locked = false;

  const UploadBufferError error =
      memory.AllocateGroup(bytes, 3, &lock_failed, out, &all_page_locked);

  ASSERT_TRUE(error.ok());
  EXPECT_TRUE(all_page_locked);
  EXPECT_FALSE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, (std::vector<size_t>{100, 200, 300}));
  EXPECT_TRUE(memory.pageable_requests.empty());
  EXPECT_TRUE(memory.unlocked.empty());
  EXPECT_TRUE(memory.released.empty());
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(out[i].data, memory.locked_slot(i));
    EXPECT_TRUE(out[i].page_locked);
  }
}

TEST(UploadBufferGroupTest, ConvertsEarlierPinnedBuffersOnMidwayRefusal) {
  for (const size_t refuse_at : {size_t{1}, size_t{2}}) {
    SCOPED_TRACE(refuse_at);
    FakeGroupMemory memory;
    memory.lock_statuses.assign(refuse_at, FakeGroupMemory::kOk);
    memory.lock_statuses.push_back(kCudaErrorAlreadyMapped);
    std::atomic<bool> lock_failed{false};
    const size_t bytes[3] = {100, 200, 300};
    UploadBuffer out[3];
    bool all_page_locked = true;

    const UploadBufferError error =
        memory.AllocateGroup(bytes, 3, &lock_failed, out, &all_page_locked);

    ASSERT_TRUE(error.ok());
    EXPECT_FALSE(all_page_locked);
    EXPECT_TRUE(lock_failed.load());
    // Refused at `refuse_at`, so subsequent entries did not ask to lock.
    EXPECT_EQ(memory.lock_requests.size(), refuse_at + 1);
    EXPECT_EQ(memory.unlocked.size(), refuse_at);
    for (size_t i = 0; i < refuse_at; ++i) {
      EXPECT_EQ(memory.unlocked[i], memory.locked_slot(i));
    }
    EXPECT_TRUE(memory.released.empty());
    for (int i = 0; i < 3; ++i) {
      EXPECT_NE(out[i].data, nullptr);
      EXPECT_FALSE(out[i].page_locked);
    }
    EXPECT_NE(out[0].data, out[1].data);
    EXPECT_NE(out[1].data, out[2].data);
    EXPECT_NE(out[0].data, out[2].data);
  }
}

TEST(UploadBufferGroupTest, UnwindsRemainingBuffersWhenUnlockFails) {
  for (const size_t fail_unlock_at : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE(fail_unlock_at);
    FakeGroupMemory memory;
    // First two pin, third refuses -> conversion unlocks 0 then 1.
    memory.lock_statuses = {FakeGroupMemory::kOk, FakeGroupMemory::kOk,
                            kCudaErrorMemoryAllocation};
    memory.unlock_statuses.assign(fail_unlock_at, FakeGroupMemory::kOk);
    memory.unlock_statuses.push_back(FakeGroupMemory::kFreeError);
    std::atomic<bool> lock_failed{false};
    const size_t bytes[3] = {100, 200, 300};
    UploadBuffer out[3];
    bool all_page_locked = true;

    const UploadBufferError error =
        memory.AllocateGroup(bytes, 3, &lock_failed, out, &all_page_locked);

    EXPECT_EQ(error.kind, UploadBufferErrorKind::kCudaFree);
    EXPECT_EQ(error.bytes, bytes[fail_unlock_at]);
    EXPECT_EQ(error.cuda_error, FakeGroupMemory::kFreeError);
    EXPECT_EQ(FormatUploadBufferError(error, "top-k candidate results",
                                      FakeCudaErrorString),
              "cudaFreeHost top-k candidate results: free host failed");
    EXPECT_FALSE(all_page_locked);
    for (const UploadBuffer& buffer : out) {
      EXPECT_EQ(buffer.data, nullptr);
      EXPECT_FALSE(buffer.page_locked);
    }
    // Both original pinned buffers were unlocked exactly once (no double free).
    EXPECT_EQ(memory.unlocked, (std::vector<void*>{memory.locked_slot(0),
                                                   memory.locked_slot(1)}));
    if (fail_unlock_at == 0) {
      // Only the third buffer's initial pageable allocation had to be released.
      EXPECT_EQ(memory.released, std::vector<void*>{memory.pageable_slot(0)});
    } else {
      // Buffer 0 was converted (pageable_slot(1)) and buffer 2 was pageable
      // (pageable_slot(0)); both are released during unwind.
      EXPECT_EQ(memory.released, (std::vector<void*>{memory.pageable_slot(1),
                                                     memory.pageable_slot(0)}));
    }
  }
}

TEST(UploadBufferGroupTest, UnwindsRemainingBuffersWhenReplacementFails) {
  for (const size_t fail_replace_at : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE(fail_replace_at);
    FakeGroupMemory memory;
    // First two pin, third refuses -> pageable call 0 is for entry 2,
    // pageable call 1 is replacement for entry 0, call 2 is for entry 1.
    memory.lock_statuses = {FakeGroupMemory::kOk, FakeGroupMemory::kOk,
                            kCudaErrorMemoryAllocation};
    memory.pageable_succeeds = {true, fail_replace_at != 0,
                                fail_replace_at != 1};
    std::atomic<bool> lock_failed{false};
    const size_t bytes[3] = {100, 200, 300};
    UploadBuffer out[3];
    bool all_page_locked = true;

    const UploadBufferError error =
        memory.AllocateGroup(bytes, 3, &lock_failed, out, &all_page_locked);

    EXPECT_EQ(error.kind, UploadBufferErrorKind::kPageableAllocation);
    EXPECT_EQ(error.bytes, bytes[fail_replace_at]);
    EXPECT_EQ(error.cuda_error, 0);
    EXPECT_EQ(FormatUploadBufferError(error, "top-k candidate results",
                                      FakeCudaErrorString),
              "failed to allocate " + std::to_string(bytes[fail_replace_at]) +
                  " bytes of pageable host memory for top-k candidate results");
    EXPECT_FALSE(all_page_locked);
    for (const UploadBuffer& buffer : out) {
      EXPECT_EQ(buffer.data, nullptr);
      EXPECT_FALSE(buffer.page_locked);
    }
    // Both original pinned buffers were unlocked exactly once.
    EXPECT_EQ(memory.unlocked, (std::vector<void*>{memory.locked_slot(0),
                                                   memory.locked_slot(1)}));
    if (fail_replace_at == 0) {
      EXPECT_EQ(memory.released, std::vector<void*>{memory.pageable_slot(0)});
    } else {
      EXPECT_EQ(memory.released, (std::vector<void*>{memory.pageable_slot(1),
                                                     memory.pageable_slot(0)}));
    }
  }
}

TEST(UploadBufferGroupTest, PropagatesNonRefusalErrorAndUnwindsPinned) {
  FakeGroupMemory memory;
  memory.lock_statuses = {FakeGroupMemory::kOk, FakeGroupMemory::kInvalid};
  std::atomic<bool> lock_failed{false};
  const size_t bytes[3] = {100, 200, 300};
  UploadBuffer out[3];
  bool all_page_locked = true;

  const UploadBufferError error =
      memory.AllocateGroup(bytes, 3, &lock_failed, out, &all_page_locked);

  EXPECT_EQ(error.kind, UploadBufferErrorKind::kCudaLock);
  EXPECT_EQ(error.bytes, 200u);
  EXPECT_EQ(error.cuda_error, FakeGroupMemory::kInvalid);
  EXPECT_EQ(FormatUploadBufferError(error, "top-k candidate results",
                                    FakeCudaErrorString),
            "cudaMallocHost top-k candidate results: invalid argument");
  EXPECT_FALSE(all_page_locked);
  EXPECT_FALSE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, (std::vector<size_t>{100, 200}));
  EXPECT_TRUE(memory.pageable_requests.empty());
  EXPECT_EQ(memory.unlocked, std::vector<void*>{memory.locked_slot(0)});
  EXPECT_TRUE(memory.released.empty());
  for (const UploadBuffer& buffer : out) {
    EXPECT_EQ(buffer.data, nullptr);
    EXPECT_FALSE(buffer.page_locked);
  }
}

TEST(UploadBufferGroupTest,
     UnwindsEarlierPinnedWhenMidwayRefusalPageableFails) {
  FakeGroupMemory memory;
  memory.lock_statuses = {FakeGroupMemory::kOk, kCudaErrorAlreadyMapped};
  memory.pageable_succeeds = {false};
  std::atomic<bool> lock_failed{false};
  const size_t bytes[3] = {100, 200, 300};
  UploadBuffer out[3];
  bool all_page_locked = true;

  const UploadBufferError error =
      memory.AllocateGroup(bytes, 3, &lock_failed, out, &all_page_locked);

  EXPECT_EQ(error.kind, UploadBufferErrorKind::kPageableAllocation);
  EXPECT_EQ(error.bytes, 200u);
  EXPECT_EQ(error.cuda_error, kCudaErrorAlreadyMapped);
  EXPECT_EQ(FormatUploadBufferError(error, "top-k candidate results",
                                    FakeCudaErrorString),
            "failed to allocate 200 bytes of pageable host memory for "
            "top-k candidate results (after cudaMallocHost failed: resource "
            "already mapped)");
  EXPECT_FALSE(all_page_locked);
  EXPECT_TRUE(lock_failed.load());
  EXPECT_EQ(memory.lock_requests, (std::vector<size_t>{100, 200}));
  EXPECT_EQ(memory.pageable_requests, std::vector<size_t>{200});
  EXPECT_EQ(memory.unlocked, std::vector<void*>{memory.locked_slot(0)});
  EXPECT_TRUE(memory.released.empty());
  for (const UploadBuffer& buffer : out) {
    EXPECT_EQ(buffer.data, nullptr);
    EXPECT_FALSE(buffer.page_locked);
  }
}

}  // namespace
}  // namespace litert::nvidia
