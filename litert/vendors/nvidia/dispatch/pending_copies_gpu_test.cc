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

// PendingCopies with the CUDA calls of the dispatch library, on a device.
// Links no TensorRT, so it runs where only CUDA is installed.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/dispatch/pending_copies.h"
#include "litert/vendors/nvidia/dispatch/pending_copies_cuda.h"

namespace litert::nvidia {
namespace {

std::vector<uint8_t> Pattern(size_t bytes, uint8_t seed) {
  std::vector<uint8_t> out(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<uint8_t>((seed + i * 37) & 0xff);
  }
  return out;
}

class PendingCopiesGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
    ASSERT_GE(count, 1) << "this test needs a CUDA device";
    ASSERT_EQ(cudaGetDevice(&device_), cudaSuccess);
  }

  void TearDown() override {
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (void* buffer : buffers_) {
      EXPECT_EQ(cudaFree(buffer), cudaSuccess);
    }
  }

  // A device buffer of `bytes` bytes, freed by the fixture.
  uint8_t* Allocate(size_t bytes) {
    void* buffer = nullptr;
    EXPECT_EQ(cudaMalloc(&buffer, bytes), cudaSuccess);
    if (buffer != nullptr) {
      buffers_.push_back(buffer);
    }
    return static_cast<uint8_t*>(buffer);
  }

  // A device buffer that holds `bytes`.
  uint8_t* AllocateWith(const std::vector<uint8_t>& bytes) {
    uint8_t* buffer = Allocate(bytes.size());
    EXPECT_EQ(
        cudaMemcpy(buffer, bytes.data(), bytes.size(), cudaMemcpyHostToDevice),
        cudaSuccess);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return buffer;
  }

  std::vector<uint8_t> Read(const uint8_t* buffer, size_t bytes) {
    std::vector<uint8_t> out(bytes);
    EXPECT_EQ(cudaMemcpy(out.data(), buffer, bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    return out;
  }

  // Launches a copy on the NULL stream, as the dispatch library's copies are,
  // and notes it.
  void QueueCopy(const uint8_t* src, uint8_t* dst, size_t bytes) {
    ASSERT_EQ(
        cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, nullptr),
        cudaSuccess);
    const PendingCopies::Range ranges[] = {
        {reinterpret_cast<uintptr_t>(src), bytes},
        {reinterpret_cast<uintptr_t>(dst), bytes},
    };
    ASSERT_EQ(pending_.NoteQueued(device_, ranges, 2, bytes), 0);
  }

  static bool NullStreamIdle() {
    const cudaError_t status = cudaStreamQuery(nullptr);
    if (status != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
    }
    return status == cudaSuccess;
  }

  PendingCopies pending_{CudaPendingCopyOps()};
  int device_ = -1;
  std::vector<void*> buffers_;
};

TEST_F(PendingCopiesGpuTest, DefaultOffNothingPendingLeavesTheDeviceAlone) {
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(pending_.Join(), 0);
  EXPECT_EQ(pending_.JoinIfOverlapping(0, 1), 0);

  EXPECT_EQ(pending_.stats().joins, 0u);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(PendingCopiesGpuTest, JoinWaitsForTheQueuedCopy) {
  const std::vector<uint8_t> data = Pattern(4096, 11);
  uint8_t* src = AllocateWith(data);
  uint8_t* dst = AllocateWith(Pattern(4096, 99));

  QueueCopy(src, dst, data.size());
  EXPECT_FALSE(pending_.Empty());
  ASSERT_EQ(pending_.Join(), 0);

  EXPECT_TRUE(pending_.Empty());
  EXPECT_TRUE(NullStreamIdle());
  EXPECT_EQ(Read(dst, data.size()), data);
  int device = -1;
  ASSERT_EQ(cudaGetDevice(&device), cudaSuccess);
  EXPECT_EQ(device, device_);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(PendingCopiesGpuTest, QueuedCopiesRunInTheOrderTheyWereQueued) {
  const std::vector<uint8_t> data = Pattern(1 << 20, 23);
  uint8_t* a = AllocateWith(data);
  uint8_t* b = AllocateWith(Pattern(data.size(), 101));
  uint8_t* c = AllocateWith(Pattern(data.size(), 173));

  // c gets what a held, through b.
  QueueCopy(a, b, data.size());
  QueueCopy(b, c, data.size());
  ASSERT_EQ(pending_.Join(), 0);

  EXPECT_EQ(Read(b, data.size()), data);
  EXPECT_EQ(Read(c, data.size()), data);
  const PendingCopies::Stats stats = pending_.stats();
  EXPECT_EQ(stats.queued_calls, 2u);
  EXPECT_EQ(stats.queued_copies, 2u);
  EXPECT_EQ(stats.queued_bytes, 2 * data.size());
  EXPECT_EQ(stats.joins, 1u);
}

TEST_F(PendingCopiesGpuTest, SecondJoinHasNothingToWaitFor) {
  const std::vector<uint8_t> data = Pattern(4096, 41);
  uint8_t* src = AllocateWith(data);
  uint8_t* dst = AllocateWith(Pattern(4096, 7));

  QueueCopy(src, dst, data.size());
  ASSERT_EQ(pending_.Join(), 0);
  ASSERT_EQ(pending_.Join(), 0);

  EXPECT_EQ(pending_.stats().joins, 1u);
  EXPECT_EQ(Read(dst, data.size()), data);
}

TEST_F(PendingCopiesGpuTest, JoinIfOverlappingWaitsOnlyForBuffersOfTheCopy) {
  const std::vector<uint8_t> data = Pattern(1 << 16, 67);
  uint8_t* src = AllocateWith(data);
  uint8_t* dst = AllocateWith(Pattern(data.size(), 3));
  uint8_t* other = AllocateWith(Pattern(data.size(), 5));

  QueueCopy(src, dst, data.size());
  // A buffer that the copy neither reads nor writes.
  ASSERT_EQ(pending_.JoinIfOverlapping(reinterpret_cast<uintptr_t>(other),
                                       data.size()),
            0);
  EXPECT_FALSE(pending_.Empty());
  EXPECT_EQ(pending_.stats().joins, 0u);

  // The last byte of the destination.
  ASSERT_EQ(pending_.JoinIfOverlapping(
                reinterpret_cast<uintptr_t>(dst) + data.size() - 1, 1),
            0);
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(pending_.stats().joins, 1u);
  EXPECT_TRUE(NullStreamIdle());
  EXPECT_EQ(Read(dst, data.size()), data);

  // The source as well.
  QueueCopy(src, other, data.size());
  ASSERT_EQ(
      pending_.JoinIfOverlapping(reinterpret_cast<uintptr_t>(src) + 100, 8), 0);
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(pending_.stats().joins, 2u);
  EXPECT_EQ(Read(other, data.size()), data);
}

TEST_F(PendingCopiesGpuTest, JoinWaitsForLargeCopiesThatAreStillRunning) {
  // Enough work that the stream is very likely still busy at the join.
  constexpr size_t kBytes = size_t{256} << 20;
  constexpr int kCopies = 8;
  uint8_t* src = Allocate(kBytes);
  uint8_t* dst = Allocate(kBytes);
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  ASSERT_EQ(cudaMemset(src, 0x5a, kBytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(dst, 0, kBytes), cudaSuccess);
  // A marker at the very end, which the last bytes of a copy carry.
  const std::vector<uint8_t> marker = Pattern(4096, 201);
  ASSERT_EQ(cudaMemcpy(src + kBytes - marker.size(), marker.data(),
                       marker.size(), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  for (int i = 0; i < kCopies; ++i) {
    QueueCopy(src, dst, kBytes);
  }
  // The calls that ask about a busy stream leave no error behind.
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(pending_.Join(), 0);

  EXPECT_TRUE(NullStreamIdle());
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  EXPECT_EQ(Read(dst + kBytes - marker.size(), marker.size()), marker);
  EXPECT_EQ(Read(dst, 4096), std::vector<uint8_t>(4096, 0x5a));
  const PendingCopies::Stats stats = pending_.stats();
  EXPECT_EQ(stats.queued_calls, static_cast<uint64_t>(kCopies));
  EXPECT_EQ(stats.joins, 1u);
  EXPECT_LE(stats.joins_that_waited, 1u);
  // Whether the join found the stream busy depends on the device's speed: it
  // is reported, not required.
  RecordProperty("joins_that_waited", std::to_string(stats.joins_that_waited));
}

}  // namespace
}  // namespace litert::nvidia
