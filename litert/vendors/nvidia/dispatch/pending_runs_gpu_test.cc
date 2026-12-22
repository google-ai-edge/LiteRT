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

// PendingRuns with runs that are work on a CUDA stream, as the invocations of
// the dispatch library are. Links no TensorRT, so it runs where only CUDA is
// installed.

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/vendors/nvidia/dispatch/pending_runs.h"

namespace litert::nvidia {
namespace {

std::vector<uint8_t> Pattern(size_t bytes, uint8_t seed) {
  std::vector<uint8_t> out(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<uint8_t>((seed + i * 37) & 0xff);
  }
  return out;
}

// A run of the tests: work queued on a stream of its own, like an invocation
// context's.
struct StreamRun {
  cudaStream_t stream = nullptr;
  int completions = 0;
  // Whether the stream had run everything when the completion returned.
  bool idle_after_completion = false;
};

// Waits for the run's stream, as the dispatch library's completion does.
int CompleteStreamRun(void* owner) {
  auto* run = static_cast<StreamRun*>(owner);
  ++run->completions;
  const cudaError_t status = cudaStreamSynchronize(run->stream);
  run->idle_after_completion = cudaStreamQuery(run->stream) == cudaSuccess;
  return status;
}

class PendingRunsGpuTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
    ASSERT_GE(count, 1) << "this test needs a CUDA device";
    for (StreamRun* run : {&run1_, &run2_}) {
      ASSERT_EQ(cudaStreamCreateWithFlags(&run->stream, cudaStreamNonBlocking),
                cudaSuccess);
    }
  }

  void TearDown() override {
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (StreamRun* run : {&run1_, &run2_}) {
      if (run->stream != nullptr) {
        EXPECT_EQ(cudaStreamDestroy(run->stream), cudaSuccess);
      }
    }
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

  // Queues a copy of `bytes` bytes from `input` to `output` on the stream of
  // `run`, and leaves it pending as a run with that input and that output.
  void DeferCopy(StreamRun& run, const uint8_t* input, uint8_t* output,
                 size_t bytes) {
    ASSERT_EQ(cudaMemcpyAsync(output, input, bytes, cudaMemcpyDeviceToDevice,
                              run.stream),
              cudaSuccess);
    pending_.Add(PendingRuns::Run{
        .owner = &run,
        .complete = &CompleteStreamRun,
        .ranges = {{reinterpret_cast<uintptr_t>(input), bytes},
                   {reinterpret_cast<uintptr_t>(output), bytes}},
    });
  }

  PendingRuns pending_;
  StreamRun run1_;
  StreamRun run2_;
  std::vector<void*> buffers_;
};

TEST_F(PendingRunsGpuTest, DefaultOffNothingPendingLeavesTheDeviceAlone) {
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(pending_.JoinAll(), 0);
  EXPECT_EQ(pending_.JoinIfOverlapping(0, 1), 0);
  EXPECT_EQ(pending_.JoinOwner(&run1_), 0);

  EXPECT_EQ(run1_.completions, 0);
  EXPECT_EQ(pending_.stats().joins, 0u);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(PendingRunsGpuTest, EndOfTheScopeWaitsForTheRun) {
  const std::vector<uint8_t> data = Pattern(1 << 20, 11);
  uint8_t* input = AllocateWith(data);
  uint8_t* output = AllocateWith(Pattern(data.size(), 99));

  ASSERT_EQ(pending_.BeginScope(), 0);
  DeferCopy(run1_, input, output, data.size());
  EXPECT_FALSE(pending_.Empty());
  ASSERT_EQ(pending_.EndScope(), 0);

  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(run1_.completions, 1);
  EXPECT_TRUE(run1_.idle_after_completion);
  EXPECT_EQ(Read(output, data.size()), data);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

TEST_F(PendingRunsGpuTest, JoinByRangeWaitsOnlyForBuffersOfARun) {
  const std::vector<uint8_t> data = Pattern(1 << 16, 23);
  uint8_t* input = AllocateWith(data);
  uint8_t* output = AllocateWith(Pattern(data.size(), 3));
  uint8_t* other = AllocateWith(Pattern(data.size(), 5));

  ASSERT_EQ(pending_.BeginScope(), 0);
  DeferCopy(run1_, input, output, data.size());
  // A buffer that the run neither reads nor writes.
  ASSERT_EQ(pending_.JoinIfOverlapping(reinterpret_cast<uintptr_t>(other),
                                       data.size()),
            0);
  EXPECT_FALSE(pending_.Empty());
  EXPECT_EQ(run1_.completions, 0);

  // The last byte of its output.
  ASSERT_EQ(pending_.JoinIfOverlapping(
                reinterpret_cast<uintptr_t>(output) + data.size() - 1, 1),
            0);
  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(run1_.completions, 1);
  EXPECT_TRUE(run1_.idle_after_completion);
  EXPECT_EQ(Read(output, data.size()), data);

  // Its input as well.
  DeferCopy(run1_, input, other, data.size());
  ASSERT_EQ(
      pending_.JoinIfOverlapping(reinterpret_cast<uintptr_t>(input) + 100, 8),
      0);
  EXPECT_EQ(run1_.completions, 2);
  EXPECT_EQ(Read(other, data.size()), data);
  ASSERT_EQ(pending_.EndScope(), 0);
  EXPECT_EQ(run1_.completions, 2);
}

TEST_F(PendingRunsGpuTest, JoinByOwnerWaitsForEveryPendingRun) {
  const std::vector<uint8_t> data1 = Pattern(1 << 16, 41);
  const std::vector<uint8_t> data2 = Pattern(1 << 16, 67);
  uint8_t* input1 = AllocateWith(data1);
  uint8_t* output1 = AllocateWith(Pattern(data1.size(), 7));
  uint8_t* input2 = AllocateWith(data2);
  uint8_t* output2 = AllocateWith(Pattern(data2.size(), 9));
  StreamRun unknown;

  ASSERT_EQ(pending_.BeginScope(), 0);
  DeferCopy(run1_, input1, output1, data1.size());
  DeferCopy(run2_, input2, output2, data2.size());
  // An owner without a pending run.
  ASSERT_EQ(pending_.JoinOwner(&unknown), 0);
  EXPECT_FALSE(pending_.Empty());

  // The second run's owner: both runs, on their two streams, are waited for.
  ASSERT_EQ(pending_.JoinOwner(&run2_), 0);

  EXPECT_TRUE(pending_.Empty());
  EXPECT_EQ(run1_.completions, 1);
  EXPECT_EQ(run2_.completions, 1);
  EXPECT_TRUE(run1_.idle_after_completion);
  EXPECT_TRUE(run2_.idle_after_completion);
  EXPECT_EQ(Read(output1, data1.size()), data1);
  EXPECT_EQ(Read(output2, data2.size()), data2);
  ASSERT_EQ(pending_.EndScope(), 0);
  const PendingRuns::Stats stats = pending_.stats();
  EXPECT_EQ(stats.scopes, 1u);
  EXPECT_EQ(stats.deferred_runs, 2u);
  EXPECT_EQ(stats.joins, 3u);
  EXPECT_EQ(stats.joins_that_found_runs, 1u);
}

TEST_F(PendingRunsGpuTest, JoinWaitsForLargeWorkThatIsStillRunning) {
  // Enough work that the stream is very likely still busy at the join.
  constexpr size_t kBytes = size_t{256} << 20;
  constexpr int kCopies = 8;
  uint8_t* input = Allocate(kBytes);
  uint8_t* output = Allocate(kBytes);
  ASSERT_NE(input, nullptr);
  ASSERT_NE(output, nullptr);
  ASSERT_EQ(cudaMemset(input, 0x5a, kBytes), cudaSuccess);
  ASSERT_EQ(cudaMemset(output, 0, kBytes), cudaSuccess);
  // A marker at the very end, which the last bytes of a copy carry.
  const std::vector<uint8_t> marker = Pattern(4096, 201);
  ASSERT_EQ(cudaMemcpy(input + kBytes - marker.size(), marker.data(),
                       marker.size(), cudaMemcpyHostToDevice),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  ASSERT_EQ(pending_.BeginScope(), 0);
  for (int i = 0; i < kCopies - 1; ++i) {
    ASSERT_EQ(cudaMemcpyAsync(output, input, kBytes, cudaMemcpyDeviceToDevice,
                              run1_.stream),
              cudaSuccess);
  }
  DeferCopy(run1_, input, output, kBytes);
  ASSERT_EQ(pending_.JoinAll(), 0);

  EXPECT_EQ(run1_.completions, 1);
  EXPECT_TRUE(run1_.idle_after_completion);
  EXPECT_EQ(Read(output + kBytes - marker.size(), marker.size()), marker);
  EXPECT_EQ(Read(output, 4096), std::vector<uint8_t>(4096, 0x5a));
  ASSERT_EQ(pending_.EndScope(), 0);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
}

}  // namespace
}  // namespace litert::nvidia
