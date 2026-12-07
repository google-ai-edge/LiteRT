/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/internal/type_id.h"
#include "tensor/runners/ynnpack/runner.h"

#if defined(__unix__) || defined(__APPLE__)
#include <limits.h>
#include <pthread.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/synchronization/blocking_counter.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/backends/ynnpack/arithmetic.h"
#include "tensor/backends/ynnpack/graph.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/runners/common_nnpack/runner_test_suite.h"
#include "tensor/tensor.h"

namespace litert::tensor {

struct YnnpackTestTraits {
  using Tag = YnnpackMixinTag;
  using Runner = YnnpackRunner;

  static constexpr uint32_t kFlagExternalInput = YNN_VALUE_FLAG_EXTERNAL_INPUT;
  static constexpr uint32_t kFlagExternalOutput =
      YNN_VALUE_FLAG_EXTERNAL_OUTPUT;

  // YNNPACK composes 2D convolutions and pooling out of stencil copies,
  // transposes, dots, and reductions; transpose-conv and resize remain
  // unimplemented.
  static constexpr bool kSupportsConv2D = true;
  static constexpr bool kSupportsDepthwiseConv2D = true;
  static constexpr bool kSupportsTransposeConv2D = false;
  static constexpr bool kSupportsResize = false;
  static constexpr bool kSupportsSoftmaxBeta = true;
  static constexpr bool kSupportsSqueezeOfReshapedInput = true;
  static constexpr bool kRejectsInvalidSqueeze = true;
};

INSTANTIATE_TYPED_TEST_SUITE_P(Ynnpack, NnpackRunnerTest, YnnpackTestTraits);

namespace {

using ::absl_testing::StatusIs;
using YnnTensor = Tensor<YnnpackMixinTag>;

// Counts the tasks that ran, and whether any of them ran on the thread that
// scheduled them.
struct TaskCounter {
  std::atomic<int> count{0};
  std::atomic<bool> ran_on_caller{false};
  std::thread::id caller = std::this_thread::get_id();

  static void Run(void* context) {
    auto* counter = static_cast<TaskCounter*>(context);
    if (std::this_thread::get_id() == counter->caller) {
      counter->ran_on_caller.store(true, std::memory_order_relaxed);
    }
    counter->count.fetch_add(1, std::memory_order_release);
  }

  // Returns false if `n` tasks didn't run within a generous timeout.
  bool WaitFor(int n) const {
    const absl::Time deadline = absl::Now() + absl::Seconds(30);
    while (count.load(std::memory_order_acquire) < n) {
      if (absl::Now() > deadline) return false;
      absl::SleepFor(absl::Microseconds(100));
    }
    return true;
  }
};

TEST(YnnpackSchedulerTest, RunsTasksOnBackgroundThreads) {
  for (const absl::Duration spin_duration :
       {absl::ZeroDuration(), YnnpackScheduler::kDefaultSpinDuration}) {
    SCOPED_TRACE(spin_duration);
    YnnpackScheduler scheduler(/*num_background_threads=*/3, spin_duration);
    const ynn_scheduler* vtable = YnnpackScheduler::Vtable();
    EXPECT_EQ(vtable->num_threads(&scheduler), 3);

    TaskCounter counter;
    constexpr int kTasks = 1000;
    for (int i = 0; i < kTasks; ++i) {
      vtable->schedule(&scheduler, &counter, TaskCounter::Run);
    }
    ASSERT_TRUE(counter.WaitFor(kTasks));
    EXPECT_FALSE(counter.ran_on_caller.load(std::memory_order_relaxed));

    // Threads that went to sleep after running out of tasks wake up for new
    // ones.
    absl::SleepFor(absl::Milliseconds(5));
    vtable->schedule(&scheduler, &counter, TaskCounter::Run);
    EXPECT_TRUE(counter.WaitFor(kTasks + 1));
  }
}

TEST(YnnpackSchedulerTest, DestructorRunsPendingTasks) {
  TaskCounter counter;
  absl::Notification release;
  constexpr int kTasks = 100;
  {
    YnnpackScheduler scheduler(/*num_background_threads=*/1);
    const ynn_scheduler* vtable = YnnpackScheduler::Vtable();
    // Keep the only thread busy so the other tasks stay queued.
    vtable->schedule(&scheduler, &release, [](void* context) {
      static_cast<absl::Notification*>(context)->WaitForNotification();
    });
    for (int i = 0; i < kTasks; ++i) {
      vtable->schedule(&scheduler, &counter, TaskCounter::Run);
    }
    release.Notify();
  }
  EXPECT_EQ(counter.count.load(std::memory_order_relaxed), kTasks);
}

TEST(YnnpackSchedulerTest, HasNoThreadsWithoutBackgroundThreads) {
  YnnpackScheduler scheduler(/*num_background_threads=*/0);
  EXPECT_EQ(YnnpackScheduler::Vtable()->num_threads(&scheduler), 0);
}

TEST(YnnpackRunnerTest, RejectsConstantWithTooSmallBuffer) {
  YnnTensor x({.name = "x",
               .type = Type::kFP32,
               .shape = {4},
               .buffer = std::vector<float>{1.f, 2.f}});
  YnnTensor output = Add(x, x);
  EXPECT_EQ(YnnpackRunner::Create({output}).status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(YnnpackSchedulerTest, WakesSleepingWorkers) {
  // A zero spin duration sends idle workers straight to the condition
  // variable, so each wave below must be woken by `Enqueue()`.
  YnnpackScheduler scheduler(/*num_background_threads=*/2,
                             /*spin_duration=*/absl::ZeroDuration());
  const ynn_scheduler* vtable = YnnpackScheduler::Vtable();
  EXPECT_EQ(vtable->num_threads(&scheduler), 2);

  constexpr int kNumTasks = 16;
  for (int wave = 0; wave < 2; ++wave) {
    absl::SleepFor(absl::Milliseconds(10));
    absl::BlockingCounter done(kNumTasks);
    for (int i = 0; i < kNumTasks; ++i) {
      vtable->schedule(&scheduler, &done, [](void* context) {
        static_cast<absl::BlockingCounter*>(context)->DecrementCount();
      });
    }
    done.Wait();
  }
}

TEST(YnnpackRunnerTest, SharesNonOwningThreadpoolAcrossRunners) {
  YnnpackScheduler scheduler(/*num_background_threads=*/2);
  ynn_threadpool_t raw_pool = nullptr;
  ASSERT_EQ(ynn_create_threadpool(YnnpackScheduler::Vtable(), &scheduler,
                                  /*flags=*/0, &raw_pool),
            ynn_status_success);
  YnnpackRunner::ThreadpoolPtr pool(raw_pool);

  const std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  YnnTensor w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = weights});
  YnnTensor x({.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  YnnTensor y = FullyConnected(x, w);

  ASSERT_OK_AND_ASSIGN(YnnpackRunner r1, YnnpackRunner::Create({y}));
  ASSERT_OK(r1.SetThreadpool(pool.get()));
  EXPECT_EQ(r1.threadpool(), pool.get());

  ASSERT_OK_AND_ASSIGN(YnnpackRunner r2, YnnpackRunner::Create({y}));
  ASSERT_OK(r2.SetThreadpool(pool.get()));
  EXPECT_EQ(r2.threadpool(), pool.get());

  const std::vector<float> in1 = {1.0f, 0.0f, 2.0f};
  ASSERT_OK(r1.SetInput(x, in1));
  ASSERT_OK(r1.Run());
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> out1,
                       r1.ReadOutputAs<float>(y));
  EXPECT_FLOAT_EQ(out1.data()[0], 7.0f);
  EXPECT_FLOAT_EQ(out1.data()[1], 16.0f);

  const std::vector<float> in2 = {0.5f, 1.0f, -1.0f};
  ASSERT_OK(r2.SetInput(x, in2));
  ASSERT_OK(r2.Run());
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> out2,
                       r2.ReadOutputAs<float>(y));
  EXPECT_FLOAT_EQ(out2.data()[0], -0.5f);
  EXPECT_FLOAT_EQ(out2.data()[1], 1.0f);
  EXPECT_THAT(r2.SetThreadpool(pool.get()),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST(YnnpackRunnerTest, SetThreadpoolNullptrAndSetNumThreadsResetState) {
  YnnpackScheduler scheduler(/*num_background_threads=*/2);
  ynn_threadpool_t raw_pool = nullptr;
  ASSERT_EQ(ynn_create_threadpool(YnnpackScheduler::Vtable(), &scheduler,
                                  /*flags=*/0, &raw_pool),
            ynn_status_success);
  YnnpackRunner::ThreadpoolPtr pool(raw_pool);

  const std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  YnnTensor w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = weights});
  YnnTensor x({.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  YnnTensor y = FullyConnected(x, w);

  // `SetThreadpool(nullptr)` after `SetNumThreads(> 1)` resets to
  // single-threaded execution rather than spawning a private thread pool.
  ASSERT_OK_AND_ASSIGN(YnnpackRunner r1, YnnpackRunner::Create({y}));
  ASSERT_OK(r1.SetNumThreads(2));
  ASSERT_OK(r1.SetThreadpool(nullptr));
  const std::vector<float> in = {1.0f, 0.0f, 2.0f};
  ASSERT_OK(r1.SetInput(x, in));
  ASSERT_OK(r1.Run());
  EXPECT_EQ(r1.threadpool(), nullptr);
  ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> out1,
                       r1.ReadOutputAs<float>(y));
  EXPECT_FLOAT_EQ(out1.data()[0], 7.0f);
  EXPECT_FLOAT_EQ(out1.data()[1], 16.0f);

  // `SetNumThreads(> 1)` after `SetThreadpool(pool)` clears the external pool
  // and creates a private thread pool.
  ASSERT_OK_AND_ASSIGN(YnnpackRunner r2, YnnpackRunner::Create({y}));
  ASSERT_OK(r2.SetThreadpool(pool.get()));
  ASSERT_OK(r2.SetNumThreads(2));
  EXPECT_EQ(r2.threadpool(), nullptr);
  ASSERT_OK(r2.SetInput(x, in));
  ASSERT_OK(r2.Run());
  EXPECT_NE(r2.threadpool(), nullptr);
  EXPECT_NE(r2.threadpool(), pool.get());
}

TEST(YnnpackRunnerTest, RunWithStackSizePropagatesStatus) {
  int value = 0;
  EXPECT_OK(internal::RunWithStackSize([&]() {
    value = 42;
    return absl::OkStatus();
  }));
  EXPECT_EQ(value, 42);

  EXPECT_THAT(internal::RunWithStackSize(
                  []() { return absl::InvalidArgumentError("boom"); }),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

#if defined(__unix__) || defined(__APPLE__)
TEST(YnnpackRunnerTest, CompilesDeepGraphOnConstrainedCallerStack) {
  YnnTensor x({.name = "x", .type = Type::kFP32, .shape = {1, 32}});
  YnnTensor bias({.name = "b",
                  .type = Type::kFP32,
                  .shape = {1, 32},
                  .buffer = std::vector<float>(32, 0.5f)});
  YnnTensor cur = x;
  // 512 unfused reductions + elementwise stages create a deep chain of nested
  // Slinky `allocate` scopes during runtime compilation. Build the graph on
  // the test thread so recursive `shared_ptr` destruction does not exhaust the
  // constrained stack under sanitizers while `Run()` still compiles on it.
  for (int i = 0; i < 512; ++i) {
    YnnTensor mean = Mean(cur, /*axes=*/{1}, /*keep_dims=*/true);
    cur = Add(Sub(cur, mean), bias);
  }
  ASSERT_OK_AND_ASSIGN(YnnpackRunner runner, YnnpackRunner::Create({cur}));

  float value = 0.0f;
  const pthread_t caller_thread = pthread_self();
  const int64_t min_stack = PTHREAD_STACK_MIN;
  const size_t constrained_stack = std::max<size_t>(
      min_stack > 0 ? static_cast<size_t>(min_stack) : 0, 256 * 1024);
  ASSERT_OK(internal::RunWithStackSize(
      [&]() -> absl::Status {
        if (pthread_equal(pthread_self(), caller_thread)) {
          return absl::InternalError(
              "RunWithStackSize fell back to caller thread");
        }
        std::vector<float> in(32, 1.0f);
        if (absl::Status s = runner.SetInput(x, in); !s.ok()) {
          return s;
        }
        if (absl::Status s = runner.Run(); !s.ok()) {
          return s;
        }
        absl::StatusOr<LockedBufferSpan<const float>> out =
            runner.ReadOutputAs<float>(cur);
        if (!out.ok()) return out.status();
        value = out->data()[0];
        return absl::OkStatus();
      },
      constrained_stack));
  EXPECT_NEAR(value, 0.5f, 1e-4f);
}
#endif

class FakeAddressStableBuffer : public Buffer {
 public:
  explicit FakeAddressStableBuffer(std::vector<int8_t> data)
      : data_(std::move(data)) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<FakeAddressStableBuffer>();
  }

  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }
  absl::StatusOr<size_t> ByteSize() const override { return data_.size(); }
  LockedBufferSpan<const std::byte> Lock() override {
    return LockedBufferSpan<const std::byte>::Unowned(
        reinterpret_cast<const std::byte*>(data_.data()), data_.size());
  }
  bool HasStableAddressAfterRelease() const override { return true; }
  void ReleaseMaterializedData() override { ++release_calls_; }

  int release_calls() const { return release_calls_; }

 private:
  std::vector<int8_t> data_;
  int release_calls_ = 0;
};

TEST(YnnpackRunnerTest, ReleasesSubgraphAndPinsHeapWeightsUntilDestroy) {
  constexpr int kDim = 256;
  std::vector<int8_t> raw_weights(static_cast<size_t>(kDim) * kDim, 0);
  for (int r = 0; r < kDim; ++r) {
    raw_weights[static_cast<size_t>(r) * kDim + r] = 2;
  }
  std::shared_ptr<OwningCpuBuffer> weight_buf =
      OwningCpuBuffer::Copy<Type::kI8>(raw_weights);
  std::weak_ptr<Buffer> weak_buf = weight_buf;
  auto quant = std::make_shared<PerChannelAffineQuantization>(
      std::vector<float>(kDim, 0.5f), ZeroPoints{}, /*quantized_dimension=*/0);

  YnnTensor x({.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
  YnnTensor y;
  {
    YnnTensor w({.name = "w",
                 .type = Type::kI8,
                 .shape = {kDim, kDim},
                 .buffer = std::move(weight_buf),
                 .quantization = std::move(quant)});
    y = FullyConnected(x, w);
  }
  {
    auto runner_or = YnnpackRunner::Create({y});
    ASSERT_TRUE(runner_or.ok());
    YnnpackRunner runner = std::move(*runner_or);
    // Drop graph producer so only `runner` holds `weight_buf` before prepare.
    y.GetRaw().group->producer.reset();
    EXPECT_FALSE(weak_buf.expired());

    ASSERT_TRUE(runner.PrepareRuntime().ok());
    EXPECT_EQ(static_cast<const YnnpackGraph&>(runner.graph()).GetSubgraph(),
              nullptr);
    // Heap-backed buffers stay pinned for YNNPACK `constant_cache()` ABA
    // safety until the runtime is destroyed.
    EXPECT_FALSE(weak_buf.expired());

    std::vector<float> input(kDim);
    for (int i = 0; i < kDim; ++i) {
      input[i] = static_cast<float>((i % 7) - 3);
    }
    ASSERT_TRUE(runner.SetInput(x, input).ok());
    ASSERT_TRUE(runner.Run().ok());
    auto out_or = runner.ReadOutputAs<float>(y);
    ASSERT_TRUE(out_or.ok());
    ASSERT_EQ(out_or->size(), kDim);
    for (int i = 0; i < kDim; ++i) {
      EXPECT_NEAR(out_or->data()[i], input[i], 0.05f);
    }
  }
  EXPECT_TRUE(weak_buf.expired());
}

TEST(YnnpackRunnerTest, ReleasesAddressStablePackedOnlyWeightsAndGuardsFallback) {
  constexpr int kDim = 256;
  std::vector<int8_t> raw_weights(static_cast<size_t>(kDim) * kDim, 0);
  for (int r = 0; r < kDim; ++r) {
    raw_weights[static_cast<size_t>(r) * kDim + r] = 2;
  }

  // Case 1: Address-stable packed-only weight is advised via
  // `ReleaseMaterializedData()` while staying pinned until runner destruction.
  {
    auto stable_buf = std::make_shared<FakeAddressStableBuffer>(raw_weights);
    auto quant = std::make_shared<PerChannelAffineQuantization>(
        std::vector<float>(kDim, 0.5f), ZeroPoints{},
        /*quantized_dimension=*/0);
    YnnTensor x({.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    YnnTensor w({.name = "w",
                 .type = Type::kI8,
                 .shape = {kDim, kDim},
                 .buffer = stable_buf,
                 .quantization = std::move(quant)});
    YnnTensor y = FullyConnected(x, w);
    ASSERT_OK_AND_ASSIGN(YnnpackRunner runner, YnnpackRunner::Create({y}));
    ASSERT_OK(runner.PrepareRuntime());
    EXPECT_EQ(stable_buf->release_calls(), 1);
  }

  // Case 2: Blockwise weight with block_size < 32 is NOT marked packed_only.
  {
    auto stable_buf = std::make_shared<FakeAddressStableBuffer>(raw_weights);
    auto quant = std::make_shared<BlockwiseQuantization>(
        std::vector<float>(kDim * (kDim / 16), 0.5f), ZeroPoints{},
        /*block_size=*/16, /*quantized_dimension=*/0);
    YnnTensor x({.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    YnnTensor w({.name = "w",
                 .type = Type::kI8,
                 .shape = {kDim, kDim},
                 .buffer = stable_buf,
                 .quantization = std::move(quant)});
    YnnTensor y = FullyConnected(x, w);
    ASSERT_OK_AND_ASSIGN(YnnpackRunner runner, YnnpackRunner::Create({y}));
    ASSERT_OK(runner.PrepareRuntime());
    EXPECT_EQ(stable_buf->release_calls(), 0);
  }

  // Case 3: Quantized weight that takes the fallback `FullyConnected` path
  // (e.g. `quantized_dimension == 1`, where `CanUseQuantizedDot` is false) is
  // NOT marked packed_only.
  {
    auto stable_buf = std::make_shared<FakeAddressStableBuffer>(raw_weights);
    auto quant = std::make_shared<PerChannelAffineQuantization>(
        std::vector<float>(kDim, 0.5f), ZeroPoints{},
        /*quantized_dimension=*/1);
    YnnTensor x({.name = "x", .type = Type::kFP32, .shape = {1, kDim}});
    YnnTensor w({.name = "w",
                 .type = Type::kI8,
                 .shape = {kDim, kDim},
                 .buffer = stable_buf,
                 .quantization = std::move(quant)});
    YnnTensor y = FullyConnected(x, w);
    ASSERT_OK_AND_ASSIGN(YnnpackRunner runner, YnnpackRunner::Create({y}));
    ASSERT_OK(runner.PrepareRuntime());
    EXPECT_EQ(stable_buf->release_calls(), 0);
  }
}

}  // namespace
}  // namespace litert::tensor
