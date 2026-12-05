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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "ynnpack/include/ynnpack.h"  // from @XNNPACK
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/synchronization/blocking_counter.h"  // from @com_google_absl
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

  // YNNPACK has no convolution, pooling or resize primitives. These would have
  // to be composed out of stencil copies and dots, which isn't implemented.
  static constexpr bool kSupportsConv2D = false;
  static constexpr bool kSupportsDepthwiseConv2D = false;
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
