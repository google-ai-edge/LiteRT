/* Copyright 2025 Google LLC.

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

#include "tensor/runners/xnnpack/runner.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "xnnpack.h"  // from @XNNPACK
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/backends/xnnpack/arithmetic.h"
#include "tensor/backends/xnnpack/conversion.h"
#include "tensor/backends/xnnpack/graph.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/internal/graph.h"
#include "tensor/runners/common_nnpack/runner_test_suite.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"
#include "pthreadpool.h"  // from @pthreadpool

namespace litert::tensor {

struct XnnpackTestTraits {
  using Tag = XnnpackMixinTag;
  using Runner = XnnpackRunner;

  static constexpr uint32_t kFlagExternalInput = XNN_VALUE_FLAG_EXTERNAL_INPUT;
  static constexpr uint32_t kFlagExternalOutput =
      XNN_VALUE_FLAG_EXTERNAL_OUTPUT;

  static constexpr bool kSupportsConv2D = true;
  static constexpr bool kSupportsDepthwiseConv2D = true;
  static constexpr bool kSupportsTransposeConv2D = true;
  static constexpr bool kSupportsResize = true;
  static constexpr bool kSupportsSoftmaxBeta = false;
  // TODO(b/574438217): Enable once the XNNPACK backend is fixed. Its squeeze
  // freezes the dimensions it keeps, so reshaping the input fails in
  // `xnn_reshape_runtime`.
  static constexpr bool kSupportsSqueezeOfReshapedInput = false;
  // TODO(b/574438217): Enable once the XNNPACK backend rejects squeezing a
  // dimension whose extent isn't 1.
  static constexpr bool kRejectsInvalidSqueeze = false;
};

INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, NnpackRunnerTest, XnnpackTestTraits);

TEST(XnnpackRunnerTest, SoftmaxRejectsBetaNotEqualToOne) {
  Tensor<XnnpackMixinTag> input({.name = "input",
                                 .type = Type::kFP32,
                                 .shape = {2},
                                 .buffer = std::vector<float>{0.f, 0.f}});
  Tensor<XnnpackMixinTag> output = Softmax(input, /*beta=*/2.0f);

  auto runner = XnnpackRunner::Create({output});
  EXPECT_TRUE(absl::IsUnimplemented(runner.status()));
}

TEST(XnnpackRunnerTest, SharesWeightsCacheAndWorkspaceAcrossRunners) {
  ASSERT_EQ(xnn_initialize(/*allocator=*/nullptr), xnn_status_success);
  xnn_weights_cache_t raw_weights_cache = nullptr;
  ASSERT_EQ(xnn_create_weights_cache(&raw_weights_cache), xnn_status_success);
  std::unique_ptr<xnn_weights_cache_provider,
                  decltype(&xnn_delete_weights_cache)>
      weights_cache(raw_weights_cache, &xnn_delete_weights_cache);
  xnn_workspace_t raw_workspace = nullptr;
  ASSERT_EQ(xnn_create_workspace(&raw_workspace), xnn_status_success);
  std::unique_ptr<xnn_workspace, decltype(&xnn_release_workspace)> workspace(
      raw_workspace, &xnn_release_workspace);

  std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = weights});

  Tensor<XnnpackMixinTag> x_prefill(
      {.name = "x_prefill", .type = Type::kFP32, .shape = {2, 3}});
  Tensor<XnnpackMixinTag> y_prefill = FullyConnected(x_prefill, w);

  Tensor<XnnpackMixinTag> x_decode(
      {.name = "x_decode", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> y_decode = FullyConnected(x_decode, w);

  auto prefill_runner = XnnpackRunner::Create({y_prefill});
  ASSERT_TRUE(prefill_runner.ok());
  prefill_runner->SetWeightsCache(weights_cache.get());
  prefill_runner->SetWorkspace(workspace.get());
  ASSERT_TRUE(prefill_runner->PrepareRuntime().ok());

  auto decode_runner = XnnpackRunner::Create({y_decode});
  ASSERT_TRUE(decode_runner.ok());
  decode_runner->SetWeightsCache(weights_cache.get());
  decode_runner->SetWorkspace(workspace.get());
  ASSERT_TRUE(decode_runner->PrepareRuntime().ok());
  EXPECT_EQ(decode_runner->workspace(), workspace.get());
  ASSERT_EQ(xnn_finalize_weights_cache(
                weights_cache.get(), xnn_weights_cache_finalization_kind_soft),
            xnn_status_success);

  const std::vector<float> prefill_in = {1.0f, 0.0f, 2.0f, 0.5f, 1.0f, -1.0f};
  ASSERT_TRUE(prefill_runner->SetInput(x_prefill, prefill_in).ok());
  ASSERT_TRUE(prefill_runner->Run().ok());
  auto prefill_out = prefill_runner->ReadOutputAs<float>(y_prefill);
  ASSERT_TRUE(prefill_out.ok());
  ASSERT_EQ(prefill_out->size(), 4u);
  EXPECT_FLOAT_EQ(prefill_out->data()[0], 7.0f);
  EXPECT_FLOAT_EQ(prefill_out->data()[1], 16.0f);
  EXPECT_FLOAT_EQ(prefill_out->data()[2], -0.5f);
  EXPECT_FLOAT_EQ(prefill_out->data()[3], 1.0f);

  const std::vector<float> decode_in = {0.5f, 1.0f, -1.0f};
  ASSERT_TRUE(decode_runner->SetInput(x_decode, decode_in).ok());
  ASSERT_TRUE(decode_runner->Run().ok());
  auto decode_out = decode_runner->ReadOutputAs<float>(y_decode);
  ASSERT_TRUE(decode_out.ok());
  ASSERT_EQ(decode_out->size(), 2u);
  EXPECT_FLOAT_EQ(decode_out->data()[0], -0.5f);
  EXPECT_FLOAT_EQ(decode_out->data()[1], 1.0f);
}

TEST(XnnpackRunnerTest, ParseProfileStepRange) {
  using ::litert::tensor::xnnpack_runner_internal::ParseProfileStepRange;
  using ::litert::tensor::xnnpack_runner_internal::ProfileStepRange;
  constexpr size_t kMax = std::numeric_limits<size_t>::max();

  auto range_is = [](size_t first, size_t last) {
    return ::testing::Optional(::testing::AllOf(
        ::testing::Field(&ProfileStepRange::first, first),
        ::testing::Field(&ProfileStepRange::last, last)));
  };

  EXPECT_THAT(ParseProfileStepRange("1"), range_is(1, 1));
  EXPECT_THAT(ParseProfileStepRange("7"), range_is(7, 7));
  EXPECT_THAT(ParseProfileStepRange(" 2-5 "), range_is(2, 5));
  EXPECT_THAT(ParseProfileStepRange("3-3"), range_is(3, 3));
  EXPECT_THAT(ParseProfileStepRange("10-"), range_is(10, kMax));
  EXPECT_THAT(ParseProfileStepRange("all"), range_is(1, kMax));
  EXPECT_THAT(ParseProfileStepRange("ALL"), range_is(1, kMax));

  EXPECT_EQ(ParseProfileStepRange(""), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("0"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("0-4"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("5-2"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("-3"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("abc"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("2-x"), std::nullopt);
  EXPECT_EQ(ParseProfileStepRange("1-2-3"), std::nullopt);
}

TEST(XnnpackRunnerTest, SharesNonOwningThreadpoolAndSkipsRedundantSetup) {
  std::unique_ptr<pthreadpool, decltype(&pthreadpool_destroy)> pool(
      pthreadpool_create(/*threads_count=*/2), &pthreadpool_destroy);
  ASSERT_NE(pool, nullptr);

  const std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  Tensor<XnnpackMixinTag> w(
      {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = weights});
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);

  auto runner1 = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner1.ok());
  ASSERT_TRUE(runner1->SetThreadpool(pool.get()).ok());
  EXPECT_EQ(runner1->threadpool(), pool.get());

  auto runner2 = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner2.ok());
  ASSERT_TRUE(runner2->SetThreadpool(pool.get()).ok());
  EXPECT_EQ(runner2->threadpool(), pool.get());

  std::vector<float> in1 = {1.0f, 0.0f, 2.0f};
  ASSERT_TRUE(runner1->SetInput(x, in1).ok());
  ASSERT_TRUE(runner1->Run().ok());
  EXPECT_EQ(runner1->setup_count(), 1u);
  auto out1 = runner1->ReadOutputAs<float>(y);
  ASSERT_TRUE(out1.ok());
  EXPECT_FLOAT_EQ(out1->data()[0], 7.0f);
  EXPECT_FLOAT_EQ(out1->data()[1], 16.0f);

  // Updating input data in place keeps pointers and shapes stable, so
  // `xnn_setup_runtime_v2` is skipped while updated values are observed.
  in1 = {0.5f, 1.0f, -1.0f};
  ASSERT_TRUE(runner1->SetInput(x, in1).ok());
  ASSERT_TRUE(runner1->Run().ok());
  EXPECT_EQ(runner1->setup_count(), 1u);
  out1 = runner1->ReadOutputAs<float>(y);
  ASSERT_TRUE(out1.ok());
  EXPECT_FLOAT_EQ(out1->data()[0], -0.5f);
  EXPECT_FLOAT_EQ(out1->data()[1], 1.0f);

  // Switching to a different input buffer pointer triggers re-setup.
  std::vector<float> in2 = {2.0f, 1.0f, 0.0f};
  ASSERT_TRUE(runner1->SetInput(x, in2).ok());
  ASSERT_TRUE(runner1->Run().ok());
  EXPECT_EQ(runner1->setup_count(), 2u);
  out1 = runner1->ReadOutputAs<float>(y);
  ASSERT_TRUE(out1.ok());
  EXPECT_FLOAT_EQ(out1->data()[0], 4.0f);
  EXPECT_FLOAT_EQ(out1->data()[1], 13.0f);

  // Second runner shares the same threadpool safely.
  ASSERT_TRUE(runner2->SetInput(x, in2).ok());
  ASSERT_TRUE(runner2->Run().ok());
}
TEST(XnnpackRunnerTest, ReleasesSubgraphAndPackedFcWeightsAfterCreateRuntime) {
  const std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  const std::vector<float> bias = {0.5f, -0.5f};
  std::shared_ptr<Buffer> weight_buf =
      OwningCpuBuffer::Copy<Type::kFP32>(weights);
  std::weak_ptr<Buffer> weak_weight_buf = weight_buf;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  {
    Tensor<XnnpackMixinTag> w({.name = "w",
                               .type = Type::kFP32,
                               .shape = {2, 3},
                               .buffer = std::move(weight_buf)});
    Tensor<XnnpackMixinTag> b(
        {.name = "b", .type = Type::kFP32, .shape = {2}, .buffer = bias});
    y = Add(FullyConnected(x, w), b);
  }

  auto runner = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner.ok());
  ASSERT_TRUE(runner->PrepareRuntime().ok());
  // Release Tensor IR producers as runtime backends do post-compile.
  y.GetRaw().group->producer.reset();

  const auto& xnn_graph = static_cast<const XnnpackGraph&>(runner->graph());
  EXPECT_EQ(xnn_graph.GetSubgraph(), nullptr);
  EXPECT_TRUE(weak_weight_buf.expired());

  // Repeated invocations still produce exact results using packed weights and
  // retained non-packed constant `bias`.
  const std::vector<float> in = {1.0f, 0.0f, 2.0f};
  ASSERT_TRUE(runner->SetInput(x, in).ok());
  ASSERT_TRUE(runner->Run().ok());
  auto out = runner->ReadOutputAs<float>(y);
  ASSERT_TRUE(out.ok());
  EXPECT_FLOAT_EQ(out->data()[0], 7.5f);
  EXPECT_FLOAT_EQ(out->data()[1], 15.5f);
}

TEST(XnnpackRunnerTest, BlockwiseI4BiasedToZeroPoint8MatchesExplicitU4) {
  XnnpackBuildContext::ScopedForceBiasQb4wForTesting force_bias(true);
  constexpr int kOut = 2;
  constexpr int kIn = 32;
  constexpr int kBlockSize = 32;
  std::vector<int4_t> i4_packed(kOut * kIn / 2);
  std::vector<uint4_t> u4_packed(kOut * kIn / 2);
  // Exercise the full signed 4-bit range [-8, 7].
  for (int r = 0; r < kOut; ++r) {
    for (int c = 0; c < kIn; c += 2) {
      const int8_t q0 = static_cast<int8_t>(((r * 5 + c) % 16) - 8);
      const int8_t q1 = static_cast<int8_t>(((r * 5 + c + 1) % 16) - 8);
      const size_t idx = static_cast<size_t>(r * (kIn / 2) + c / 2);
      i4_packed[idx].a = q0;
      i4_packed[idx].b = q1;
      u4_packed[idx].a = q0 + 8;
      u4_packed[idx].b = q1 + 8;
    }
  }
  const std::vector<float> scales = {0.25f, 0.5f};

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kIn}});
  Tensor<XnnpackMixinTag> w_i4(
      {.name = "w_i4",
       .type = Type::kI4,
       .shape = {kOut, kIn},
       .buffer = i4_packed,
       .quantization = std::make_shared<BlockwiseQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{}, kBlockSize,
           /*quantized_dimension=*/0)});
  Tensor<XnnpackMixinTag> w_u4(
      {.name = "w_u4",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<BlockwiseQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{8}, kBlockSize,
           /*quantized_dimension=*/0)});

  Tensor<XnnpackMixinTag> y_i4 = FullyConnected(x, w_i4);
  Tensor<XnnpackMixinTag> y_u4 = FullyConnected(x, w_u4);

  auto r_i4 = XnnpackRunner::Create({y_i4});
  ASSERT_TRUE(r_i4.ok());
  const auto& g_i4 = static_cast<const XnnpackGraph&>(r_i4->graph());
  EXPECT_EQ(g_i4.biased_qb4w_buffers().size(), 1u);
  EXPECT_EQ(g_i4.weight_aliases().size(), 1u);

  auto r_u4 = XnnpackRunner::Create({y_u4});
  ASSERT_TRUE(r_u4.ok());

  std::vector<float> in(kIn);
  for (int c = 0; c < kIn; ++c) {
    in[c] = static_cast<float>(c - 16) * 0.1f;
  }
  ASSERT_TRUE(r_i4->SetInput(x, in).ok());
  ASSERT_TRUE(r_i4->Run().ok());
  // Biased buffer was released after packing into the runtime.
  EXPECT_TRUE(g_i4.biased_qb4w_buffers().empty());

  ASSERT_TRUE(r_u4->SetInput(x, in).ok());
  ASSERT_TRUE(r_u4->Run().ok());

  auto out_i4 = r_i4->ReadOutputAs<float>(y_i4);
  auto out_u4 = r_u4->ReadOutputAs<float>(y_u4);
  ASSERT_TRUE(out_i4.ok());
  ASSERT_TRUE(out_u4.ok());
  ASSERT_EQ(out_i4->size(), static_cast<size_t>(kOut));
  ASSERT_EQ(out_u4->size(), static_cast<size_t>(kOut));
  for (int r = 0; r < kOut; ++r) {
    EXPECT_NEAR(out_i4->data()[r], out_u4->data()[r], 1e-4f);
  }
}

TEST(XnnpackRunnerTest, PerChannelU4WithZeroPoint8MatchesReference) {
  constexpr int kOut = 2;
  constexpr int kIn = 16;
  std::vector<uint4_t> u4_packed(kOut * kIn / 2);
  std::vector<float> q(kOut * kIn);
  for (int i = 0; i < kOut * kIn; ++i) {
    q[i] = static_cast<float>((i * 7) % 16);  // Full unsigned range [0, 15].
  }
  for (size_t i = 0; i < u4_packed.size(); ++i) {
    u4_packed[i].a = static_cast<uint8_t>(q[2 * i]);
    u4_packed[i].b = static_cast<uint8_t>(q[2 * i + 1]);
  }
  const std::vector<float> scales = {0.25f, 0.5f};
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kIn}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{8},
           /*quantized_dimension=*/0)});
  Tensor<XnnpackMixinTag> y = FullyConnected(x, w);

  auto runner = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner.ok()) << runner.status();
  std::vector<float> in(kIn);
  for (int c = 0; c < kIn; ++c) {
    in[c] = static_cast<float>(c - 8) * 0.125f;
  }
  ASSERT_TRUE(runner->SetInput(x, in).ok());
  ASSERT_TRUE(runner->Run().ok());
  auto out = runner->ReadOutputAs<float>(y);
  ASSERT_TRUE(out.ok());
  ASSERT_EQ(out->size(), static_cast<size_t>(kOut));
  for (int r = 0; r < kOut; ++r) {
    float expected = 0.0f;
    for (int c = 0; c < kIn; ++c) {
      expected += in[c] * scales[r] * (q[r * kIn + c] - 8.0f);
    }
    EXPECT_NEAR(out->data()[r], expected, 1e-3f) << "row " << r;
  }
}

TEST(XnnpackRunnerTest, PerChannelU4BatchMatMulWithZeroPoint8MatchesReference) {
  constexpr int kBatch = 2;
  constexpr int kOut = 2;
  constexpr int kIn = 16;
  std::vector<uint4_t> u4_packed(kOut * kIn / 2);
  std::vector<float> q(kOut * kIn);
  for (int i = 0; i < kOut * kIn; ++i) {
    q[i] = static_cast<float>((i * 5 + 3) % 16);
  }
  for (size_t i = 0; i < u4_packed.size(); ++i) {
    u4_packed[i].a = static_cast<uint8_t>(q[2 * i]);
    u4_packed[i].b = static_cast<uint8_t>(q[2 * i + 1]);
  }
  const std::vector<float> scales = {0.25f, 0.5f};
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kBatch, kIn}});
  Tensor<XnnpackMixinTag> w(
      {.name = "w",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           scales, /*zero_points=*/std::vector<int64_t>{8},
           /*quantized_dimension=*/0)});
  Tensor<XnnpackMixinTag> y =
      BatchMatMul(x, w, /*adj_x=*/false, /*adj_y=*/true);

  auto runner = XnnpackRunner::Create({y});
  ASSERT_TRUE(runner.ok()) << runner.status();
  std::vector<float> in(kBatch * kIn);
  for (int i = 0; i < kBatch * kIn; ++i) {
    in[i] = static_cast<float>(i - 16) * 0.125f;
  }
  ASSERT_TRUE(runner->SetInput(x, in).ok());
  ASSERT_TRUE(runner->Run().ok());
  auto out = runner->ReadOutputAs<float>(y);
  ASSERT_TRUE(out.ok());
  ASSERT_EQ(out->size(), static_cast<size_t>(kBatch * kOut));
  for (int b = 0; b < kBatch; ++b) {
    for (int r = 0; r < kOut; ++r) {
      float expected = 0.0f;
      for (int c = 0; c < kIn; ++c) {
        expected += in[b * kIn + c] * scales[r] * (q[r * kIn + c] - 8.0f);
      }
      EXPECT_NEAR(out->data()[b * kOut + r], expected, 2e-2f)
          << "batch " << b << " row " << r;
    }
  }
}

TEST(XnnpackRunnerTest, RejectsU4WeightsWithoutZeroPoint8) {
  constexpr int kOut = 2;
  constexpr int kIn = 32;
  const std::vector<uint4_t> u4_packed(kOut * kIn / 2, uint4_t{.a = 8, .b = 8});
  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, kIn}});
  Tensor<XnnpackMixinTag> w_pcq(
      {.name = "w_pcq",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           std::vector<float>{0.25f, 0.5f},
           /*zero_points=*/std::vector<int64_t>{},
           /*quantized_dimension=*/0)});
  Tensor<XnnpackMixinTag> w_bwq(
      {.name = "w_bwq",
       .type = Type::kU4,
       .shape = {kOut, kIn},
       .buffer = OwningCpuBuffer::Copy<Type::kU4>(u4_packed),
       .quantization = std::make_shared<BlockwiseQuantization>(
           std::vector<float>{0.25f, 0.5f},
           /*zero_points=*/std::vector<int64_t>{}, /*block_size=*/32,
           /*quantized_dimension=*/0)});

  EXPECT_EQ(XnnpackRunner::Create({FullyConnected(x, w_pcq)}).status().code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(XnnpackRunner::Create({FullyConnected(x, w_bwq)}).status().code(),
            absl::StatusCode::kUnimplemented);
}

TEST(XnnpackRunnerTest, PrepareRuntimeEvictsPackedWeightsAndDeletesSubgraph) {
  std::weak_ptr<Buffer> weak_w;
  std::weak_ptr<Buffer> weak_b;
  std::weak_ptr<Buffer> weak_add;

  Tensor<XnnpackMixinTag> x({.name = "x", .type = Type::kFP32, .shape = {2, 3}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kFP32>(
        std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    std::shared_ptr<Buffer> b_buf =
        OwningCpuBuffer::Copy<Type::kFP32>(std::vector<float>{0.5f, -0.5f});
    std::shared_ptr<Buffer> add_buf =
        OwningCpuBuffer::Copy<Type::kFP32>(std::vector<float>{10.0f, 20.0f});
    weak_w = w_buf;
    weak_b = b_buf;
    weak_add = add_buf;

    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = w_buf});
    Tensor<XnnpackMixinTag> b(
        {.name = "b", .type = Type::kFP32, .shape = {2}, .buffer = b_buf});
    Tensor<XnnpackMixinTag> add_const({.name = "add_const",
                                       .type = Type::kFP32,
                                       .shape = {2},
                                       .buffer = add_buf});
    y = Add(FullyConnected(x, w, b), add_const);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  // Detach the output handle's IR DAG so only the runner can keep buffers
  // alive.
  y.GetRaw().group->producer.reset();

  EXPECT_EQ(static_cast<const XnnpackGraph&>(runner.graph()).GetSubgraph(),
            nullptr);
  EXPECT_TRUE(weak_w.expired());
  EXPECT_TRUE(weak_b.expired());
  // `add_const` is read directly during `xnn_invoke_runtime` and stays pinned.
  EXPECT_FALSE(weak_add.expired());

  const std::vector<float> in1 = {1.0f, 0.0f, 2.0f, 0.5f, 1.0f, -1.0f};
  ASSERT_THAT(runner.SetInput(x, in1), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(
      runner.ReadOutputAs<float>(y),
      absl_testing::IsOkAndHolds(testing::Pointwise(
          testing::FloatEq(), {17.5f, 35.5f, 10.0f, 20.5f})));

  // Reshape to a larger batch and run again to ensure `xnn_reshape_runtime`
  // (including memory replanning) and `xnn_setup_runtime_v2` never touch
  // evicted weight pointers.
  const std::vector<float> in2 = {0.5f, 1.0f, -1.0f, 1.0f, 0.0f, 2.0f,
                                  0.0f, 1.0f, 0.0f};
  ASSERT_THAT(runner.ReshapeInput(x, {3, 3}), IsOk());
  ASSERT_THAT(runner.SetInput(x, in2), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(),
                  {10.0f, 20.5f, 17.5f, 35.5f, 12.5f, 24.5f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeKeepsWeightSharedWithNonPackingOp) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x({.name = "x", .type = Type::kFP32, .shape = {2, 2}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kFP32>(
        std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 2}, .buffer = w_buf});
    y = Add(FullyConnected(x, w), w);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_FALSE(weak_w.expired());

  const std::vector<float> in = {1.0f, 0.0f, 0.0f, 1.0f};
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(), {2.0f, 5.0f, 5.0f, 8.0f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeKeepsStaticWeightsWithDynamicBias) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> b({.name = "b", .type = Type::kFP32, .shape = {2}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kFP32>(
        std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = w_buf});
    y = FullyConnected(x, w, b);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  // XNNPACK reads the weights at setup time when the bias is dynamic.
  EXPECT_FALSE(weak_w.expired());

  const std::vector<float> x_data = {1.0f, 0.0f, 2.0f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  const std::vector<float> b_data = {0.5f, -0.5f};
  ASSERT_THAT(runner.SetInput(b, b_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(
                  testing::Pointwise(testing::FloatEq(), {7.5f, 15.5f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeKeepsWeightsWithExternalOutputBias) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> b = TensorHandle::Invalid();
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kFP32>(
        std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w", .type = Type::kFP32, .shape = {2, 3}, .buffer = w_buf});
    b = Tensor<XnnpackMixinTag>({.name = "b",
                                 .type = Type::kFP32,
                                 .shape = {2},
                                 .buffer = std::vector<float>{0.5f, -0.5f}});
    y = FullyConnected(x, w, b);
    // An external output is defined without data, so XNNPACK sees a dynamic
    // bias and reads the weights at setup time.
    return XnnpackRunner::Create({y, b});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_FALSE(weak_w.expired());
}

TEST(XnnpackRunnerTest, PrepareRuntimeEvictsConv2DFilterAndBias) {
  std::weak_ptr<Buffer> weak_filter;
  std::weak_ptr<Buffer> weak_bias;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 2, 2, 1}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    std::shared_ptr<Buffer> filter_buf =
        OwningCpuBuffer::Copy<Type::kFP32>(std::vector<float>{2.0f, 3.0f});
    std::shared_ptr<Buffer> bias_buf =
        OwningCpuBuffer::Copy<Type::kFP32>(std::vector<float>{1.0f, -1.0f});
    weak_filter = filter_buf;
    weak_bias = bias_buf;
    Tensor<XnnpackMixinTag> filter({.name = "filter",
                                    .type = Type::kFP32,
                                    .shape = {2, 1, 1, 1},
                                    .buffer = filter_buf});
    Tensor<XnnpackMixinTag> bias({.name = "bias",
                                  .type = Type::kFP32,
                                  .shape = {2},
                                  .buffer = bias_buf});
    y = Conv2D(x, filter, bias, /*stride_h=*/1, /*stride_w=*/1,
               /*padding=*/kPaddingValid);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(weak_filter.expired());
  EXPECT_TRUE(weak_bias.expired());

  const std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatEq(),
                  {3.0f, 2.0f, 5.0f, 5.0f, 7.0f, 8.0f, 9.0f, 11.0f})));
}

TEST(XnnpackRunnerTest,
     PrepareRuntimeEvictsBatchMatMulLoweredToFullyConnected) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 4}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    // Channelwise int8 weights with scales 0.5 and 0.25, i.e. all ones.
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kI8>(
        std::vector<int8_t>{2, 2, 2, 2, 4, 4, 4, 4});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w",
         .type = Type::kI8,
         .shape = {2, 4},
         .buffer = w_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f, 0.25f}, ZeroPoints::Int({0, 0}),
             /*quantized_dimension=*/0)});
    y = BatchMatMul(x, w, /*adj_x=*/false, /*adj_y=*/true);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(weak_w.expired());

  const std::vector<float> x_data = {1.0f, 2.0f, 3.0f, 4.0f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  // The input is dynamically quantized to int8, hence the loose tolerance.
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatNear(0.1f), {10.0f, 10.0f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeEvictsDequantizedBuffersOfPackedWeights) {
  std::weak_ptr<Buffer> weak_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    // Per-tensor int8 weights, defined with a scale vector in
    // `dequantized_buffers()`.
    std::shared_ptr<Buffer> w_buf = OwningCpuBuffer::Copy<Type::kI8>(
        std::vector<int8_t>{2, 4, 6, -2, -4, -6});
    weak_w = w_buf;
    Tensor<XnnpackMixinTag> w(
        {.name = "w",
         .type = Type::kI8,
         .shape = {2, 3},
         .buffer = w_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f}, ZeroPoints::Int({0}),
             /*quantized_dimension=*/0)});
    y = FullyConnected(x, w);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(weak_w.expired());
  EXPECT_THAT(runner.graph().dequantized_buffers(), testing::IsEmpty());

  const std::vector<float> x_data = {1.0f, 0.0f, 2.0f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  // The input is dynamically quantized to int8, hence the loose tolerance.
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(
                  testing::Pointwise(testing::FloatNear(0.1f), {7.0f, -7.0f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeKeepsDequantizedBuffersReadAtRuntime) {
  std::weak_ptr<Buffer> weak_packed_w;
  std::weak_ptr<Buffer> weak_read_w;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 3}});
  Tensor<XnnpackMixinTag> b({.name = "b", .type = Type::kFP32, .shape = {2}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    // Per-tensor weights, packed: their scale vector is released.
    std::shared_ptr<Buffer> packed_w_buf = OwningCpuBuffer::Copy<Type::kI8>(
        std::vector<int8_t>{2, 4, 6, -2, -4, -6});
    // Per-channel zero points: dequantized to {1, 2, 3, 1, 2, 3} into
    // `dequantized_buffers()` and read at setup time because of the dynamic
    // bias.
    std::shared_ptr<Buffer> read_w_buf = OwningCpuBuffer::Copy<Type::kI8>(
        std::vector<int8_t>{3, 5, 7, 6, 10, 14});
    weak_packed_w = packed_w_buf;
    weak_read_w = read_w_buf;
    Tensor<XnnpackMixinTag> packed_w(
        {.name = "packed_w",
         .type = Type::kI8,
         .shape = {2, 3},
         .buffer = packed_w_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f}, ZeroPoints::Int({0}),
             /*quantized_dimension=*/0)});
    Tensor<XnnpackMixinTag> read_w(
        {.name = "read_w",
         .type = Type::kI8,
         .shape = {2, 3},
         .buffer = read_w_buf,
         .quantization = std::make_shared<PerChannelAffineQuantization>(
             std::vector<float>{0.5f, 0.25f}, ZeroPoints::Int({1, 2}),
             /*quantized_dimension=*/0)});
    y = Add(FullyConnected(x, packed_w), FullyConnected(x, read_w, b));
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(weak_packed_w.expired());
  EXPECT_FALSE(weak_read_w.expired());
  EXPECT_THAT(runner.graph().dequantized_buffers(),
              testing::UnorderedElementsAre(
                  testing::IsEmpty(),
                  testing::ElementsAre(1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f)));

  const std::vector<float> x_data = {1.0f, 0.0f, 2.0f};
  const std::vector<float> b_data = {0.5f, -0.5f};
  ASSERT_THAT(runner.SetInput(x, x_data), IsOk());
  ASSERT_THAT(runner.SetInput(b, b_data), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  // {7, -7} + {7.5, 6.5}. The input of the per-tensor weights is dynamically
  // quantized to int8, hence the loose tolerance.
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatNear(0.1f), {14.5f, -0.5f})));
}

TEST(XnnpackRunnerTest, PrepareRuntimeEvictsBlockwiseWeightsAndQuantization) {
  std::weak_ptr<Buffer> weak_w;
  std::weak_ptr<Quantization> weak_q;

  Tensor<XnnpackMixinTag> x(
      {.name = "x", .type = Type::kFP32, .shape = {1, 32}});
  Tensor<XnnpackMixinTag> y = TensorHandle::Invalid();
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner, [&]() {
    // 2 output channels x 32 input channels of signed int4 values = 1.
    std::shared_ptr<Buffer> w_buf =
        OwningCpuBuffer::Copy<Type::kI4>(std::vector<int8_t>(64, 1));
    auto quant = std::make_shared<BlockwiseQuantization>(
        std::vector<float>{0.5f, 0.25f}, ZeroPoints::Int({0}),
        /*block_size=*/32, /*quantized_dimension=*/0);
    weak_w = w_buf;
    weak_q = quant;
    Tensor<XnnpackMixinTag> w({.name = "w",
                               .type = Type::kI4,
                               .shape = {2, 32},
                               .buffer = w_buf,
                               .quantization = quant});
    y = FullyConnected(x, w);
    return XnnpackRunner::Create({y});
  }());

  ASSERT_THAT(runner.PrepareRuntime(), IsOk());
  y.GetRaw().group->producer.reset();

  EXPECT_TRUE(runner.graph().fp16_buffers().empty());
  EXPECT_TRUE(weak_w.expired());
  EXPECT_TRUE(weak_q.expired());

  const std::vector<float> in(32, 1.0f);
  ASSERT_THAT(runner.SetInput(x, in), IsOk());
  ASSERT_THAT(runner.Run(), IsOk());
  EXPECT_THAT(runner.ReadOutputAs<float>(y),
              absl_testing::IsOkAndHolds(testing::Pointwise(
                  testing::FloatNear(1e-2f), {16.0f, 8.0f})));
}
}  // namespace litert::tensor
