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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "xnnpack.h"  // from @XNNPACK
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/backends/testing/numerical_test_bridge.h"
#include "tensor/backends/testing/numerical_test_suite.h"
#include "tensor/backends/xnnpack/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"

namespace litert::tensor {
namespace {

class XnnpackTestBackendBridge : public TestBackendBridge {
 public:
  ~XnnpackTestBackendBridge() override = default;

  absl::Status Initialize() override {
    if (xnn_initialize(nullptr) != xnn_status_success) {
      return absl::InternalError("Failed to initialize XNNPACK");
    }
    return absl::OkStatus();
  }

  absl::Status BuildGraph(absl::Span<const TensorHandle> inputs,
                          absl::Span<const TensorHandle> outputs) override {
    std::vector<TensorHandle> output_handles(outputs.begin(), outputs.end());
    auto runner_or = XnnpackRunner::Create(output_handles);
    if (!runner_or.ok()) {
      absl::Status s = runner_or.status();
      if (s.code() == absl::StatusCode::kInvalidArgument &&
          absl::StrContains(s.message(), "does not implement")) {
        return absl::UnimplementedError(s.message());
      }
      return s;
    }
    runner_ = std::make_unique<XnnpackRunner>(std::move(*runner_or));
    return absl::OkStatus();
  }

  absl::Status SetInput(const TensorHandle& tensor,
                        absl::Span<const std::byte> data) override {
    if (runner_ == nullptr) {
      return absl::FailedPreconditionError("Runner is not initialized");
    }
    return runner_->SetInput(tensor, data);
  }

  absl::Status Execute() override {
    if (runner_ == nullptr) {
      return absl::FailedPreconditionError("Runner is not initialized");
    }
    return runner_->Run();
  }

  absl::Status GetOutput(const TensorHandle& tensor,
                         absl::Span<std::byte> data) override {
    if (runner_ == nullptr) {
      return absl::FailedPreconditionError("Runner is not initialized");
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(auto output_bytes, runner_->ReadOutput(tensor));
    if (output_bytes.size() != data.size()) {
      return absl::InvalidArgumentError("Output buffer size mismatch");
    }
    std::memcpy(data.data(), output_bytes.data(), data.size());
    return absl::OkStatus();
  }

 private:
  std::unique_ptr<XnnpackRunner> runner_;
};

struct XnnpackTraits {
  using Tag = XnnpackMixinTag;
  static std::unique_ptr<TestBackendBridge> CreateBridge() {
    return std::make_unique<XnnpackTestBackendBridge>();
  }
};

INSTANTIATE_TYPED_TEST_SUITE_P(Xnnpack, NumericalTestSuite, XnnpackTraits);

// `Clamp` with infinite or one-sided bounds.
TEST(XnnpackClampTest, HandlesUnboundedAndOneSidedRanges) {
  constexpr float kInf = std::numeric_limits<float>::infinity();
  const std::vector<float> data = {-3.0f, -0.5f, 0.5f, 3.0f};
  struct TestCase {
    float min;
    float max;
    std::vector<float> expected;
  };
  const TestCase test_cases[] = {
      {-kInf, kInf, {-3.0f, -0.5f, 0.5f, 3.0f}},
      {-kInf, 1.0f, {-3.0f, -0.5f, 0.5f, 1.0f}},
      {-1.0f, kInf, {-1.0f, -0.5f, 0.5f, 3.0f}},
  };
  for (const TestCase& tc : test_cases) {
    XnnpackTestBackendBridge bridge;
    ASSERT_OK(bridge.Initialize());
    Tensor<XnnpackMixinTag> input({.type = Type::kFP32, .shape = {4}});
    Tensor<XnnpackMixinTag> output = Clamp(input, tc.min, tc.max);
    ASSERT_OK(bridge.BuildGraph({input}, {output}));
    ASSERT_OK(bridge.SetInput(input, AsBytes(data)));
    ASSERT_OK(bridge.Execute());
    std::vector<float> actual(tc.expected.size());
    ASSERT_OK(bridge.GetOutput(output, AsBytes(actual)));
    EXPECT_EQ(actual, tc.expected) << "[" << tc.min << ", " << tc.max << "]";
  }
}

// Runs `FullyConnected` on XNNPACK with `[4, 32]` weights holding `levels`
// quantized with `scales` and `zero_points`, and compares it against a float
// reference. Runs a `BatchMatMul` with `adj_y` instead if `batch_matmul`.
template <Type kWeightType>
void ExpectQuantizedFullyConnectedMatchesReference(
    const int8_t (&levels)[4], const std::vector<float>& scales,
    ZeroPoints zero_points, bool batch_matmul = false) {
  using XnnTensor = Tensor<XnnpackMixinTag>;
  constexpr int kBatch = 2;
  constexpr int kInCols = 32;
  constexpr int kOutCols = 4;

  // Input activation with range [-127, 128] (span 255) and integer values, so
  // qdint8 dynamic quantization has unit scale (255 / 255 = 1) and zero
  // rounding error.
  std::vector<float> x_vals(kBatch * kInCols);
  for (int b = 0; b < kBatch; ++b) {
    for (int i = 0; i < kInCols; ++i) {
      constexpr float kInputs[4] = {-127.0f, -32.0f, 32.0f, 128.0f};
      x_vals[b * kInCols + i] = kInputs[(b + i) % 4];
    }
  }

  std::vector<int8_t> q_vals(kOutCols * kInCols);
  for (int o = 0; o < kOutCols; ++o) {
    for (int i = 0; i < kInCols; ++i) {
      q_vals[o * kInCols + i] = levels[(o + i) % 4];
    }
  }
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const float zero_point,
                                  zero_points.Scalar<float>());
  auto w_buf = OwningCpuBuffer::Copy<kWeightType>(q_vals);

  XnnTensor x(
      TensorInit{.name = "x", .type = Type::kFP32, .shape = {kBatch, kInCols}});
  XnnTensor w(
      TensorInit{.name = "w",
                 .type = kWeightType,
                 .shape = {kOutCols, kInCols},
                 .buffer = w_buf,
                 .quantization = std::make_shared<PerChannelAffineQuantization>(
                     scales, std::move(zero_points),
                     /*quantized_dimension=*/0)});
  XnnTensor y = batch_matmul
                    ? BatchMatMul(x, w, /*adj_x=*/false, /*adj_y=*/true)
                    : FullyConnected(x, w);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(XnnpackRunner runner,
                                  XnnpackRunner::Create({y}));
  ASSERT_TRUE(runner.SetInput(x, x_vals).ok());
  ASSERT_TRUE(runner.Run().ok());
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(LockedBufferSpan<const float> actual,
                                  runner.ReadOutputAs<float>(y));

  for (int b = 0; b < kBatch; ++b) {
    for (int o = 0; o < kOutCols; ++o) {
      const float scale = scales.size() == 1 ? scales[0] : scales[o];
      float expected = 0.0f;
      for (int i = 0; i < kInCols; ++i) {
        const float w_deq =
            (static_cast<float>(q_vals[o * kInCols + i]) - zero_point) * scale;
        expected += x_vals[b * kInCols + i] * w_deq;
      }
      EXPECT_NEAR(actual.data()[b * kOutCols + o], expected, 5e-2f)
          << "batch=" << b << " out=" << o;
    }
  }
}

TEST(XnnpackCenteredInt2Test, FullyConnectedWithFloatZeroPoint) {
  // Signed 2-bit values in {-2, -1, 0, +1}; with zero_point = -0.5f,
  // dequantized weight is (q + 0.5f) * scale in {-1.5, -0.5, +0.5, +1.5} * s.
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI2>(
      {-2, -1, 0, 1}, /*scales=*/{0.25f, 0.5f, 0.125f, 1.0f},
      /*zero_points=*/ZeroPoints::Float({-0.5f}));
}

TEST(XnnpackCenteredInt2Test, FullyConnectedWithSingleScale) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI2>(
      {-2, -1, 0, 1}, /*scales=*/{0.25f},
      /*zero_points=*/ZeroPoints::Float({-0.5f}));
}

TEST(XnnpackInt2Test, FullyConnectedWithSingleScaleAndNoZeroPoint) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI2>(
      {-2, -1, 0, 1}, /*scales=*/{0.25f}, /*zero_points=*/{});
}

TEST(XnnpackInt4Test, FullyConnectedWithSingleScale) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI4>(
      {-8, -1, 0, 7}, /*scales=*/{0.125f}, /*zero_points=*/{});
}

// QAT TFLite weights store an explicit all-zero integer zero point per
// channel; they must keep the native channelwise (qcint2/qcint4/qcint8) paths.
TEST(XnnpackPerChannelExplicitZeroZeroPointTest, Int2FullyConnected) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI2>(
      {-2, -1, 0, 1}, /*scales=*/{0.25f, 0.5f, 0.125f, 1.0f},
      /*zero_points=*/ZeroPoints::Int({0, 0, 0, 0}));
}

TEST(XnnpackPerChannelExplicitZeroZeroPointTest, Int4FullyConnected) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI4>(
      {-8, -1, 0, 7}, /*scales=*/{0.125f, 0.25f, 0.0625f, 0.5f},
      /*zero_points=*/ZeroPoints::Int({0, 0, 0, 0}));
}

TEST(XnnpackPerChannelExplicitZeroZeroPointTest, Int8FullyConnected) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI8>(
      {-127, -1, 0, 127}, /*scales=*/{0.001f, 0.002f, 0.0005f, 0.004f},
      /*zero_points=*/ZeroPoints::Int({0, 0, 0, 0}));
}

// The right-hand side is dequantized to floats, so the batch matmul isn't
// lowered to a fully connected op.
TEST(XnnpackInt8Test, BatchMatMulWithFloatZeroPoint) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI8>(
      {-8, -1, 0, 7}, /*scales=*/{0.25f, 0.5f, 0.125f, 1.0f},
      /*zero_points=*/ZeroPoints::Float({-0.5f}), /*batch_matmul=*/true);
}

// XNNPACK's batch matmul doesn't take int2 right-hand sides, but its fully
// connected operator does, with their zero points.
TEST(XnnpackInt2Test, BatchMatMulWithZeroPoint) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI2>(
      {-2, -1, 0, 1}, /*scales=*/{0.25f, 0.5f, 0.125f, 1.0f},
      /*zero_points=*/ZeroPoints::Int({-1}), /*batch_matmul=*/true);
}

// Int4 values with a single scale are channelwise quantized, which XNNPACK's
// batch matmul doesn't take but its fully connected operator does.
TEST(XnnpackInt4Test, BatchMatMulWithSingleScale) {
  ExpectQuantizedFullyConnectedMatchesReference<Type::kI4>(
      {-8, -1, 0, 7}, /*scales=*/{0.125f}, /*zero_points=*/{},
      /*batch_matmul=*/true);
}

TEST(XnnpackQuantizedWeightsFallbackTest,
     FullyConnectedAndBatchMatMulSupportBlockwiseQ8_0AndAffineInt4) {
  constexpr int kOut = 6;
  constexpr int kIn = 64;
  constexpr int kBlockSize = 32;
  constexpr int kBlocksPerRow = kIn / kBlockSize;

  // Build blockwise INT8 (`Q8_0`) weights and reference FP32 weights.
  std::vector<int8_t> q8_data(kOut * kIn);
  std::vector<float> q8_scales(kOut * kBlocksPerRow);
  std::vector<float> q8_ref(kOut * kIn);
  for (int r = 0; r < kOut; ++r) {
    for (int b = 0; b < kBlocksPerRow; ++b) {
      q8_scales[r * kBlocksPerRow + b] =
          0.02f * static_cast<float>((r * kBlocksPerRow + b) + 1);
      for (int j = 0; j < kBlockSize; ++j) {
        const int idx = r * kIn + b * kBlockSize + j;
        q8_data[idx] = static_cast<int8_t>((idx * 7) % 41 - 20);
        q8_ref[idx] =
            q8_scales[r * kBlocksPerRow + b] * static_cast<float>(q8_data[idx]);
      }
    }
  }
  Tensor<XnnpackMixinTag> w_q8(
      {.name = "w_q8_0",
       .type = Type::kI8,
       .shape = {kOut, kIn},
       .buffer = q8_data,
       .quantization = std::make_shared<BlockwiseQuantization>(
           q8_scales, std::vector<int64_t>{}, kBlockSize,
           /*quantized_dimension=*/0)});

  // Build affine blockwise INT4 (`Q4_1` / `Q4_K`) weights and reference FP32.
  auto q4_buf = OwningCpuBuffer::Allocate<Type::kI4>(kOut * kIn);
  int4_t* q4_packed = q4_buf->Span<int4_t>().data();
  std::vector<float> q4_scales(kOut * kBlocksPerRow);
  std::vector<float> q4_zps(kOut * kBlocksPerRow);
  std::vector<float> q4_ref(kOut * kIn);
  for (int r = 0; r < kOut; ++r) {
    for (int b = 0; b < kBlocksPerRow; ++b) {
      const int blk = r * kBlocksPerRow + b;
      q4_scales[blk] = 0.05f * static_cast<float>((blk % 5) + 1);
      q4_zps[blk] = (blk % 2 == 0) ? -2.0f : 1.5f;
      for (int j = 0; j < kBlockSize; j += 2) {
        const int elem = r * kIn + b * kBlockSize + j;
        const int qa = ((elem * 3 + 1) % 15) - 7;
        const int qb = ((elem * 5 + 4) % 15) - 7;
        q4_packed[elem / 2].a = static_cast<int8_t>(qa);
        q4_packed[elem / 2].b = static_cast<int8_t>(qb);
        q4_ref[elem] = q4_scales[blk] * (static_cast<float>(qa) - q4_zps[blk]);
        q4_ref[elem + 1] =
            q4_scales[blk] * (static_cast<float>(qb) - q4_zps[blk]);
      }
    }
  }
  Tensor<XnnpackMixinTag> w_q4_affine(
      {.name = "w_q4_k",
       .type = Type::kI4,
       .shape = {kOut, kIn},
       .buffer = q4_buf,
       .quantization = std::make_shared<BlockwiseQuantization>(
           q4_scales, ZeroPoints::Float(q4_zps), kBlockSize,
           /*quantized_dimension=*/0)});

  for (int seq_len : {1, 8}) {
    std::vector<float> x_vals(seq_len * kIn);
    for (int i = 0; i < seq_len * kIn; ++i) {
      x_vals[i] = 0.05f * static_cast<float>((i * 11) % 17 - 8);
    }

    // 1. FullyConnected + BatchMatMul(adj_y=true) with Q8_0 weights.
    {
      Tensor<XnnpackMixinTag> x(
          {.name = "x", .type = Type::kFP32, .shape = {seq_len, kIn}});
      Tensor<XnnpackMixinTag> y_fc = FullyConnected(x, w_q8);
      Tensor<XnnpackMixinTag> y_bmm =
          BatchMatMul(x, w_q8, /*adj_x=*/false, /*adj_y=*/true);
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          XnnpackRunner runner,
          XnnpackRunner::Create({TensorHandle(y_fc), TensorHandle(y_bmm)}));
      ASSERT_THAT(runner.SetInput(TensorHandle(x), x_vals), IsOk());
      ASSERT_THAT(runner.Run(), IsOk());
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          auto actual_fc, runner.ReadOutputAs<float>(TensorHandle(y_fc)));
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          auto actual_bmm, runner.ReadOutputAs<float>(TensorHandle(y_bmm)));

      std::vector<float> expected(seq_len * kOut, 0.0f);
      for (int t = 0; t < seq_len; ++t) {
        for (int o = 0; o < kOut; ++o) {
          for (int i = 0; i < kIn; ++i) {
            expected[t * kOut + o] += x_vals[t * kIn + i] * q8_ref[o * kIn + i];
          }
        }
      }
      EXPECT_THAT(actual_fc,
                  testing::Pointwise(testing::FloatNear(0.15f), expected));
      EXPECT_THAT(actual_bmm,
                  testing::Pointwise(testing::FloatNear(0.15f), expected));
    }

    // 2. FullyConnected with affine blockwise INT4 (`Q4_1`/`Q4_K`) weights.
    {
      Tensor<XnnpackMixinTag> x(
          {.name = "x", .type = Type::kFP32, .shape = {seq_len, kIn}});
      Tensor<XnnpackMixinTag> y_fc = FullyConnected(x, w_q4_affine);
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          XnnpackRunner runner, XnnpackRunner::Create({TensorHandle(y_fc)}));
      ASSERT_THAT(runner.SetInput(TensorHandle(x), x_vals), IsOk());
      ASSERT_THAT(runner.Run(), IsOk());
      LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
          auto actual_fc, runner.ReadOutputAs<float>(TensorHandle(y_fc)));

      std::vector<float> expected(seq_len * kOut, 0.0f);
      for (int t = 0; t < seq_len; ++t) {
        for (int o = 0; o < kOut; ++o) {
          for (int i = 0; i < kIn; ++i) {
            expected[t * kOut + o] += x_vals[t * kIn + i] * q4_ref[o * kIn + i];
          }
        }
      }
      // Symmetric 4-bit fallback re-quantizes asymmetric [-8..7] - zp into
      // symmetric [-8..7], so allow the expected 4-bit re-quantization margin.
      EXPECT_THAT(actual_fc,
                  testing::Pointwise(testing::FloatNear(0.45f), expected));
    }
  }
}

}  // namespace
}  // namespace litert::tensor
