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

#include "ml_drift_delegate/delegate/composite/kronecker_rotation_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "ml_drift/common/gpu_model.h"  // from @ml_drift
#include "ml_drift/common/gpu_model_builder.h"  // from @ml_drift
#include "ml_drift/common/kernel_info.h"  // from @ml_drift
#include "ml_drift/common/kernels/tests/kernel_test.h"  // from @ml_drift
#include "ml_drift/common/operations.h"  // from @ml_drift
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/buffer_desc.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_operation.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/common/task/testing_util.h"  // from @ml_drift
#include "ml_drift/common/task/tuning_type.h"  // from @ml_drift
#include "ml_drift/common/tensor.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift

namespace litert::ml_drift {
namespace {

using ::ml_drift::BHWC;
using ::ml_drift::CalculationsPrecision;
using ::ml_drift::DataType;
using ::ml_drift::GpuInfo;
using ::ml_drift::GpuModel;
using ::ml_drift::GpuModelBuilder;
using ::ml_drift::GPUOperation;
using ::ml_drift::KernelInfo;
using ::ml_drift::OHWI;
using ::ml_drift::TensorDescriptor;
using ::ml_drift::TensorFloat32;
using ::ml_drift::TensorStorageType;
using ::ml_drift::TuningType;
using ::testing::Combine;
using ::testing::TestParamInfo;
using ::testing::ValuesIn;

MATCHER_P2(FloatNearWithRelativeTolerance, abs_tolerance, rel_tolerance,
           absl::StrCat("is within ", abs_tolerance, " + ", rel_tolerance,
                        " * |expected| of expected")) {
  const float actual = std::get<0>(arg);
  const float expected = std::get<1>(arg);
  const float diff = std::abs(actual - expected);
  *result_listener << "which is " << diff << " from " << expected;
  return diff <= abs_tolerance + rel_tolerance * std::abs(expected);
}

std::vector<float> FillSin(size_t size, float scale, float freq) {
  std::vector<float> data(size);
  for (size_t i = 0; i < size; ++i) {
    data[i] = scale * std::sin(freq * static_cast<float>(i + 1));
  }
  return data;
}

// out[t, o, i'] = sum_i weights[i', i] * in[t, o, i].
std::vector<float> ReferenceInner(const std::vector<float>& in, int tokens,
                                  int outer_size, int inner_size,
                                  const std::vector<float>& weights) {
  std::vector<float> out(in.size());
  for (int t = 0; t < tokens; ++t) {
    for (int o = 0; o < outer_size; ++o) {
      const size_t base =
          (static_cast<size_t>(t) * outer_size + o) * inner_size;
      for (int i_out = 0; i_out < inner_size; ++i_out) {
        double acc = 0.0;
        for (int i = 0; i < inner_size; ++i) {
          acc += static_cast<double>(weights[i_out * inner_size + i]) *
                 in[base + i];
        }
        out[base + i_out] = static_cast<float>(acc);
      }
    }
  }
  return out;
}

// out[t, o', i] = sum_o weights[o', o] * in[t, o, i].
std::vector<float> ReferenceOuter(const std::vector<float>& in, int tokens,
                                  int outer_size, int inner_size,
                                  const std::vector<float>& weights) {
  std::vector<float> out(in.size());
  for (int t = 0; t < tokens; ++t) {
    const size_t token_base = static_cast<size_t>(t) * outer_size * inner_size;
    for (int o_out = 0; o_out < outer_size; ++o_out) {
      for (int i = 0; i < inner_size; ++i) {
        double acc = 0.0;
        for (int o = 0; o < outer_size; ++o) {
          acc += static_cast<double>(weights[o_out * outer_size + o]) *
                 in[token_base + static_cast<size_t>(o) * inner_size + i];
        }
        out[token_base + static_cast<size_t>(o_out) * inner_size + i] =
            static_cast<float>(acc);
      }
    }
  }
  return out;
}

KroneckerRotationAttributes MakeAttr(int inner_size, int outer_size,
                                     std::vector<float> inner_weights,
                                     std::vector<float> outer_weights) {
  KroneckerRotationAttributes attr;
  attr.inner_size = inner_size;
  attr.outer_size = outer_size;
  attr.inner_weights = std::move(inner_weights);
  attr.outer_weights = std::move(outer_weights);
  return attr;
}

// Tolerance of the comparison against the CPU reference. The kernels
// accumulate in FP32, so in FP32 they match it to rounding.
float ReferenceTolerance(CalculationsPrecision precision) {
  return precision == CalculationsPrecision::kF16 ? 2e-2f : 1e-5f;
}

// Tolerance of the comparison against the generic operation chain.
float ChainTolerance(CalculationsPrecision precision) {
  return precision == CalculationsPrecision::kF16 ? 2e-2f : 1e-5f;
}

// The `Reshape -> FullyConnected -> Transpose -> FullyConnected -> Transpose ->
// Reshape` chain that the kernel replaces.
GpuModelBuilder::TensorHandle AddReferenceLowering(
    GpuModelBuilder* builder, const GpuModelBuilder::TensorHandle& src,
    int inner_size, int outer_size, const std::vector<float>& inner_weights,
    const std::vector<float>& outer_weights) {
  const BHWC shape = src.tensor_desc.GetBHWCShape();
  const int tokens = shape.b * shape.h * shape.w;
  // `FullyConnected` weights carry trailing padding for the weight packing.
  constexpr size_t kWeightPadding = 16;
  auto fc = [&](const GpuModelBuilder::TensorHandle& x, int n,
                const std::vector<float>& weights) {
    ::ml_drift::FullyConnectedAttributes attr;
    attr.weights.shape = OHWI(n, 1, 1, n);
    attr.weights.data = weights;
    attr.weights.data.resize(weights.size() + kWeightPadding, 0.0f);
    return builder->FullyConnected(x, attr);
  };
  auto x = builder->Reshape(src, BHWC(1, 1, tokens * outer_size, inner_size));
  x = fc(x, inner_size, inner_weights);
  if (!outer_weights.empty()) {
    x = builder->Reshape(x, BHWC(1, tokens, outer_size, inner_size));
    x = builder->Transpose(x, BHWC(0, 1, 3, 2));
    x = builder->Reshape(x, BHWC(1, 1, tokens * inner_size, outer_size));
    x = fc(x, outer_size, outer_weights);
    x = builder->Reshape(x, BHWC(1, tokens, inner_size, outer_size));
    x = builder->Transpose(x, BHWC(0, 1, 3, 2));
  }
  return builder->Reshape(x, shape);
}

class KroneckerRotationKernelTest
    : public ::testing::Test,
      public ::testing::WithParamInterface<
          std::tuple<CalculationsPrecision, TensorStorageType>> {
 public:
  void SetUp() override {
    if (!exec_env) {
      GTEST_SKIP() << "TestExecutionEnvironment not initialized.";
    }
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    if (!exec_env->IsStorageSupported(storage(), data_type)) {
      GTEST_SKIP() << "Unsupported data type: "
                   << ::ml_drift::ToString(data_type)
                   << " storage type: " << ::ml_drift::ToString(storage());
    }
  }

 protected:
  CalculationsPrecision precision() const { return std::get<0>(GetParam()); }
  TensorStorageType storage() const { return std::get<1>(GetParam()); }

  // Runs the Kronecker rotation kernel on a tensor of `shape`, verifies that
  // `expected_rotation_nodes` GPU nodes are emitted (1, or 2 for the
  // two-dispatch fallback), and checks the result against the CPU reference
  // and against the generic operation chain. With `link_elementwise`, the
  // addition of a scalar follows the rotation and must be linked into the last
  // rotation kernel.
  absl::Status RunRotationTest(const BHWC& shape, int inner_size,
                               int outer_size, bool with_outer_stage = true,
                               int expected_rotation_nodes = 1,
                               bool link_elementwise = false) {
    constexpr float kLinkedOffset = 1.0f;
    const ::ml_drift::GpuInfo& gpu_info = exec_env->GetGpuInfo();
    GpuModelBuilder builder(gpu_info, {}, precision(), storage());
    const auto data_type = ::ml_drift::DeduceDataTypeFromPrecision(precision());
    const int tokens = shape.b * shape.h * shape.w;
    const bool has_outer = with_outer_stage;

    const std::vector<float> inner_weights =
        FillSin(static_cast<size_t>(inner_size) * inner_size, 0.25f, 0.37f);
    // Outer stages wider than 64 blocks get proportionally smaller weights.
    // Otherwise their partial sums grow so large that, in FP16, the
    // accumulation error of the generic chain alone exceeds `ChainTolerance`
    // (the kernels accumulate in FP32 and still match the CPU reference).
    const float outer_scale =
        0.25f * std::min(1.0f, 64.0f / static_cast<float>(outer_size));
    const std::vector<float> outer_weights =
        has_outer ? FillSin(static_cast<size_t>(outer_size) * outer_size,
                            outer_scale, 0.53f)
                  : std::vector<float>();

    auto src = builder.AddTensor(shape, data_type);
    ABSL_ASSIGN_OR_RETURN(
        auto rotated,
        AddKroneckerRotation(
            &builder, src,
            MakeAttr(inner_size, outer_size, inner_weights, outer_weights)));
    auto lowered = AddReferenceLowering(&builder, src, inner_size, outer_size,
                                        inner_weights, outer_weights);
    if (link_elementwise) {
      // The additions produce the model outputs, so that each kernel before
      // them has a single consumer that it can be linked with.
      rotated = builder.Add(rotated, kLinkedOffset);
      lowered = builder.Add(lowered, kLinkedOffset);
    }

    GpuModel gpu_model;
    ABSL_RETURN_IF_ERROR(builder.GetGpuModel(
        {{src.id, 0}}, {{rotated.id, 0}, {lowered.id, 1}}, &gpu_model));

    const std::string linked_suffix = absl::StrCat(
        " -> ", ::ml_drift::ToString(::ml_drift::OperationType::kAdd));
    int rotation_nodes = 0;
    int linked_rotation_nodes = 0;
    for (const auto& node : gpu_model.nodes) {
      if (absl::StrContains(node.name, "kronecker_rotation")) {
        ++rotation_nodes;
        if (absl::EndsWith(node.name, linked_suffix)) {
          ++linked_rotation_nodes;
        }
      }
    }
    EXPECT_EQ(rotation_nodes, expected_rotation_nodes);
    EXPECT_EQ(linked_rotation_nodes, link_elementwise ? 1 : 0);

    TensorFloat32 src_cpu;
    src_cpu.shape = shape;
    src_cpu.data = FillSin(shape.DimensionsProduct(), 0.5f, 0.13f);
    std::vector<float> expected = ReferenceInner(
        src_cpu.data, tokens, outer_size, inner_size, inner_weights);
    if (has_outer) {
      expected = ReferenceOuter(expected, tokens, outer_size, inner_size,
                                outer_weights);
    }
    if (link_elementwise) {
      for (float& value : expected) {
        value += kLinkedOffset;
      }
    }

    TensorFloat32 rotated_cpu;
    TensorFloat32 lowered_cpu;
    rotated_cpu.shape = shape;
    rotated_cpu.data.resize(shape.DimensionsProduct(), 0.0f);
    lowered_cpu.shape = shape;
    lowered_cpu.data.resize(shape.DimensionsProduct(), 0.0f);
    std::vector<TensorFloat32*> dst_cpu = {&rotated_cpu, &lowered_cpu};
    ABSL_RETURN_IF_ERROR(
        exec_env->ExecuteGpuModel({src_cpu}, dst_cpu, &gpu_model));

    const float reference_tol = ReferenceTolerance(precision());
    EXPECT_THAT(rotated_cpu.data,
                ::testing::Pointwise(FloatNearWithRelativeTolerance(
                                         reference_tol, reference_tol),
                                     expected))
        << "kernel vs. CPU reference";
    const float chain_tol = ChainTolerance(precision());
    EXPECT_THAT(rotated_cpu.data,
                ::testing::Pointwise(
                    FloatNearWithRelativeTolerance(chain_tol, chain_tol),
                    lowered_cpu.data))
        << "kernel vs. generic operation chain";
    return absl::OkStatus();
  }
};

TEST_P(KroneckerRotationKernelTest, DecodeSingleToken2048) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 64 * 32), /*inner_size=*/64,
                            /*outer_size=*/32));
}

TEST_P(KroneckerRotationKernelTest, DecodeSingleToken8192) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 128 * 64), /*inner_size=*/128,
                            /*outer_size=*/64));
}

TEST_P(KroneckerRotationKernelTest, DecodeSingleTokenSquareBlocks) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 16 * 16), /*inner_size=*/16,
                            /*outer_size=*/16));
}

TEST_P(KroneckerRotationKernelTest, DecodeSingleTokenInnerLargerThanOuter) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 32 * 8), /*inner_size=*/32,
                            /*outer_size=*/8));
}

TEST_P(KroneckerRotationKernelTest, InnerStageOnly) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 1, 32), /*inner_size=*/32,
                            /*outer_size=*/1, /*with_outer_stage=*/false));
}

TEST_P(KroneckerRotationKernelTest, InnerStageOnlyMultiTokenOddTail) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 11, 16 * 3), /*inner_size=*/16,
                            /*outer_size=*/3, /*with_outer_stage=*/false));
}

TEST_P(KroneckerRotationKernelTest, MultipleTokensOddTail) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 13, 16 * 8), /*inner_size=*/16,
                            /*outer_size=*/8));
}

TEST_P(KroneckerRotationKernelTest, PrefillTokenTiled64x32) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 32, 64 * 32), /*inner_size=*/64,
                            /*outer_size=*/32));
}

TEST_P(KroneckerRotationKernelTest, PrefillTokenTiled128x64) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 16, 128 * 64), /*inner_size=*/128,
                            /*outer_size=*/64));
}

TEST_P(KroneckerRotationKernelTest, MultipleTokensAlongHeightAndWidth) {
  ASSERT_OK(RunRotationTest(BHWC(1, 3, 5, 8 * 4), /*inner_size=*/8,
                            /*outer_size=*/4));
}

TEST_P(KroneckerRotationKernelTest, BatchedTokens) {
  ASSERT_OK(RunRotationTest(BHWC(3, 2, 3, 8 * 4), /*inner_size=*/8,
                            /*outer_size=*/4));
}

// `outer_size` above the limit of the fused kernel lowers to the two-dispatch
// fallback: the inner stage kernel followed by the outer stage kernel.
TEST_P(KroneckerRotationKernelTest, TwoDispatchFallback) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 3, 4 * 260), /*inner_size=*/4,
                            /*outer_size=*/260, /*with_outer_stage=*/true,
                            /*expected_rotation_nodes=*/2));
}

TEST_P(KroneckerRotationKernelTest, TwoDispatchFallbackBatchedTokens) {
  ASSERT_OK(RunRotationTest(BHWC(2, 2, 3, 4 * 260), /*inner_size=*/4,
                            /*outer_size=*/260, /*with_outer_stage=*/true,
                            /*expected_rotation_nodes=*/2));
}

TEST_P(KroneckerRotationKernelTest, FusedWithLinkedElementwise) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 13, 16 * 8), /*inner_size=*/16,
                            /*outer_size=*/8, /*with_outer_stage=*/true,
                            /*expected_rotation_nodes=*/1,
                            /*link_elementwise=*/true));
}

TEST_P(KroneckerRotationKernelTest, FusedBatchedWithLinkedElementwise) {
  ASSERT_OK(RunRotationTest(BHWC(3, 2, 3, 8 * 4), /*inner_size=*/8,
                            /*outer_size=*/4, /*with_outer_stage=*/true,
                            /*expected_rotation_nodes=*/1,
                            /*link_elementwise=*/true));
}

TEST_P(KroneckerRotationKernelTest, InnerStageOnlyWithLinkedElementwise) {
  ASSERT_OK(RunRotationTest(BHWC(1, 1, 11, 16 * 3), /*inner_size=*/16,
                            /*outer_size=*/3, /*with_outer_stage=*/false,
                            /*expected_rotation_nodes=*/1,
                            /*link_elementwise=*/true));
}

TEST_P(KroneckerRotationKernelTest, TwoDispatchFallbackWithLinkedElementwise) {
  ASSERT_OK(RunRotationTest(BHWC(2, 1, 3, 4 * 260), /*inner_size=*/4,
                            /*outer_size=*/260, /*with_outer_stage=*/true,
                            /*expected_rotation_nodes=*/2,
                            /*link_elementwise=*/true));
}

// GPU info of a WebGPU device with the default limits, for tests that build
// the GPU model without running it.
GpuInfo MakeWebGpuInfo(uint32_t max_work_groups_per_dimension = 65535u) {
  GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kWebGpu;
  gpu_info.webgpu_info.max_compute_workgroups_per_dimension =
      max_work_groups_per_dimension;
  return gpu_info;
}

// A tensor that is not registered in a `GpuModelBuilder`, for calls that are
// rejected before the model is touched.
GpuModelBuilder::TensorHandle MakeTensorHandle(const BHWC& shape,
                                               DataType data_type) {
  GpuModelBuilder::TensorHandle handle;
  handle.tensor_desc = TensorDescriptor(
      data_type, TensorStorageType::kBuffer,
      shape.b == 1 ? ::ml_drift::Layout::kHWC : ::ml_drift::Layout::kBHWC);
  handle.tensor_desc.SetBHWCShape(shape);
  handle.id = 0;
  return handle;
}

KroneckerRotationAttributes MakeConstantAttr(int inner_size, int outer_size,
                                             bool with_outer_stage) {
  return MakeAttr(
      inner_size, outer_size,
      std::vector<float>(static_cast<size_t>(inner_size) * inner_size, 0.1f),
      with_outer_stage
          ? std::vector<float>(static_cast<size_t>(outer_size) * outer_size,
                               0.1f)
          : std::vector<float>());
}

// Builds, without running it, the GPU model of the rotation of a float32
// tensor of `shape`.
absl::Status BuildRotationModel(const GpuInfo& gpu_info, const BHWC& shape,
                                int inner_size, int outer_size,
                                bool with_outer_stage, GpuModel* gpu_model) {
  GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF32,
                          TensorStorageType::kBuffer);
  auto src = builder.AddTensor(shape, DataType::kFloat32);
  ABSL_ASSIGN_OR_RETURN(
      auto dst,
      AddKroneckerRotation(
          &builder, src,
          MakeConstantAttr(inner_size, outer_size, with_outer_stage)));
  return builder.GetGpuModel(std::vector<GpuModelBuilder::ValueId>{src.id},
                             std::vector<GpuModelBuilder::ValueId>{dst.id},
                             gpu_model);
}

// Dispatches that `op` offers when the compiled kernel supports work groups of
// at most `max_work_group_size` threads (0 if the limit is unknown).
std::vector<GPUOperation::DispatchInfo> GetDispatches(
    const GpuInfo& gpu_info, int max_work_group_size, GPUOperation* op) {
  op->RecalculateGridSize();
  std::vector<GPUOperation::DispatchInfo> dispatches;
  op->GetPossibleDispatches(
      TuningType::kFast, gpu_info,
      KernelInfo{/*private_memory_size=*/0, max_work_group_size},
      &dispatches);
  return dispatches;
}

TEST(KroneckerRotationDispatchTest, FusedKernelNeedsItsExactWorkGroup) {
  const GpuInfo gpu_info = MakeWebGpuInfo();
  GpuModel gpu_model;
  ASSERT_OK(BuildRotationModel(gpu_info, BHWC(1, 1, 16, 64 * 32),
                               /*inner_size=*/64, /*outer_size=*/32,
                               /*with_outer_stage=*/true, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1u);
  ASSERT_EQ(gpu_model.nodes[0].name, "kronecker_rotation_fused");
  GPUOperation* op = gpu_model.nodes[0].gpu_operation.get();
  // One thread per outer block; 16 output slices by 2 tiles of 8 tokens.
  EXPECT_EQ(op->work_group_size_.x, 32);
  EXPECT_EQ(op->work_group_size_.y, 1);
  EXPECT_EQ(op->work_group_size_.z, 1);

  // The compiled kernel allows fewer threads than the work group: no dispatch.
  EXPECT_THAT(GetDispatches(gpu_info, /*max_work_group_size=*/31, op),
              ::testing::IsEmpty());
  // A limit that fits, or no reported limit (0): the fixed work group.
  for (const int max_work_group_size : {32, 1024, 0}) {
    const auto dispatches = GetDispatches(gpu_info, max_work_group_size, op);
    ASSERT_EQ(dispatches.size(), 1u) << max_work_group_size;
    EXPECT_EQ(dispatches[0].work_group_size.x, 32);
    EXPECT_EQ(dispatches[0].work_group_size.y, 1);
    EXPECT_EQ(dispatches[0].work_group_size.z, 1);
    EXPECT_EQ(dispatches[0].work_groups_count.x, 16);
    EXPECT_EQ(dispatches[0].work_groups_count.y, 2);
    EXPECT_EQ(dispatches[0].work_groups_count.z, 1);
  }
}

TEST(KroneckerRotationDispatchTest, InnerKernelShrinksToKernelWorkGroupLimit) {
  const GpuInfo gpu_info = MakeWebGpuInfo();
  GpuModel gpu_model;
  ASSERT_OK(BuildRotationModel(gpu_info, BHWC(1, 1, 11, 16 * 3),
                               /*inner_size=*/16, /*outer_size=*/3,
                               /*with_outer_stage=*/false, &gpu_model));
  ASSERT_EQ(gpu_model.nodes.size(), 1u);
  ASSERT_EQ(gpu_model.nodes[0].name, "kronecker_rotation_inner");
  GPUOperation* op = gpu_model.nodes[0].gpu_operation.get();

  // 12 output slices by 2 tiles of 8 tokens. A limit that fits, or no reported
  // limit (0): the default work group.
  for (const int max_work_group_size : {32, 1024, 0}) {
    const auto dispatches = GetDispatches(gpu_info, max_work_group_size, op);
    ASSERT_EQ(dispatches.size(), 1u) << max_work_group_size;
    EXPECT_EQ(dispatches[0].work_group_size.x, 32);
    EXPECT_EQ(dispatches[0].work_group_size.y, 1);
    EXPECT_EQ(dispatches[0].work_group_size.z, 1);
    EXPECT_EQ(dispatches[0].work_groups_count.x, 1);
    EXPECT_EQ(dispatches[0].work_groups_count.y, 2);
    EXPECT_EQ(dispatches[0].work_groups_count.z, 1);
  }
  // The kernel only uses global ids, so a smaller limit shrinks the work group.
  const auto dispatches =
      GetDispatches(gpu_info, /*max_work_group_size=*/8, op);
  ASSERT_EQ(dispatches.size(), 1u);
  EXPECT_EQ(dispatches[0].work_group_size.x, 8);
  EXPECT_EQ(dispatches[0].work_group_size.y, 1);
  EXPECT_EQ(dispatches[0].work_group_size.z, 1);
  EXPECT_EQ(dispatches[0].work_groups_count.x, 2);
  EXPECT_EQ(dispatches[0].work_groups_count.y, 2);
  EXPECT_EQ(dispatches[0].work_groups_count.z, 1);
}

TEST(KroneckerRotationDispatchTest, InnerKernelFitsWorkGroupCountLimit) {
  // 1024 tokens in tiles of 8 take 128 work groups along Y with the default
  // work group of (32, 1, 1).
  const BHWC shape(1, 1, 1024, 16);
  {
    const GpuInfo gpu_info = MakeWebGpuInfo();
    GpuModel gpu_model;
    ASSERT_OK(BuildRotationModel(gpu_info, shape, /*inner_size=*/16,
                                 /*outer_size=*/1, /*with_outer_stage=*/false,
                                 &gpu_model));
    ASSERT_EQ(gpu_model.nodes.size(), 1u);
    const auto dispatches =
        GetDispatches(gpu_info, /*max_work_group_size=*/256,
                      gpu_model.nodes[0].gpu_operation.get());
    ASSERT_EQ(dispatches.size(), 1u);
    EXPECT_EQ(dispatches[0].work_group_size.x, 32);
    EXPECT_EQ(dispatches[0].work_group_size.y, 1);
    EXPECT_EQ(dispatches[0].work_groups_count.x, 1);
    EXPECT_EQ(dispatches[0].work_groups_count.y, 128);
  }
  // A device that launches at most 16 work groups per dimension: the work
  // group grows to 8 along Y, the most that 256 threads allow.
  const GpuInfo small_gpu_info =
      MakeWebGpuInfo(/*max_work_groups_per_dimension=*/16);
  {
    GpuModel gpu_model;
    ASSERT_OK(BuildRotationModel(small_gpu_info, shape, /*inner_size=*/16,
                                 /*outer_size=*/1, /*with_outer_stage=*/false,
                                 &gpu_model));
    ASSERT_EQ(gpu_model.nodes.size(), 1u);
    const auto dispatches =
        GetDispatches(small_gpu_info, /*max_work_group_size=*/256,
                      gpu_model.nodes[0].gpu_operation.get());
    ASSERT_EQ(dispatches.size(), 1u);
    EXPECT_EQ(dispatches[0].work_group_size.x, 32);
    EXPECT_EQ(dispatches[0].work_group_size.y, 8);
    EXPECT_EQ(dispatches[0].work_groups_count.x, 1);
    EXPECT_EQ(dispatches[0].work_groups_count.y, 16);
  }
  // Twice the tokens do not fit even with the largest work group.
  GpuModel gpu_model;
  EXPECT_EQ(BuildRotationModel(small_gpu_info, BHWC(1, 1, 2048, 16),
                               /*inner_size=*/16, /*outer_size=*/1,
                               /*with_outer_stage=*/false, &gpu_model)
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(KroneckerRotationSupportTest, RequiresFloat32OrFloat16Tensor) {
  const GpuInfo gpu_info = MakeWebGpuInfo();
  GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF32,
                          TensorStorageType::kBuffer);
  const BHWC shape(1, 1, 1, 32);
  const KroneckerRotationAttributes attr = MakeConstantAttr(
      /*inner_size=*/32, /*outer_size=*/1, /*with_outer_stage=*/false);
  for (const DataType data_type :
       {DataType::kInt32, DataType::kInt8, DataType::kBfloat16,
        DataType::kFloat64}) {
    EXPECT_EQ(AddKroneckerRotation(&builder, MakeTensorHandle(shape, data_type),
                                   attr)
                  .status()
                  .code(),
              absl::StatusCode::kInvalidArgument)
        << ::ml_drift::ToString(data_type);
  }
}

TEST(KroneckerRotationSupportTest, RequiresPositiveTokenCountThatFitsInInt) {
  for (const BHWC& shape :
       {BHWC(1, 1, 0, 32), BHWC(1, 0, 4, 32), BHWC(0, 1, 4, 32),
        BHWC(1, 1, -1, 32), BHWC(65536, 65536, 1, 32),
        BHWC(1, 2, 1 << 30, 32), BHWC(65536, 65536, 65536, 32)}) {
    EXPECT_FALSE(IsKroneckerRotationSupported(shape, 32, 1,
                                              /*has_outer_stage=*/false))
        << shape.b << "x" << shape.h << "x" << shape.w;
  }
  EXPECT_TRUE(IsKroneckerRotationSupported(
      BHWC(1, 1, std::numeric_limits<int>::max(), 32), 32, 1,
      /*has_outer_stage=*/false));

  // `AddKroneckerRotation` rejects the same shapes.
  const GpuInfo gpu_info = MakeWebGpuInfo();
  GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF32,
                          TensorStorageType::kBuffer);
  EXPECT_EQ(AddKroneckerRotation(
                &builder,
                MakeTensorHandle(BHWC(1, 1, 0, 32), DataType::kFloat32),
                MakeConstantAttr(/*inner_size=*/32, /*outer_size=*/1,
                                 /*with_outer_stage=*/false))
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(KroneckerRotationSupportTest, RequiresBlocksAlignedToSlices) {
  EXPECT_TRUE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 2048), 64, 32,
                                           /*has_outer_stage=*/true));
  EXPECT_TRUE(IsKroneckerRotationSupported(BHWC(1, 1, 1024, 8192), 128, 64,
                                           /*has_outer_stage=*/true));
  EXPECT_TRUE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 32), 32, 1,
                                           /*has_outer_stage=*/false));
  // Inner block is not a multiple of 4 channels.
  EXPECT_FALSE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 60), 6, 10,
                                            /*has_outer_stage=*/false));
  // The outer stage needs a number of blocks that is a multiple of 4; the
  // inner stage alone does not.
  EXPECT_FALSE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 48), 16, 3,
                                            /*has_outer_stage=*/true));
  EXPECT_TRUE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 48), 16, 3,
                                           /*has_outer_stage=*/false));
  // Channels do not match outer_size * inner_size.
  EXPECT_FALSE(IsKroneckerRotationSupported(BHWC(1, 1, 1, 100), 16, 4,
                                            /*has_outer_stage=*/true));
}

::ml_drift::GpuInfo MakeAppleMetalGpuInfo(
    const std::string& apple_gpu_name = "apple m5 max",
    ::ml_drift::MetalLanguageVersion msl_version =
        ::ml_drift::MetalLanguageVersion::kMetal3_2) {
  ::ml_drift::GpuInfo gpu_info;
  gpu_info.gpu_api = ::ml_drift::GpuApi::kMetal;
  gpu_info.vendor = ::ml_drift::GpuVendor::kApple;
  gpu_info.apple_info = ::ml_drift::AppleInfo(apple_gpu_name);
  gpu_info.supported_wave_sizes = {32};
  gpu_info.metal_info.language_version = msl_version;
  gpu_info.metal_info.max_work_group_size_x = 1024;
  gpu_info.metal_info.max_work_group_size_y = 1024;
  gpu_info.metal_info.max_work_group_size_z = 1024;
  gpu_info.metal_info.buffer_max_size = 1024ULL * 1024 * 1024;
  return gpu_info;
}

TEST(KroneckerRotationAppleMmaTest, SelectsAppleMmaForEligibleMetalShapes) {
  const ::ml_drift::GpuInfo m5 = MakeAppleMetalGpuInfo("apple m5 max");
  auto build_model = [](const ::ml_drift::GpuInfo& gpu_info,
                        CalculationsPrecision precision, const BHWC& shape,
                        int inner_size, int outer_size, bool has_outer = true) {
    GpuModelBuilder builder(gpu_info, {}, precision,
                            TensorStorageType::kBuffer);
    const auto dtype = ::ml_drift::DeduceDataTypeFromPrecision(precision);
    auto src = builder.AddTensor(shape, dtype);
    std::vector<float> iw(static_cast<size_t>(inner_size) * inner_size, 0.1f);
    std::vector<float> ow =
        has_outer ? std::vector<float>(
                        static_cast<size_t>(outer_size) * outer_size, 0.1f)
                  : std::vector<float>();
    auto dst = AddKroneckerRotation(&builder, src,
                                    MakeAttr(inner_size, outer_size, iw, ow));
    EXPECT_OK(dst);
    GpuModel model;
    if (dst.ok()) {
      EXPECT_OK(builder.GetGpuModel({src.id}, {dst->id}, &model));
    }
    return model;
  };

  // All 5 Qwen4 shapes in both decode (T=1) and prefill (T=32) select Apple
  // MMA on FP16 Metal.
  for (int tokens : {1, 32}) {
    for (auto [inner, outer] : std::vector<std::pair<int, int>>{
             {16, 16}, {32, 16}, {64, 32}, {64, 64}, {128, 64}}) {
      GpuModel model =
          build_model(m5, CalculationsPrecision::kF16,
                      BHWC(1, 1, tokens, inner * outer), inner, outer);
      ASSERT_EQ(model.nodes.size(), 1u)
          << "tokens=" << tokens << " " << inner << "x" << outer;
      EXPECT_EQ(model.nodes[0].name, "kronecker_rotation_apple_mma");
      const std::string& code = model.nodes[0].gpu_operation->code_;
      EXPECT_TRUE(absl::StrContains(code, "simdgroup_multiply_accumulate"));
      EXPECT_TRUE(absl::StrContains(code, "simd_shuffle_xor"));
    }
  }

  // FP32 stays on the FP32-accumulated fused kernel.
  {
    GpuModel f32 = build_model(m5, CalculationsPrecision::kF32,
                               BHWC(1, 1, 1, 64 * 32), 64, 32);
    ASSERT_EQ(f32.nodes.size(), 1u);
    EXPECT_EQ(f32.nodes[0].name, "kronecker_rotation_fused");
  }
  // Non-multiple-of-16 dimensions fall back to the generic fused kernel.
  {
    GpuModel small = build_model(m5, CalculationsPrecision::kF16,
                                 BHWC(1, 1, 1, 8 * 8), 8, 8);
    ASSERT_EQ(small.nodes.size(), 1u);
    EXPECT_EQ(small.nodes[0].name, "kronecker_rotation_fused");
  }
  // Older Apple GPU without simdgroup_matrix support falls back cleanly.
  {
    const ::ml_drift::GpuInfo a13 = MakeAppleMetalGpuInfo("apple a13");
    GpuModel model = build_model(a13, CalculationsPrecision::kF16,
                                 BHWC(1, 1, 1, 64 * 32), 64, 32);
    ASSERT_EQ(model.nodes.size(), 1u);
    EXPECT_EQ(model.nodes[0].name, "kronecker_rotation_fused");
  }
  // Metal < 2.3 falls back cleanly.
  {
    const ::ml_drift::GpuInfo old_msl = MakeAppleMetalGpuInfo(
        "apple m5 max", ::ml_drift::MetalLanguageVersion::kMetal2_2);
    GpuModel model = build_model(old_msl, CalculationsPrecision::kF16,
                                 BHWC(1, 1, 1, 64 * 32), 64, 32);
    ASSERT_EQ(model.nodes.size(), 1u);
    EXPECT_EQ(model.nodes[0].name, "kronecker_rotation_fused");
  }
}

// Checks that `op`, whose code is generated for one exact work group size,
// offers that work group when the compiled kernel supports it or reports no
// limit (0), and no dispatch when the kernel supports fewer threads.
void ExpectOnlyFixedWorkGroupDispatch(const GpuInfo& gpu_info,
                                      GPUOperation* op) {
  const auto work_group = op->work_group_size_;
  const int launch_size = work_group.x * work_group.y * work_group.z;
  EXPECT_THAT(GetDispatches(gpu_info, launch_size - 1, op),
              ::testing::IsEmpty());
  for (const int max_work_group_size : {launch_size, launch_size + 1, 0}) {
    const auto dispatches = GetDispatches(gpu_info, max_work_group_size, op);
    ASSERT_EQ(dispatches.size(), 1u) << max_work_group_size;
    EXPECT_EQ(dispatches[0].work_group_size.x, work_group.x);
    EXPECT_EQ(dispatches[0].work_group_size.y, work_group.y);
    EXPECT_EQ(dispatches[0].work_group_size.z, work_group.z);
  }
}

TEST(KroneckerRotationAppleMmaTest, NeedsItsExactWorkGroup) {
  const GpuInfo m5 = MakeAppleMetalGpuInfo("apple m5 max");
  for (int tokens : {1, 32}) {
    GpuModelBuilder builder(m5, {}, CalculationsPrecision::kF16,
                            TensorStorageType::kBuffer);
    auto src =
        builder.AddTensor(BHWC(1, 1, tokens, 64 * 32), DataType::kFloat16);
    auto dst = AddKroneckerRotation(
        &builder, src,
        MakeConstantAttr(/*inner_size=*/64, /*outer_size=*/32,
                         /*with_outer_stage=*/true));
    ASSERT_OK(dst);
    GpuModel model;
    ASSERT_OK(builder.GetGpuModel({src.id}, {dst->id}, &model));
    ASSERT_EQ(model.nodes.size(), 1u);
    ASSERT_EQ(model.nodes[0].name, "kronecker_rotation_apple_mma");
    ExpectOnlyFixedWorkGroupDispatch(m5, model.nodes[0].gpu_operation.get());
  }
}

TEST(KroneckerRotationAppleMmaTest,
     PackedWeightsAndLaneMappingMatchCpuReference) {
  // Simulates Apple's 8x8 simdgroup_matrix lane mapping directly on the packed
  // constant tensors emitted by `AddKroneckerRotation` so weight packing and
  // fragment indexing are verified even on non-Apple test hosts.
  const ::ml_drift::GpuInfo m5 = MakeAppleMetalGpuInfo("apple m5 max");
  for (auto [tokens, inner, outer] : std::vector<std::tuple<int, int, int>>{
           {1, 16, 16}, {1, 128, 64}, {6, 64, 32}}) {
    const BHWC shape(1, 1, tokens, inner * outer);
    const std::vector<float> iw =
        FillSin(static_cast<size_t>(inner) * inner, 0.25f, 0.37f);
    const std::vector<float> ow =
        FillSin(static_cast<size_t>(outer) * outer, 0.25f, 0.53f);

    GpuModelBuilder builder(m5, {}, CalculationsPrecision::kF16,
                            TensorStorageType::kBuffer);
    auto src = builder.AddTensor(shape, ::ml_drift::DataType::kFloat16);
    ASSERT_OK_AND_ASSIGN(
        auto dst,
        AddKroneckerRotation(&builder, src, MakeAttr(inner, outer, iw, ow)));
    GpuModel model;
    ASSERT_OK(builder.GetGpuModel({src.id}, {dst.id}, &model));
    ASSERT_EQ(model.nodes.size(), 1u);
    ASSERT_EQ(model.nodes[0].name, "kronecker_rotation_apple_mma");
    ASSERT_EQ(model.nodes[0].inputs.size(), 3u);

    TensorFloat32 b1_packed;
    TensorFloat32 a2_packed;
    model.const_tensors.at(model.nodes[0].inputs[1]).DownloadData(&b1_packed);
    model.const_tensors.at(model.nodes[0].inputs[2]).DownloadData(&a2_packed);
    ASSERT_EQ(b1_packed.shape, BHWC(1, inner / 8, (inner / 16) * 32, 4));
    ASSERT_EQ(a2_packed.shape, BHWC(1, outer / 8, (outer / 16) * 32, 4));

    auto mma8x8 = [](const float a[8][8], const float b[8][8], float c[8][8]) {
      for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
          float acc = c[i][j];
          for (int k = 0; k < 8; ++k) {
            acc += a[i][k] * b[k][j];
          }
          c[i][j] = acc;
        }
      }
    };
    auto lane_coords = [](int lane, int& sm, int& sn) {
      const int qid = lane >> 2;
      sm = (qid & 4) + ((lane >> 1) & 3);
      sn = ((qid & 2) << 1) + ((lane & 1) << 1);
    };

    const std::vector<float> x_in =
        FillSin(shape.DimensionsProduct(), 0.5f, 0.13f);
    std::vector<float> sim_out(x_in.size(), 0.0f);
    for (int t = 0; t < tokens; ++t) {
      std::vector<float> t_mat(static_cast<size_t>(outer) * inner, 0.0f);
      // Stage 1 using packed B1.
      for (int mt = 0; mt < outer / 8; ++mt) {
        for (int nt = 0; nt < inner / 8; ++nt) {
          float acc[8][8] = {};
          for (int kp = 0; kp < inner / 16; ++kp) {
            float a0[8][8] = {};
            float a1[8][8] = {};
            float b0[8][8] = {};
            float b1[8][8] = {};
            for (int lane = 0; lane < 32; ++lane) {
              int sm = 0;
              int sn = 0;
              lane_coords(lane, sm, sn);
              const size_t x_row =
                  (static_cast<size_t>(t) * outer + mt * 8 + sm) * inner;
              a0[sm][sn + 0] = x_in[x_row + kp * 16 + sn + 0];
              a0[sm][sn + 1] = x_in[x_row + kp * 16 + sn + 1];
              a1[sm][sn + 0] = x_in[x_row + kp * 16 + 8 + sn + 0];
              a1[sm][sn + 1] = x_in[x_row + kp * 16 + 8 + sn + 1];
              const size_t b_idx =
                  (static_cast<size_t>(nt) * b1_packed.shape.w + kp * 32 +
                   lane) *
                  4;
              b0[sm][sn + 0] = b1_packed.data[b_idx + 0];
              b0[sm][sn + 1] = b1_packed.data[b_idx + 1];
              b1[sm][sn + 0] = b1_packed.data[b_idx + 2];
              b1[sm][sn + 1] = b1_packed.data[b_idx + 3];
            }
            mma8x8(a0, b0, acc);
            mma8x8(a1, b1, acc);
          }
          for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
              t_mat[static_cast<size_t>(mt * 8 + i) * inner + nt * 8 + j] =
                  acc[i][j];
            }
          }
        }
      }
      // Stage 2 using packed A2.
      for (int mt = 0; mt < outer / 8; ++mt) {
        for (int nt = 0; nt < inner / 8; ++nt) {
          float acc[8][8] = {};
          for (int jp = 0; jp < outer / 16; ++jp) {
            float a0[8][8] = {};
            float a1[8][8] = {};
            float b0[8][8] = {};
            float b1[8][8] = {};
            for (int lane = 0; lane < 32; ++lane) {
              int sm = 0;
              int sn = 0;
              lane_coords(lane, sm, sn);
              const size_t a_idx =
                  (static_cast<size_t>(mt) * a2_packed.shape.w + jp * 32 +
                   lane) *
                  4;
              a0[sm][sn + 0] = a2_packed.data[a_idx + 0];
              a0[sm][sn + 1] = a2_packed.data[a_idx + 1];
              a1[sm][sn + 0] = a2_packed.data[a_idx + 2];
              a1[sm][sn + 1] = a2_packed.data[a_idx + 3];
              b0[sm][sn + 0] = t_mat[static_cast<size_t>(jp * 16 + sm) * inner +
                                     nt * 8 + sn + 0];
              b0[sm][sn + 1] = t_mat[static_cast<size_t>(jp * 16 + sm) * inner +
                                     nt * 8 + sn + 1];
              b1[sm][sn + 0] =
                  t_mat[static_cast<size_t>(jp * 16 + 8 + sm) * inner + nt * 8 +
                        sn + 0];
              b1[sm][sn + 1] =
                  t_mat[static_cast<size_t>(jp * 16 + 8 + sm) * inner + nt * 8 +
                        sn + 1];
            }
            mma8x8(a0, b0, acc);
            mma8x8(a1, b1, acc);
          }
          for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
              sim_out[(static_cast<size_t>(t) * outer + mt * 8 + i) * inner +
                      nt * 8 + j] = acc[i][j];
            }
          }
        }
      }
    }

    std::vector<float> expected =
        ReferenceOuter(ReferenceInner(x_in, tokens, outer, inner, iw), tokens,
                       outer, inner, ow);
    EXPECT_THAT(sim_out,
                ::testing::Pointwise(
                    FloatNearWithRelativeTolerance(2e-2f, 2e-2f), expected))
        << "tokens=" << tokens << " " << inner << "x" << outer;
  }
}

TEST(KroneckerRotationAppleMmaTest,
     SelectsCoalescedPrefillAppleMmaForLargeNonCc4Prefill) {
  const ::ml_drift::GpuInfo m5 = MakeAppleMetalGpuInfo("apple m5 max");
  auto build_model = [&](const BHWC& shape, int inner_size, int outer_size,
                         bool cc4_layout = false) {
    GpuModelBuilder builder(m5, {}, CalculationsPrecision::kF16,
                            TensorStorageType::kBuffer);
    ::ml_drift::TensorDescriptor desc(
        ::ml_drift::DataType::kFloat16, TensorStorageType::kBuffer,
        shape.b > 1 ? ::ml_drift::Layout::kBHWC : ::ml_drift::Layout::kHWC,
        cc4_layout ? ::ml_drift::TensorDescriptor::PhysicalLayout1D::kDHWBCC4
                   : ::ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
    desc.SetBHWCShape(shape);
    auto src = builder.AddTensor(desc);
    std::vector<float> iw(static_cast<size_t>(inner_size) * inner_size, 0.1f);
    std::vector<float> ow(static_cast<size_t>(outer_size) * outer_size, 0.1f);
    auto dst = AddKroneckerRotation(&builder, src,
                                    MakeAttr(inner_size, outer_size, iw, ow));
    EXPECT_OK(dst);
    GpuModel model;
    if (dst.ok()) {
      EXPECT_OK(builder.GetGpuModel({src.id}, {dst->id}, &model));
    }
    return model;
  };

  // Large non-CC4 prefill shapes (W >= 64, C >= 2048) select the 2-pass
  // coalesced Apple Metal MMA prefill kernels.
  for (int tokens : {64, 128, 1024}) {
    for (auto [inner, outer] : std::vector<std::pair<int, int>>{
             {64, 32}, {64, 64}, {128, 64}, {16, 128}, {64, 48}}) {
      GpuModel model =
          build_model(BHWC(1, 1, tokens, inner * outer), inner, outer);
      ASSERT_EQ(model.nodes.size(), 2u)
          << "tokens=" << tokens << " " << inner << "x" << outer;
      EXPECT_EQ(model.nodes[0].name,
                "kronecker_rotation_inner_apple_mma_prefill");
      EXPECT_EQ(model.nodes[1].name,
                "kronecker_rotation_outer_apple_mma_prefill");
      EXPECT_TRUE(absl::StrContains(model.nodes[0].gpu_operation->code_,
                                    "simdgroup_multiply_accumulate"));
      EXPECT_TRUE(absl::StrContains(model.nodes[1].gpu_operation->code_,
                                    "simdgroup_multiply_accumulate"));
    }
  }

  // Large-batch MoE hidden projections (W >= 1024, C >= 512) also select the
  // 2-pass coalesced Apple Metal MMA prefill kernels.
  {
    GpuModel moe = build_model(BHWC(1, 1, 1024, 32 * 16), 32, 16);
    ASSERT_EQ(moe.nodes.size(), 2u);
    EXPECT_EQ(moe.nodes[0].name, "kronecker_rotation_inner_apple_mma_prefill");
    EXPECT_EQ(moe.nodes[1].name, "kronecker_rotation_outer_apple_mma_prefill");
  }

  // Below the channel/batch thresholds (C < 512 at W=1024, or C < 2048 at
  // W < 1024), stay on the single-dispatch fused MMA kernel.
  {
    GpuModel tiny_c = build_model(BHWC(1, 1, 1024, 16 * 16), 16, 16);
    ASSERT_EQ(tiny_c.nodes.size(), 1u);
    EXPECT_EQ(tiny_c.nodes[0].name, "kronecker_rotation_apple_mma");
    GpuModel small_w = build_model(BHWC(1, 1, 128, 32 * 16), 32, 16);
    ASSERT_EQ(small_w.nodes.size(), 1u);
    EXPECT_EQ(small_w.nodes[0].name, "kronecker_rotation_apple_mma");
  }

  // CC4 layouts stay on the single-dispatch fused MMA kernel (already coalesced
  // along channels).
  {
    GpuModel cc4 = build_model(BHWC(1, 1, 1024, 128 * 64), 128, 64,
                               /*cc4_layout=*/true);
    ASSERT_EQ(cc4.nodes.size(), 1u);
    EXPECT_EQ(cc4.nodes[0].name, "kronecker_rotation_apple_mma");
  }

  // Non-1D token layouts (H > 1 or B > 1) stay on single-dispatch fused MMA.
  {
    GpuModel multi_h = build_model(BHWC(1, 2, 64, 64 * 32), 64, 32);
    ASSERT_EQ(multi_h.nodes.size(), 1u);
    EXPECT_EQ(multi_h.nodes[0].name, "kronecker_rotation_apple_mma");
    GpuModel multi_b = build_model(BHWC(2, 1, 64, 64 * 32), 64, 32);
    ASSERT_EQ(multi_b.nodes.size(), 1u);
    EXPECT_EQ(multi_b.nodes[0].name, "kronecker_rotation_apple_mma");
  }

  // Huge token counts whose coalesced prefill `GetGridSize().x` would overflow
  // signed 32-bit `int` fall back cleanly without selecting coalesced prefill.
  for (int huge_w : {134217728, std::numeric_limits<int>::max()}) {
    GpuModel huge = build_model(BHWC(1, 1, huge_w, 64 * 128), 64, 128);
    ASSERT_FALSE(huge.nodes.empty());
    for (const auto& node : huge.nodes) {
      EXPECT_NE(node.name, "kronecker_rotation_inner_apple_mma_prefill");
      EXPECT_NE(node.name, "kronecker_rotation_outer_apple_mma_prefill");
    }
  }
}

TEST(KroneckerRotationAppleMmaTest, CoalescedPrefillNeedsItsExactWorkGroups) {
  const GpuInfo m5 = MakeAppleMetalGpuInfo("apple m5 max");
  GpuModelBuilder builder(m5, {}, CalculationsPrecision::kF16,
                          TensorStorageType::kBuffer);
  TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kBuffer,
                        ::ml_drift::Layout::kHWC,
                        TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
  desc.SetBHWCShape(BHWC(1, 1, 1024, 128 * 64));
  auto src = builder.AddTensor(desc);
  auto dst = AddKroneckerRotation(
      &builder, src,
      MakeConstantAttr(/*inner_size=*/128, /*outer_size=*/64,
                       /*with_outer_stage=*/true));
  ASSERT_OK(dst);
  GpuModel model;
  ASSERT_OK(builder.GetGpuModel({src.id}, {dst->id}, &model));
  ASSERT_EQ(model.nodes.size(), 2u);
  ASSERT_EQ(model.nodes[0].name, "kronecker_rotation_inner_apple_mma_prefill");
  ASSERT_EQ(model.nodes[1].name, "kronecker_rotation_outer_apple_mma_prefill");
  for (const auto& node : model.nodes) {
    ExpectOnlyFixedWorkGroupDispatch(m5, node.gpu_operation.get());
  }
}

TEST(KroneckerRotationAppleMmaTest,
     CoalescedPrefillPass1AndPass2SimulationMatchesCpuReference) {
  // Simulates the exact threadgroup-memory indexing, double buffering, warp
  // decomposition, boundary clamping, and Apple 8x8 MMA lane mapping of both
  // coalesced prefill passes directly on the emitted packed weights.
  const ::ml_drift::GpuInfo m5 = MakeAppleMetalGpuInfo("apple m5 max");
  auto mma8x8 = [](const float a[8][8], const float b[8][8], float c[8][8]) {
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) {
        float acc = c[i][j];
        for (int k = 0; k < 8; ++k) {
          acc += a[i][k] * b[k][j];
        }
        c[i][j] = acc;
      }
    }
  };
  auto lane_coords = [](int lane, int& sm, int& sn) {
    const int qid = lane >> 2;
    sm = (qid & 4) + ((lane >> 1) & 3);
    sn = ((qid & 2) << 1) + ((lane & 1) << 1);
  };

  for (auto [tokens, inner, outer] : std::vector<std::tuple<int, int, int>>{
           {67, 64, 32}, {73, 128, 64}, {65, 16, 128}, {69, 64, 48}}) {
    const BHWC shape(1, 1, tokens, inner * outer);
    const int block_slices = inner / 4;
    const std::vector<float> iw =
        FillSin(static_cast<size_t>(inner) * inner, 0.25f, 0.37f);
    const std::vector<float> ow =
        FillSin(static_cast<size_t>(outer) * outer, 0.25f, 0.53f);

    GpuModelBuilder builder(m5, {}, CalculationsPrecision::kF16,
                            TensorStorageType::kBuffer);
    auto src = builder.AddTensor(shape, ::ml_drift::DataType::kFloat16);
    ASSERT_OK_AND_ASSIGN(
        auto dst,
        AddKroneckerRotation(&builder, src, MakeAttr(inner, outer, iw, ow)));
    GpuModel model;
    ASSERT_OK(builder.GetGpuModel({src.id}, {dst.id}, &model));
    ASSERT_EQ(model.nodes.size(), 2u);
    ASSERT_EQ(model.nodes[0].name,
              "kronecker_rotation_inner_apple_mma_prefill");
    ASSERT_EQ(model.nodes[1].name,
              "kronecker_rotation_outer_apple_mma_prefill");

    TensorFloat32 b1_packed;
    TensorFloat32 a2_packed;
    model.const_tensors.at(model.nodes[0].inputs[1]).DownloadData(&b1_packed);
    model.const_tensors.at(model.nodes[1].inputs[1]).DownloadData(&a2_packed);

    const std::vector<float> x_in =
        FillSin(shape.DimensionsProduct(), 0.5f, 0.13f);
    auto read_slice = [&](const std::vector<float>& buf, int x, int s, int c) {
      return buf[static_cast<size_t>(x) * shape.c + s * 4 + c];
    };
    auto write_slice = [&](std::vector<float>& buf, int x, int s, int c,
                           float v) {
      buf[static_cast<size_t>(x) * shape.c + s * 4 + c] = v;
    };

    // Pass 1 simulation (inner rotation).
    std::vector<float> t_mid(x_in.size(), -999.0f);
    int inner_d_tile = 0;
    for (int cand : {128, 64, 32, 16}) {
      if (inner % cand == 0) {
        inner_d_tile = cand;
        break;
      }
    }
    const int inner_warp_t = (inner_d_tile >= 32) ? 2 : 4;
    const int inner_warp_n = (inner_d_tile >= 32) ? 2 : 1;
    const int mt_p1 = (32 / inner_warp_t) / 8;
    const int nt_p1 = (inner_d_tile / inner_warp_n) / 8;
    const int k_pairs = inner / 16;
    const int num_t_tiles_p1 = (tokens + 31) / 32;
    const int num_d_tiles_p1 = inner / inner_d_tile;

    for (int tg_d = 0; tg_d < num_d_tiles_p1; ++tg_d) {
      for (int r = 0; r < outer; ++r) {
        for (int tg_t = 0; tg_t < num_t_tiles_p1; ++tg_t) {
          std::vector<float> x_smem(2 * 32 * 24, 0.0f);
          const int t_base = tg_t * 32;
          const int row_slice = r * block_slices;
          std::vector<std::vector<std::vector<float>>> acc(
              4, std::vector<std::vector<float>>(mt_p1 * nt_p1,
                                                 std::vector<float>(64, 0.0f)));
          for (int kp = 0; kp < k_pairs; ++kp) {
            const int buf_off = (kp & 1) * 32 * 24;
            for (int sg = 0; sg < 4; ++sg) {
              for (int lane = 0; lane < 32; ++lane) {
                const int x_load = std::min(t_base + lane, tokens - 1);
                const int s_load = row_slice + kp * 4 + sg;
                for (int c = 0; c < 4; ++c) {
                  x_smem[buf_off + lane * 24 + sg * 4 + c] =
                      read_slice(x_in, x_load, s_load, c);
                }
              }
            }
            for (int sg = 0; sg < 4; ++sg) {
              const int wt = (inner_warp_n == 2) ? (sg >> 1) : sg;
              const int wn = (inner_warp_n == 2) ? (sg & 1) : 0;
              const int t_warp = wt * mt_p1 * 8;
              const int n_tile_base = tg_d * (inner_d_tile / 8) + wn * nt_p1;
              for (int ni = 0; ni < nt_p1; ++ni) {
                float b0[8][8] = {};
                float b1[8][8] = {};
                for (int lane = 0; lane < 32; ++lane) {
                  int sm = 0;
                  int sn = 0;
                  lane_coords(lane, sm, sn);
                  const size_t b_idx = (static_cast<size_t>(n_tile_base + ni) *
                                            b1_packed.shape.w +
                                        kp * 32 + lane) *
                                       4;
                  b0[sm][sn + 0] = b1_packed.data[b_idx + 0];
                  b0[sm][sn + 1] = b1_packed.data[b_idx + 1];
                  b1[sm][sn + 0] = b1_packed.data[b_idx + 2];
                  b1[sm][sn + 1] = b1_packed.data[b_idx + 3];
                }
                for (int mi = 0; mi < mt_p1; ++mi) {
                  float a0[8][8] = {};
                  float a1[8][8] = {};
                  for (int lane = 0; lane < 32; ++lane) {
                    int sm = 0;
                    int sn = 0;
                    lane_coords(lane, sm, sn);
                    const int off = buf_off + (t_warp + mi * 8 + sm) * 24 + sn;
                    a0[sm][sn + 0] = x_smem[off + 0];
                    a0[sm][sn + 1] = x_smem[off + 1];
                    a1[sm][sn + 0] = x_smem[off + 8];
                    a1[sm][sn + 1] = x_smem[off + 9];
                  }
                  float cmat[8][8];
                  for (int i = 0; i < 8; ++i) {
                    for (int j = 0; j < 8; ++j) {
                      cmat[i][j] = acc[sg][mi * nt_p1 + ni][i * 8 + j];
                    }
                  }
                  mma8x8(a0, b0, cmat);
                  mma8x8(a1, b1, cmat);
                  for (int i = 0; i < 8; ++i) {
                    for (int j = 0; j < 8; ++j) {
                      acc[sg][mi * nt_p1 + ni][i * 8 + j] = cmat[i][j];
                    }
                  }
                }
              }
            }
          }
          // Stage and write back Pass 1 output.
          for (int sg = 0; sg < 4; ++sg) {
            const int wt = (inner_warp_n == 2) ? (sg >> 1) : sg;
            const int wn = (inner_warp_n == 2) ? (sg & 1) : 0;
            const int t_warp = wt * mt_p1 * 8;
            const int n_tile_base = tg_d * (inner_d_tile / 8) + wn * nt_p1;
            const int out_slice_base = row_slice + n_tile_base * 2;
            const int out_off = sg * (mt_p1 * 8 * 24);
            for (int np = 0; np < nt_p1 / 2; ++np) {
              for (int mi = 0; mi < mt_p1; ++mi) {
                for (int lane = 0; lane < 32; ++lane) {
                  int sm = 0;
                  int sn = 0;
                  lane_coords(lane, sm, sn);
                  x_smem[out_off + (mi * 8 + sm) * 24 + sn + 0] =
                      acc[sg][mi * nt_p1 + 2 * np][sm * 8 + sn + 0];
                  x_smem[out_off + (mi * 8 + sm) * 24 + sn + 1] =
                      acc[sg][mi * nt_p1 + 2 * np][sm * 8 + sn + 1];
                  x_smem[out_off + (mi * 8 + sm) * 24 + 8 + sn + 0] =
                      acc[sg][mi * nt_p1 + 2 * np + 1][sm * 8 + sn + 0];
                  x_smem[out_off + (mi * 8 + sm) * 24 + 8 + sn + 1] =
                      acc[sg][mi * nt_p1 + 2 * np + 1][sm * 8 + sn + 1];
                }
              }
              const int rows = mt_p1 * 8;
              for (int t_l = 0; t_l < rows; ++t_l) {
                const int x_out = t_base + t_warp + t_l;
                if (x_out >= tokens) continue;
                for (int s_l = 0; s_l < 4; ++s_l) {
                  for (int c = 0; c < 4; ++c) {
                    write_slice(t_mid, x_out, out_slice_base + np * 4 + s_l, c,
                                x_smem[out_off + t_l * 24 + s_l * 4 + c]);
                  }
                }
              }
            }
          }
        }
      }
    }

    // Pass 2 simulation (outer rotation).
    std::vector<float> y_out(x_in.size(), -999.0f);
    const int outer_m_per_warp = (outer <= 32) ? 8 : 16;
    const int outer_m_tile = outer;
    const int outer_num_warps = outer_m_tile / outer_m_per_warp;
    const int mt_p2 = outer_m_per_warp / 8;
    const int j_pairs = outer / 16;
    const int num_t_tiles_p2 = (tokens + 15) / 16;
    const int rows_per_step = outer_num_warps * 2;
    const int load_steps = (16 + rows_per_step - 1) / rows_per_step;

    for (int s_col = 0; s_col < block_slices; ++s_col) {
      for (int tg_t = 0; tg_t < num_t_tiles_p2; ++tg_t) {
        const int smem_elems = std::max(2 * 16 * 72, outer_num_warps * 8 * 72);
        std::vector<float> t_smem(smem_elems, 0.0f);
        const int t_base = tg_t * 16;
        std::vector<std::vector<std::vector<float>>> acc(
            outer_num_warps, std::vector<std::vector<float>>(
                                 mt_p2 * 8, std::vector<float>(64, 0.0f)));
        for (int jp = 0; jp < j_pairs; ++jp) {
          const int buf_off = (jp & 1) * 16 * 72;
          for (int step = 0; step < load_steps; ++step) {
            for (int sg = 0; sg < outer_num_warps; ++sg) {
              for (int lane = 0; lane < 32; ++lane) {
                const int t_l = lane & 15;
                const int r_sub = lane >> 4;
                const int r_in_jp = step * rows_per_step + sg * 2 + r_sub;
                if (r_in_jp >= 16) continue;
                const int x_load = std::min(t_base + t_l, tokens - 1);
                const int s_load = (jp * 16 + r_in_jp) * block_slices + s_col;
                for (int c = 0; c < 4; ++c) {
                  t_smem[buf_off + r_in_jp * 72 + t_l * 4 + c] =
                      read_slice(t_mid, x_load, s_load, c);
                }
              }
            }
          }
          for (int sg = 0; sg < outer_num_warps; ++sg) {
            const int m_tile_base = sg * mt_p2;
            for (int mi = 0; mi < mt_p2; ++mi) {
              float a0[8][8] = {};
              float a1[8][8] = {};
              for (int lane = 0; lane < 32; ++lane) {
                int sm = 0;
                int sn = 0;
                lane_coords(lane, sm, sn);
                const size_t a_idx =
                    (static_cast<size_t>(m_tile_base + mi) * a2_packed.shape.w +
                     jp * 32 + lane) *
                    4;
                a0[sm][sn + 0] = a2_packed.data[a_idx + 0];
                a0[sm][sn + 1] = a2_packed.data[a_idx + 1];
                a1[sm][sn + 0] = a2_packed.data[a_idx + 2];
                a1[sm][sn + 1] = a2_packed.data[a_idx + 3];
              }
              for (int ni = 0; ni < 8; ++ni) {
                float b0[8][8] = {};
                float b1[8][8] = {};
                for (int lane = 0; lane < 32; ++lane) {
                  int sm = 0;
                  int sn = 0;
                  lane_coords(lane, sm, sn);
                  b0[sm][sn + 0] = t_smem[buf_off + sm * 72 + ni * 8 + sn + 0];
                  b0[sm][sn + 1] = t_smem[buf_off + sm * 72 + ni * 8 + sn + 1];
                  b1[sm][sn + 0] =
                      t_smem[buf_off + (8 + sm) * 72 + ni * 8 + sn + 0];
                  b1[sm][sn + 1] =
                      t_smem[buf_off + (8 + sm) * 72 + ni * 8 + sn + 1];
                }
                float cmat[8][8];
                for (int i = 0; i < 8; ++i) {
                  for (int j = 0; j < 8; ++j) {
                    cmat[i][j] = acc[sg][mi * 8 + ni][i * 8 + j];
                  }
                }
                mma8x8(a0, b0, cmat);
                mma8x8(a1, b1, cmat);
                for (int i = 0; i < 8; ++i) {
                  for (int j = 0; j < 8; ++j) {
                    acc[sg][mi * 8 + ni][i * 8 + j] = cmat[i][j];
                  }
                }
              }
            }
          }
        }
        // Stage and write back Pass 2 output.
        for (int sg = 0; sg < outer_num_warps; ++sg) {
          const int m_tile_base = sg * mt_p2;
          const int out_off = sg * 8 * 72;
          for (int mi = 0; mi < mt_p2; ++mi) {
            for (int ni = 0; ni < 8; ++ni) {
              for (int lane = 0; lane < 32; ++lane) {
                int sm = 0;
                int sn = 0;
                lane_coords(lane, sm, sn);
                t_smem[out_off + sm * 72 + ni * 8 + sn + 0] =
                    acc[sg][mi * 8 + ni][sm * 8 + sn + 0];
                t_smem[out_off + sm * 72 + ni * 8 + sn + 1] =
                    acc[sg][mi * 8 + ni][sm * 8 + sn + 1];
              }
            }
            const int out_row_base = (m_tile_base + mi) * 8;
            for (int r_l = 0; r_l < 8; ++r_l) {
              for (int t_l = 0; t_l < 16; ++t_l) {
                const int x_out = t_base + t_l;
                if (x_out >= tokens) continue;
                for (int c = 0; c < 4; ++c) {
                  write_slice(y_out, x_out,
                              (out_row_base + r_l) * block_slices + s_col, c,
                              t_smem[out_off + r_l * 72 + t_l * 4 + c]);
                }
              }
            }
          }
        }
      }
    }

    std::vector<float> expected =
        ReferenceOuter(ReferenceInner(x_in, tokens, outer, inner, iw), tokens,
                       outer, inner, ow);
    EXPECT_THAT(y_out,
                ::testing::Pointwise(
                    FloatNearWithRelativeTolerance(2e-2f, 2e-2f), expected))
        << "tokens=" << tokens << " " << inner << "x" << outer;
  }
}

TEST(KroneckerRotationAppleMmaTest,
     SelectsApple10NaxPrefillOnMetal4AndFallsBackCleanly) {
  const ::ml_drift::GpuInfo m5_m4 = MakeAppleMetalGpuInfo(
      "apple m5 max", ::ml_drift::MetalLanguageVersion::kMetal4_0);
  auto build_model = [&](const ::ml_drift::GpuInfo& gpu_info, const BHWC& shape,
                         int inner_size, int outer_size,
                         bool cc4_layout = false) {
    GpuModelBuilder builder(gpu_info, {}, CalculationsPrecision::kF16,
                            TensorStorageType::kBuffer);
    ::ml_drift::TensorDescriptor desc(
        ::ml_drift::DataType::kFloat16, TensorStorageType::kBuffer,
        shape.b > 1 ? ::ml_drift::Layout::kBHWC : ::ml_drift::Layout::kHWC,
        cc4_layout ? ::ml_drift::TensorDescriptor::PhysicalLayout1D::kDHWBCC4
                   : ::ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
    desc.SetBHWCShape(shape);
    auto src = builder.AddTensor(desc);
    std::vector<float> iw(static_cast<size_t>(inner_size) * inner_size, 0.1f);
    std::vector<float> ow(static_cast<size_t>(outer_size) * outer_size, 0.1f);
    auto dst = AddKroneckerRotation(&builder, src,
                                    MakeAttr(inner_size, outer_size, iw, ow));
    EXPECT_OK(dst);
    GpuModel model;
    if (dst.ok()) {
      EXPECT_OK(builder.GetGpuModel({src.id}, {dst->id}, &model));
    }
    return model;
  };

  // Apple10 + Metal 4.0 selects 2-pass NAX prefill on all Qwen4 prefill shapes.
  for (auto [tokens, inner, outer] :
       std::vector<std::tuple<int, int, int>>{{128, 64, 32},
                                              {128, 64, 64},
                                              {128, 128, 64},
                                              {1024, 64, 32},
                                              {1024, 64, 64},
                                              {1024, 128, 64},
                                              {1024, 32, 16},
                                              {8192, 32, 16}}) {
    GpuModel model =
        build_model(m5_m4, BHWC(1, 1, tokens, inner * outer), inner, outer);
    ASSERT_EQ(model.nodes.size(), 2u)
        << "tokens=" << tokens << " " << inner << "x" << outer;
    EXPECT_EQ(model.nodes[0].name,
              "kronecker_rotation_inner_apple_nax_prefill");
    EXPECT_EQ(model.nodes[1].name,
              "kronecker_rotation_outer_apple_nax_prefill");
    EXPECT_TRUE(absl::StrContains(model.nodes[0].gpu_operation->code_,
                                  "mpp::tensor_ops::matmul2d"));
    EXPECT_TRUE(absl::StrContains(model.nodes[1].gpu_operation->code_,
                                  "mpp::tensor_ops::matmul2d"));
  }

  // `has_bugs_with_mpp` falls back to coalesced Apple MMA prefill.
  {
    ::ml_drift::GpuInfo buggy = m5_m4;
    buggy.metal_info.has_bugs_with_mpp = true;
    GpuModel model = build_model(buggy, BHWC(1, 1, 1024, 128 * 64), 128, 64);
    ASSERT_EQ(model.nodes.size(), 2u);
    EXPECT_EQ(model.nodes[0].name,
              "kronecker_rotation_inner_apple_mma_prefill");
    EXPECT_EQ(model.nodes[1].name,
              "kronecker_rotation_outer_apple_mma_prefill");
  }
  // Apple9 (M4) with Metal 4.0 falls back to coalesced Apple MMA prefill.
  {
    const ::ml_drift::GpuInfo m4_metal4 = MakeAppleMetalGpuInfo(
        "apple m4 max", ::ml_drift::MetalLanguageVersion::kMetal4_0);
    GpuModel model =
        build_model(m4_metal4, BHWC(1, 1, 1024, 128 * 64), 128, 64);
    ASSERT_EQ(model.nodes.size(), 2u);
    EXPECT_EQ(model.nodes[0].name,
              "kronecker_rotation_inner_apple_mma_prefill");
    EXPECT_EQ(model.nodes[1].name,
              "kronecker_rotation_outer_apple_mma_prefill");
  }
  // Decode (W=1) and CC4 prefill stay on single-dispatch Apple MMA even on
  // Apple10 + Metal 4.0.
  {
    GpuModel decode = build_model(m5_m4, BHWC(1, 1, 1, 128 * 64), 128, 64);
    ASSERT_EQ(decode.nodes.size(), 1u);
    EXPECT_EQ(decode.nodes[0].name, "kronecker_rotation_apple_mma");
    GpuModel cc4 = build_model(m5_m4, BHWC(1, 1, 1024, 128 * 64), 128, 64,
                               /*cc4_layout=*/true);
    ASSERT_EQ(cc4.nodes.size(), 1u);
    EXPECT_EQ(cc4.nodes[0].name, "kronecker_rotation_apple_mma");
  }
  // Weight buffer exceeding `metal_info.buffer_max_size` is rejected by NAX
  // (instead of silently creating an oversized `BufferDescriptor` when
  // activations fit within `buffer_max_size`).
  {
    ::ml_drift::GpuInfo small_buf = m5_m4;
    small_buf.metal_info.buffer_max_size = 6ULL * 1024 * 1024;
    GpuModelBuilder builder(small_buf, {}, CalculationsPrecision::kF16,
                            TensorStorageType::kBuffer);
    ::ml_drift::TensorDescriptor desc(
        ::ml_drift::DataType::kFloat16, TensorStorageType::kBuffer,
        ::ml_drift::Layout::kHWC,
        ::ml_drift::TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
    desc.SetBHWCShape(BHWC(1, 1, 64, 2048 * 16));
    auto src = builder.AddTensor(desc);
    auto dst = AddKroneckerRotation(
        &builder, src,
        MakeConstantAttr(/*inner_size=*/2048, /*outer_size=*/16,
                         /*with_outer_stage=*/true));
    ASSERT_OK(dst);
    GpuModel model;
    absl::Status status = builder.GetGpuModel({src.id}, {dst->id}, &model);
    EXPECT_EQ(status.code(), absl::StatusCode::kResourceExhausted);
  }
  // Huge token counts whose NAX `GetGridSize().x` would overflow signed 32-bit
  // `int` fall back cleanly without selecting NAX prefill.
  for (int huge_w : {536870912, std::numeric_limits<int>::max()}) {
    GpuModel huge = build_model(m5_m4, BHWC(1, 1, huge_w, 128 * 64), 128, 64);
    ASSERT_FALSE(huge.nodes.empty());
    for (const auto& node : huge.nodes) {
      EXPECT_NE(node.name, "kronecker_rotation_inner_apple_nax_prefill");
      EXPECT_NE(node.name, "kronecker_rotation_outer_apple_nax_prefill");
    }
  }
}

TEST(KroneckerRotationAppleMmaTest, Apple10NaxPrefillNeedsItsExactWorkGroups) {
  const GpuInfo m5_m4 = MakeAppleMetalGpuInfo(
      "apple m5 max", ::ml_drift::MetalLanguageVersion::kMetal4_0);
  GpuModelBuilder builder(m5_m4, {}, CalculationsPrecision::kF16,
                          TensorStorageType::kBuffer);
  TensorDescriptor desc(DataType::kFloat16, TensorStorageType::kBuffer,
                        ::ml_drift::Layout::kHWC,
                        TensorDescriptor::PhysicalLayout1D::kDCHWBC4);
  desc.SetBHWCShape(BHWC(1, 1, 1024, 128 * 64));
  auto src = builder.AddTensor(desc);
  auto dst = AddKroneckerRotation(
      &builder, src,
      MakeConstantAttr(/*inner_size=*/128, /*outer_size=*/64,
                       /*with_outer_stage=*/true));
  ASSERT_OK(dst);
  GpuModel model;
  ASSERT_OK(builder.GetGpuModel({src.id}, {dst->id}, &model));
  ASSERT_EQ(model.nodes.size(), 2u);
  ASSERT_EQ(model.nodes[0].name, "kronecker_rotation_inner_apple_nax_prefill");
  ASSERT_EQ(model.nodes[1].name, "kronecker_rotation_outer_apple_nax_prefill");
  for (const auto& node : model.nodes) {
    ExpectOnlyFixedWorkGroupDispatch(m5_m4, node.gpu_operation.get());
  }
}

TEST(KroneckerRotationAppleMmaTest,
     Apple10NaxPrefillWeightsAndTilingSimulationMatchCpuReference) {
  const ::ml_drift::GpuInfo m5_m4 = MakeAppleMetalGpuInfo(
      "apple m5 max", ::ml_drift::MetalLanguageVersion::kMetal4_0);

  auto read_fp16_weights = [](const ::ml_drift::GPUOperation& op) {
    std::vector<float> out;
    const auto& objs = op.args_.GetObjects();
    const auto it = objs.find("weights");
    EXPECT_NE(it, objs.end());
    if (it == objs.end()) return out;
    const auto* buf =
        dynamic_cast<const ::ml_drift::BufferDescriptor*>(it->second.get());
    EXPECT_NE(buf, nullptr);
    if (buf == nullptr) return out;
    EXPECT_EQ(buf->element_type, ::ml_drift::DataType::kFloat16);
    EXPECT_EQ(buf->element_size, 1);
    const size_t n = buf->data.size() / sizeof(::ml_drift::half);
    out.resize(n);
    const auto* ptr =
        reinterpret_cast<const ::ml_drift::half*>(buf->data.data());
    for (size_t i = 0; i < n; ++i) {
      out[i] = static_cast<float>(ptr[i]);
    }
    return out;
  };

  for (auto [tokens, inner, outer] :
       std::vector<std::tuple<int, int, int>>{{67, 64, 32},
                                              {73, 128, 64},
                                              {65, 16, 128},
                                              {69, 64, 48},
                                              {1025, 32, 16}}) {
    const BHWC shape(1, 1, tokens, inner * outer);
    const int block_slices = inner / 4;
    const std::vector<float> iw =
        FillSin(static_cast<size_t>(inner) * inner, 0.25f, 0.37f);
    const std::vector<float> ow =
        FillSin(static_cast<size_t>(outer) * outer, 0.25f, 0.53f);

    GpuModelBuilder builder(m5_m4, {}, CalculationsPrecision::kF16,
                            TensorStorageType::kBuffer);
    auto src = builder.AddTensor(shape, ::ml_drift::DataType::kFloat16);
    ASSERT_OK_AND_ASSIGN(
        auto dst,
        AddKroneckerRotation(&builder, src, MakeAttr(inner, outer, iw, ow)));
    GpuModel model;
    ASSERT_OK(builder.GetGpuModel({src.id}, {dst.id}, &model));
    ASSERT_EQ(model.nodes.size(), 2u);
    ASSERT_EQ(model.nodes[0].name,
              "kronecker_rotation_inner_apple_nax_prefill");
    ASSERT_EQ(model.nodes[1].name,
              "kronecker_rotation_outer_apple_nax_prefill");

    const std::vector<float> b1 =
        read_fp16_weights(*model.nodes[0].gpu_operation);
    const std::vector<float> a2 =
        read_fp16_weights(*model.nodes[1].gpu_operation);
    ASSERT_EQ(b1.size(), static_cast<size_t>(inner) * inner);
    ASSERT_EQ(a2.size(), static_cast<size_t>(outer) * outer);

    const std::vector<float> x_in =
        FillSin(shape.DimensionsProduct(), 0.5f, 0.13f);
    auto read_slice = [&](const std::vector<float>& buf, int x, int s, int c) {
      return buf[static_cast<size_t>(x) * shape.c + s * 4 + c];
    };
    auto write_slice = [&](std::vector<float>& buf, int x, int s, int c,
                           float v) {
      buf[static_cast<size_t>(x) * shape.c + s * 4 + c] = v;
    };

    // Simulate Pass 1 NAX tiling and coalesced staging.
    int n_tile = 0;
    for (int cand : {128, 64, 32, 16}) {
      if (inner % cand == 0) {
        n_tile = cand;
        break;
      }
    }
    const int k_tile_p1 = (inner % 32 == 0) ? 32 : 16;
    const int m_tile_p1 =
        (n_tile == 128 || (tokens <= 128 && n_tile == 64)) ? 32 : 64;
    const int num_t_tiles_p1 = (tokens + m_tile_p1 - 1) / m_tile_p1;
    const int num_n_tiles_p1 = inner / n_tile;
    std::vector<float> t_mid(x_in.size(), -999.0f);

    for (int tg_n = 0; tg_n < num_n_tiles_p1; ++tg_n) {
      const int n_base = tg_n * n_tile;
      for (int r = 0; r < outer; ++r) {
        const int row_slice = r * block_slices;
        for (int tg_t = 0; tg_t < num_t_tiles_p1; ++tg_t) {
          const int t_base = tg_t * m_tile_p1;
          std::vector<float> c_tile(static_cast<size_t>(m_tile_p1) * n_tile,
                                    0.0f);
          for (int kp = 0; kp < inner / k_tile_p1; ++kp) {
            std::vector<float> a_loc(static_cast<size_t>(m_tile_p1) * k_tile_p1,
                                     0.0f);
            for (int t_sub = 0; t_sub < m_tile_p1; ++t_sub) {
              const int x_load = std::min(t_base + t_sub, tokens - 1);
              for (int ks = 0; ks < k_tile_p1 / 4; ++ks) {
                for (int c = 0; c < 4; ++c) {
                  a_loc[t_sub * k_tile_p1 + ks * 4 + c] = read_slice(
                      x_in, x_load, row_slice + kp * (k_tile_p1 / 4) + ks, c);
                }
              }
            }
            for (int m = 0; m < m_tile_p1; ++m) {
              for (int n = 0; n < n_tile; ++n) {
                float acc = c_tile[m * n_tile + n];
                for (int k = 0; k < k_tile_p1; ++k) {
                  acc += a_loc[m * k_tile_p1 + k] *
                         b1[(kp * k_tile_p1 + k) * inner + n_base + n];
                }
                c_tile[m * n_tile + n] = acc;
              }
            }
          }
          for (int t_sub = 0; t_sub < m_tile_p1; ++t_sub) {
            const int x_out = t_base + t_sub;
            if (x_out >= tokens) continue;
            for (int ns = 0; ns < n_tile / 4; ++ns) {
              for (int c = 0; c < 4; ++c) {
                write_slice(t_mid, x_out, row_slice + (n_base / 4) + ns, c,
                            c_tile[t_sub * n_tile + ns * 4 + c]);
              }
            }
          }
        }
      }
    }

    // Simulate Pass 2 NAX tiling and zero-transpose coalesced staging.
    int m_tile_p2 = 0;
    for (int cand : {64, 32, 16}) {
      if (outer % cand == 0) {
        m_tile_p2 = cand;
        break;
      }
    }
    const int k_tile_p2 = (outer % 32 == 0) ? 32 : 16;
    const int t_tile_p2 =
        (m_tile_p2 == 64 || (tokens <= 128 && m_tile_p2 == 32)) ? 16 : 32;
    const int n_tile_p2 = t_tile_p2 * 4;
    const int num_t_tiles_p2 = (tokens + t_tile_p2 - 1) / t_tile_p2;
    const int num_m_tiles_p2 = outer / m_tile_p2;
    std::vector<float> y_out(x_in.size(), -999.0f);

    for (int tg_m = 0; tg_m < num_m_tiles_p2; ++tg_m) {
      const int m_base = tg_m * m_tile_p2;
      for (int s_col = 0; s_col < block_slices; ++s_col) {
        for (int tg_t = 0; tg_t < num_t_tiles_p2; ++tg_t) {
          const int t_base = tg_t * t_tile_p2;
          std::vector<float> c_tile(static_cast<size_t>(m_tile_p2) * n_tile_p2,
                                    0.0f);
          for (int kp = 0; kp < outer / k_tile_p2; ++kp) {
            const int j_base = kp * k_tile_p2;
            std::vector<float> b_loc(static_cast<size_t>(k_tile_p2) * n_tile_p2,
                                     0.0f);
            for (int jj = 0; jj < k_tile_p2; ++jj) {
              for (int t_sub = 0; t_sub < t_tile_p2; ++t_sub) {
                const int x_load = std::min(t_base + t_sub, tokens - 1);
                for (int c = 0; c < 4; ++c) {
                  b_loc[jj * n_tile_p2 + t_sub * 4 + c] = read_slice(
                      t_mid, x_load, (j_base + jj) * block_slices + s_col, c);
                }
              }
            }
            for (int rr = 0; rr < m_tile_p2; ++rr) {
              for (int n = 0; n < n_tile_p2; ++n) {
                float acc = c_tile[rr * n_tile_p2 + n];
                for (int jj = 0; jj < k_tile_p2; ++jj) {
                  acc += a2[(m_base + rr) * outer + j_base + jj] *
                         b_loc[jj * n_tile_p2 + n];
                }
                c_tile[rr * n_tile_p2 + n] = acc;
              }
            }
          }
          for (int rr = 0; rr < m_tile_p2; ++rr) {
            for (int t_sub = 0; t_sub < t_tile_p2; ++t_sub) {
              const int x_out = t_base + t_sub;
              if (x_out >= tokens) continue;
              for (int c = 0; c < 4; ++c) {
                write_slice(y_out, x_out, (m_base + rr) * block_slices + s_col,
                            c, c_tile[rr * n_tile_p2 + t_sub * 4 + c]);
              }
            }
          }
        }
      }
    }

    std::vector<float> expected =
        ReferenceOuter(ReferenceInner(x_in, tokens, outer, inner, iw), tokens,
                       outer, inner, ow);
    EXPECT_THAT(y_out,
                ::testing::Pointwise(
                    FloatNearWithRelativeTolerance(2e-2f, 2e-2f), expected))
        << "tokens=" << tokens << " " << inner << "x" << outer;
  }
}

INSTANTIATE_TEST_SUITE_P(
    KroneckerRotationKernelTestSuite, KroneckerRotationKernelTest,
    Combine(
        ValuesIn({CalculationsPrecision::kF32, CalculationsPrecision::kF16}),
        ValuesIn({TensorStorageType::kBuffer, TensorStorageType::kTexture2D})),
    [](const TestParamInfo<KroneckerRotationKernelTest::ParamType>& info) {
      std::string name =
          absl::StrCat(::ml_drift::ToString(std::get<0>(info.param)), "_",
                       ::ml_drift::ToString(std::get<1>(info.param)));
      return absl::StrReplaceAll(name, {{":", ""}});
    });

}  // namespace
}  // namespace litert::ml_drift
