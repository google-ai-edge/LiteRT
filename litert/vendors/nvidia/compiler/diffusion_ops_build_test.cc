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

// Builds TensorRT-RTX plans for graphs of one tensor op or convolution of the
// diffusion partition policy (diffusion_tensor_ops.h,
// diffusion_conv_weights.h). Build only: no plan is loaded or run, so the test
// needs the TensorRT-RTX library and no GPU, and it shows that the builder
// accepts the layers and their types, not what they compute
// (diffusion_ops_gpu_test compares values on a device).
//
// Run the binary directly, with the library on the path:
//   LD_LIBRARY_PATH=<sdk>/lib diffusion_ops_build_test

#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/diffusion_ops_test_graphs.h"

namespace {

using ::litert::nvidia::diffusion_ops_test::DiffusionOpKind;
using ::litert::nvidia::diffusion_ops_test::DiffusionOpKindName;
using ::litert::nvidia::diffusion_ops_test::DiffusionOpReference;
using ::litert::nvidia::diffusion_ops_test::IsConvolution;
using ::litert::nvidia::diffusion_ops_test::kActivationModes;
using ::litert::nvidia::diffusion_ops_test::kActivations;
using ::litert::nvidia::diffusion_ops_test::kDiffusionOpKinds;
using ::litert::nvidia::diffusion_ops_test::kFp16Conv;
using ::litert::nvidia::diffusion_ops_test::kPolicy;
using ::litert::nvidia::diffusion_ops_test::Printable;
using ::litert::nvidia::diffusion_ops_test::RowConvolution;
using ::litert::nvidia::diffusion_ops_test::ScopedTestEnv;
using ::litert::nvidia::diffusion_ops_test::SingleOpGraph;
using ::testing::ElementsAre;

// The reference loops against values worked by hand.
TEST(DiffusionOpsBuildTest, RowConvolutionMatchesHandValues) {
  // Two channels over a row of three, one output channel, two taps.
  const std::vector<float> input = {1, 2, 3, 4, 5, 6};
  const std::vector<float> filter = {1, 10, 100, 1000};
  const std::vector<float> bias = {0.5f};
  // VALID: x = 0 reads elements 0 and 1, x = 1 elements 1 and 2.
  EXPECT_THAT(
      RowConvolution(input, /*width=*/3, /*in=*/2, filter, /*out=*/1,
                     /*kernel=*/2, bias, /*stride=*/1, /*dilation=*/1,
                     /*pad_before=*/0, /*out_width=*/2),
      ElementsAre(1 + 20 + 300 + 4000 + 0.5f, 3 + 40 + 500 + 6000 + 0.5f));
  // A dilation of 2 reads elements 0 and 2.
  EXPECT_THAT(RowConvolution(input, /*width=*/3, /*in=*/2, filter, /*out=*/1,
                             /*kernel=*/2, bias, /*stride=*/1, /*dilation=*/2,
                             /*pad_before=*/0, /*out_width=*/1),
              ElementsAre(1 + 20 + 500 + 6000 + 0.5f));
  // One element of padding before: x = 0 reads nothing and element 0.
  EXPECT_THAT(RowConvolution(input, /*width=*/3, /*in=*/2, filter, /*out=*/1,
                             /*kernel=*/2, bias, /*stride=*/2, /*dilation=*/1,
                             /*pad_before=*/1, /*out_width=*/2),
              ElementsAre(100 + 2000 + 0.5f, 3 + 40 + 500 + 6000 + 0.5f));
}

TEST(DiffusionOpsBuildTest, ReferencesHaveTheShapeOfTheOutput) {
  for (const DiffusionOpKind kind : kDiffusionOpKinds) {
    SCOPED_TRACE(DiffusionOpKindName(kind));
    SingleOpGraph graph(kind);
    const std::vector<float> input(graph.InputElements(), 1.0f);
    EXPECT_EQ(graph.Reference(input).size(), graph.OutputElements());
    EXPECT_EQ(DiffusionOpReference(kind, input).size(), graph.OutputElements());
  }
}

// Each op is taken and builds under the diffusion policy in every activation
// mode.
TEST(DiffusionOpsBuildTest, EveryOpBuildsInEveryActivationMode) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv conv_env(kFp16Conv, nullptr);
  for (const DiffusionOpKind kind : kDiffusionOpKinds) {
    SingleOpGraph graph(kind);
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE(std::string(DiffusionOpKindName(kind)) + ", activations " +
                   Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
  }
}

// The convolutions build with FLOAT16 kernels (the default) and with FLOAT32
// ones, to which a FLOAT16 filter is widened.
TEST(DiffusionOpsBuildTest, ConvolutionsBuildInBothKernelTypes) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activations(kActivations, nullptr);
  for (const DiffusionOpKind kind : kDiffusionOpKinds) {
    if (!IsConvolution(kind)) continue;
    SingleOpGraph graph(kind);
    for (const char* fp16_conv : {"0", "1"}) {
      SCOPED_TRACE(std::string(DiffusionOpKindName(kind)) + ", fp16 conv " +
                   fp16_conv);
      ScopedTestEnv conv_env(kFp16Conv, fp16_conv);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
  }
}

// Each op builds behind a convolution that holds its result as an FP16 island
// value and an NCHW twin: the op reads the NHWC FLOAT32 tensor that stands
// for.
TEST(DiffusionOpsBuildTest, EveryOpBuildsBehindAnFp16Convolution) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activations(kActivations, nullptr);
  ScopedTestEnv conv_env(kFp16Conv, nullptr);
  for (const DiffusionOpKind kind : kDiffusionOpKinds) {
    SCOPED_TRACE(DiffusionOpKindName(kind));
    SingleOpGraph graph(kind, /*behind_convolution=*/true);
    ASSERT_TRUE(graph.Supported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_FALSE(built->engine.empty());
  }
}

// No other policy takes the ops: not the default one, and not the one that
// takes every op the builder supports.
TEST(DiffusionOpsBuildTest, OtherPoliciesDeclineEveryOp) {
  for (const char* policy : {static_cast<const char*>(nullptr), "all"}) {
    ScopedTestEnv partition_policy(kPolicy, policy);
    for (const DiffusionOpKind kind : kDiffusionOpKinds) {
      SCOPED_TRACE(std::string(DiffusionOpKindName(kind)) + ", policy " +
                   Printable(policy));
      SingleOpGraph graph(kind);
      EXPECT_FALSE(graph.Supported());
    }
  }
}

}  // namespace
