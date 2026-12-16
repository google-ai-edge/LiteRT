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

// Builds TensorRT-RTX plans for single-op graphs of the shapes of a FLUX.2
// export, under the diffusion partition policy. Build only: no plan is
// loaded or run, so the test needs the TensorRT-RTX library and no GPU, and
// it shows that the builder accepts the layers and their types, not what
// they compute (flux_lowering_gpu_test compares values on a device).
//
// Run the binary directly, with the library on the path:
//   LD_LIBRARY_PATH=<sdk>/lib flux_lowering_build_test

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/flux_lowering_test_graphs.h"

namespace {

using ::litert::nvidia::EmbeddingTableKind;
using ::litert::nvidia::EmbeddingTableKindName;
using ::litert::nvidia::flux_test::BatchMatmulGraph;
using ::litert::nvidia::flux_test::BatchMatmulReference;
using ::litert::nvidia::flux_test::BlockWeightKind;
using ::litert::nvidia::flux_test::BlockWeightKindName;
using ::litert::nvidia::flux_test::BlockwiseCase;
using ::litert::nvidia::flux_test::BlockwiseFullyConnectedGraph;
using ::litert::nvidia::flux_test::BlockwiseFullyConnectedReference;
using ::litert::nvidia::flux_test::ClampedLogGraph;
using ::litert::nvidia::flux_test::ConvolutionGraph;
using ::litert::nvidia::flux_test::ConvolutionReference;
using ::litert::nvidia::flux_test::ConvRankFiveBroadcastGraph;
using ::litert::nvidia::flux_test::DecoderAttentionGraph;
using ::litert::nvidia::flux_test::DecoderAttentionOptions;
using ::litert::nvidia::flux_test::DirectFp8FcCase;
using ::litert::nvidia::flux_test::DirectFp8FullyConnectedGraph;
using ::litert::nvidia::flux_test::DirectFp8FullyConnectedReference;
using ::litert::nvidia::flux_test::EmbeddingLookupGraph;
using ::litert::nvidia::flux_test::EmbeddingLookupReference;
using ::litert::nvidia::flux_test::EmbeddingLookupVariant;
using ::litert::nvidia::flux_test::ExpandScaledRows;
using ::litert::nvidia::flux_test::Float16DequantizeFullyConnectedGraph;
using ::litert::nvidia::flux_test::Float16DequantizeNonFcGraph;
using ::litert::nvidia::flux_test::Float16FcCase;
using ::litert::nvidia::flux_test::Float16FullyConnectedReference;
using ::litert::nvidia::flux_test::Fp16Bits;
using ::litert::nvidia::flux_test::Fp8QdqFullyConnectedGraph;
using ::litert::nvidia::flux_test::Int8PerChannelFullyConnectedGraph;
using ::litert::nvidia::flux_test::kActivationModes;
using ::litert::nvidia::flux_test::kActivations;
using ::litert::nvidia::flux_test::kBlockwiseCases;
using ::litert::nvidia::flux_test::kDirectFp8FcCases;
using ::litert::nvidia::flux_test::kFloat16FcCases;
using ::litert::nvidia::flux_test::kFoldInt8Weights;
using ::litert::nvidia::flux_test::kFp16Attention;
using ::litert::nvidia::flux_test::kFp16Conv;
using ::litert::nvidia::flux_test::kFp16Islands;
using ::litert::nvidia::flux_test::kFp16RuntimeFc;
using ::litert::nvidia::flux_test::kFp8DynamicInputs;
using ::litert::nvidia::flux_test::kFp8Qdq;
using ::litert::nvidia::flux_test::kFp8QdqShared;
using ::litert::nvidia::flux_test::kGemmShift;
using ::litert::nvidia::flux_test::kGemmType;
using ::litert::nvidia::flux_test::kGroupNorm;
using ::litert::nvidia::flux_test::kHalfScores;
using ::litert::nvidia::flux_test::kHybridInputs;
using ::litert::nvidia::flux_test::kInt8Products;
using ::litert::nvidia::flux_test::kNarrowProducts;
using ::litert::nvidia::flux_test::kNchwTwins;
using ::litert::nvidia::flux_test::kPolicy;
using ::litert::nvidia::flux_test::kResizeCases;
using ::litert::nvidia::flux_test::kSquaredDifferenceCases;
using ::litert::nvidia::flux_test::LayoutAliasGraph;
using ::litert::nvidia::flux_test::MaskedAttentionGraph;
using ::litert::nvidia::flux_test::MaskedAttentionOptions;
using ::litert::nvidia::flux_test::NearestResizeGraph;
using ::litert::nvidia::flux_test::NearestResizeReference;
using ::litert::nvidia::flux_test::OneHotTableForm;
using ::litert::nvidia::flux_test::OneHotTableFormName;
using ::litert::nvidia::flux_test::OneHotTableLookupGraph;
using ::litert::nvidia::flux_test::PlanFingerprint;
using ::litert::nvidia::flux_test::Printable;
using ::litert::nvidia::flux_test::ResizeCase;
using ::litert::nvidia::flux_test::ResnetBlockGraph;
using ::litert::nvidia::flux_test::ResnetBlockOptions;
using ::litert::nvidia::flux_test::ScopedTestEnv;
using ::litert::nvidia::flux_test::SharedDirectFp8ProductsGraph;
using ::litert::nvidia::flux_test::SharedFp8QdqProductsGraph;
using ::litert::nvidia::flux_test::SingleStreamBlockGraph;
using ::litert::nvidia::flux_test::SingleStreamBlockShape;
using ::litert::nvidia::flux_test::SingleStreamBlockWeights;
using ::litert::nvidia::flux_test::SquaredDifferenceCase;
using ::litert::nvidia::flux_test::SquaredDifferenceGraph;
using ::litert::nvidia::flux_test::SquaredDifferenceReference;
using ::litert::nvidia::flux_test::TfLiteNearestSourceIndex;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

// Packs signed INT4 values two per byte, low nibble first.
std::vector<uint8_t> PackInt4(const std::vector<int8_t>& values) {
  std::vector<uint8_t> packed((values.size() + 1) / 2, 0);
  for (size_t i = 0; i < values.size(); ++i) {
    const uint8_t nibble = static_cast<uint8_t>(values[i]) & 0x0Fu;
    packed[i / 2] |= (i % 2 == 0) ? nibble : static_cast<uint8_t>(nibble << 4);
  }
  return packed;
}

// Sanity-checks the scalar reference loops shared with flux_lowering_gpu_test
// against values worked out by hand.
TEST(FluxLoweringBuildTest, ReferenceFunctionsMatchHandValues) {
  // Blockwise INT4 FC: 2 rows, 4 cols, block 2.
  // row 0: [1, 2, -8, -1] * scales [0.5, 0.25] dot [1, 2, 3, 4] = 2.5 - 7 =
  // -4.5 row 1: [3, 0,  7, -4] * scales [1.0, 2.0]  dot [1, 2, 3, 4] = 3 + 10 =
  // 13
  const std::vector<uint8_t> packed = PackInt4({1, 2, -8, -1, 3, 0, 7, -4});
  const std::vector<uint16_t> scales = {Fp16Bits(0.5f), Fp16Bits(0.25f),
                                        Fp16Bits(1.0f), Fp16Bits(2.0f)};
  const std::vector<float> fc_in = {1.0f, 2.0f, 3.0f, 4.0f};
  EXPECT_THAT(BlockwiseFullyConnectedReference(fc_in, /*tokens=*/1, /*rows=*/2,
                                               /*columns=*/4, /*block=*/2,
                                               packed, scales),
              ElementsAre(-4.5f, 13.0f));
  const std::vector<float> fc_bias = {0.25f, -0.5f};
  EXPECT_THAT(BlockwiseFullyConnectedReference(fc_in, /*tokens=*/1, /*rows=*/2,
                                               /*columns=*/4, /*block=*/2,
                                               packed, scales, &fc_bias),
              ElementsAre(-4.25f, 12.5f));

  // Scaled-row factoring matches the full reference row for row.
  BlockwiseFullyConnectedGraph small_fc(/*tokens=*/16, /*rows=*/8,
                                        /*columns=*/16, /*block=*/8,
                                        /*with_bias=*/true);
  std::vector<float> base_rows(4 * 16);
  for (size_t i = 0; i < base_rows.size(); ++i) {
    base_rows[i] = 0.25f * static_cast<float>(static_cast<int>(i % 9) - 4);
  }
  const std::vector<float> full_input =
      ExpandScaledRows(base_rows, /*base_rows=*/4, /*tokens=*/16,
                       /*columns=*/16);
  const std::vector<float> direct = small_fc.Reference(full_input);
  const std::vector<float> factored =
      small_fc.ReferenceFromBaseRows(base_rows, /*base_rows=*/4);
  ASSERT_EQ(direct.size(), factored.size());
  for (size_t i = 0; i < direct.size(); ++i) {
    EXPECT_NEAR(factored[i], direct[i], 1e-6f) << "index=" << i;
  }

  // 3x3 SAME stride-1 conv: 2x2 input [[1,2],[3,4]], filter 1..9, bias 0.5.
  const std::vector<float> conv_in = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> conv_filter = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
                                          6.0f, 7.0f, 8.0f, 9.0f};
  const std::vector<float> conv_bias = {0.5f};
  EXPECT_THAT(ConvolutionReference(conv_in, /*size=*/2, /*in_channels=*/1,
                                   /*out_channels=*/1, conv_filter, conv_bias),
              ElementsAre(77.5f, 67.5f, 47.5f, 37.5f));

  // SQUARED_DIFFERENCE: [1, 2, 3] minus [1, 2, 1].
  EXPECT_THAT(
      SquaredDifferenceReference({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f},
                                 {2.0f, 5.0f}, /*tokens=*/2, /*channels=*/3),
      ElementsAre(1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f));

  // RESIZE_NEAREST_NEIGHBOR 3 -> 5 under the three option pairs.
  auto indices = [](bool align_corners, bool half_pixel_centers) {
    std::vector<int32_t> out;
    for (int32_t i = 0; i < 5; ++i) {
      out.push_back(TfLiteNearestSourceIndex(
          i, /*in_size=*/3, /*out_size=*/5, align_corners, half_pixel_centers));
    }
    return out;
  };
  EXPECT_THAT(indices(false, false), ElementsAre(0, 0, 1, 1, 2));
  EXPECT_THAT(indices(false, true), ElementsAre(0, 0, 1, 2, 2));
  EXPECT_THAT(indices(true, false), ElementsAre(0, 1, 1, 2, 2));
  EXPECT_THAT(
      NearestResizeReference({10.0f, 20.0f, 30.0f}, /*in_h=*/1, /*in_w=*/3,
                             /*channels=*/1, /*out_h=*/1, /*out_w=*/5,
                             /*align_corners=*/false,
                             /*half_pixel_centers=*/true),
      ElementsAre(10.0f, 10.0f, 20.0f, 30.0f, 30.0f));

  // Dense FLOAT16 FC: W = [[0.5, -1.0], [2.0, 0.25]], x = [4.0, 2.0] ->
  // [0, 8.5]
  const std::vector<uint16_t> fp16_w = {Fp16Bits(0.5f), Fp16Bits(-1.0f),
                                        Fp16Bits(2.0f), Fp16Bits(0.25f)};
  const std::vector<float> fp16_x = {4.0f, 2.0f};
  const std::vector<float> fp16_bias = {1.5f, -0.5f};
  EXPECT_THAT(Float16FullyConnectedReference(fp16_x, /*tokens=*/1, /*rows=*/2,
                                             /*columns=*/2, fp16_w),
              ElementsAre(0.0f, 8.5f));
  EXPECT_THAT(Float16FullyConnectedReference(fp16_x, /*tokens=*/1, /*rows=*/2,
                                             /*columns=*/2, fp16_w, &fp16_bias),
              ElementsAre(1.5f, 8.0f));

  // Direct FP8 FC: E4M3FN 0x38=1.0, 0xC0=-2.0, 0x40=2.0, 0xB8=-1.0.
  // row 0: [1.0, -2.0] dot [3.0, 1.0] = 1.0; row 1: [2.0, -1.0] dot = 5.0.
  const std::vector<uint8_t> fp8_w = {0x38, 0xC0, 0x40, 0xB8};
  const std::vector<float> fp8_x = {3.0f, 1.0f};
  EXPECT_THAT(DirectFp8FullyConnectedReference(fp8_x, /*tokens=*/1, /*rows=*/2,
                                               /*columns=*/2, fp8_w, {0.5f}),
              ElementsAre(0.5f, 2.5f));
  const std::vector<float> fp8_bias = {0.25f, -0.5f};
  EXPECT_THAT(DirectFp8FullyConnectedReference(fp8_x, /*tokens=*/1, /*rows=*/2,
                                               /*columns=*/2, fp8_w,
                                               {0.5f, 2.0f}, &fp8_bias),
              ElementsAre(0.75f, 9.5f));

  // BatchMatmul: [[1, 2], [3, 4]] x [[5, 6], [7, 8]] = [[19, 22], [43, 50]];
  // adj_y: [[1, 2], [3, 4]] x [[5, 7], [6, 8]] = [[17, 23], [39, 53]].
  EXPECT_THAT(BatchMatmulReference({1, 2, 3, 4}, {5, 6, 7, 8}, /*heads=*/1,
                                   /*m=*/2, /*k=*/2, /*n=*/2),
              ElementsAre(19.0f, 22.0f, 43.0f, 50.0f));
  EXPECT_THAT(BatchMatmulReference({1, 2, 3, 4}, {5, 6, 7, 8}, /*heads=*/1,
                                   /*m=*/2, /*k=*/2, /*n=*/2, /*adj_x=*/false,
                                   /*adj_y=*/true),
              ElementsAre(17.0f, 23.0f, 39.0f, 53.0f));

  // EMBEDDING_LOOKUP in [[1, 2], [3, 4], [-128, 127]]: rows 2, 0 and 1 with
  // the scales 2, 0.5 and 0.25 of those rows, and rows of zeros for the ids 3
  // and -1.
  const std::vector<float> lookup_values = {1.0f, 2.0f,    3.0f,
                                            4.0f, -128.0f, 127.0f};
  EXPECT_THAT(EmbeddingLookupReference({2, 0, 3, -1, 1}, /*rows=*/3,
                                       /*columns=*/2, lookup_values,
                                       {0.5f, 0.25f, 2.0f}),
              ElementsAre(-256.0f, 254.0f, 0.5f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                          0.75f, 1.0f));
  // One scale for the table, and none.
  EXPECT_THAT(EmbeddingLookupReference({1, 1, 2}, /*rows=*/3, /*columns=*/2,
                                       lookup_values, {0.5f}),
              ElementsAre(1.5f, 2.0f, 1.5f, 2.0f, -64.0f, 63.5f));
  EXPECT_THAT(EmbeddingLookupReference({2, 3, 0}, /*rows=*/3, /*columns=*/2,
                                       lookup_values, {}),
              ElementsAre(-128.0f, 127.0f, 0.0f, 0.0f, 1.0f, 2.0f));
}

// SQUARED_DIFFERENCE at the transformer shapes builds under the diffusion
// policy in every activation mode, and is declined outside it.
TEST(FluxLoweringBuildTest, SquaredDifferenceBuilds) {
  for (const SquaredDifferenceCase& c : kSquaredDifferenceCases) {
    SquaredDifferenceGraph graph(c.tokens, c.channels);
    for (const char* policy :
         {static_cast<const char*>(nullptr), "all", "gemma4", "qwen3_5"}) {
      SCOPED_TRACE(std::string(c.name) + ", policy " + Printable(policy));
      ScopedTestEnv partition_policy(kPolicy, policy);
      EXPECT_FALSE(graph.Supported());
    }
    ScopedTestEnv policy(kPolicy, "diffusion");
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE(std::string(c.name) + ", activations " +
                   Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
  }
}

// RESIZE_NEAREST_NEIGHBOR at the image decoder shapes and at odd sizes with
// every supported option mapping builds under the diffusion policy, and is
// declined outside it or when both options are set.
TEST(FluxLoweringBuildTest, ResizeNearestNeighborBuilds) {
  for (const ResizeCase& c : kResizeCases) {
    NearestResizeGraph graph(c.in_h, c.in_w, c.channels, c.out_h, c.out_w,
                             c.align_corners, c.half_pixel_centers);
    for (const char* policy :
         {static_cast<const char*>(nullptr), "all", "gemma4", "qwen3_5"}) {
      SCOPED_TRACE(std::string(c.name) + ", policy " + Printable(policy));
      ScopedTestEnv partition_policy(kPolicy, policy);
      EXPECT_FALSE(graph.Supported());
    }
    ScopedTestEnv policy(kPolicy, "diffusion");
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE(std::string(c.name) + ", activations " +
                   Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
  }

  ScopedTestEnv policy(kPolicy, "diffusion");
  struct OptionPair {
    const char* name;
    bool align_corners;
    bool half_pixel_centers;
  };
  for (const OptionPair& opt : {OptionPair{"neither", false, false},
                                OptionPair{"half_pixel", false, true},
                                OptionPair{"align_corners", true, false}}) {
    for (const char* activations : {static_cast<const char*>(nullptr), "0"}) {
      SCOPED_TRACE(std::string("5x3->7x5 ") + opt.name + ", activations " +
                   Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      NearestResizeGraph odd(/*in_h=*/5, /*in_w=*/3, /*channels=*/4,
                             /*out_h=*/7, /*out_w=*/5, opt.align_corners,
                             opt.half_pixel_centers);
      ASSERT_TRUE(odd.Supported());
      auto built = odd.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
  }

  NearestResizeGraph both(/*in_h=*/5, /*in_w=*/3, /*channels=*/4,
                          /*out_h=*/7, /*out_w=*/5, /*align_corners=*/true,
                          /*half_pixel_centers=*/true);
  EXPECT_FALSE(both.Supported());
}

// Blockwise INT4 products build as TensorRT layers in every activation mode
// and for every product type: a type that does not match between the cast
// activation, the dequantized weights and the cast result fails the build.
TEST(FluxLoweringBuildTest, BlockwiseInt4FullyConnectedBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  for (const BlockwiseCase& c : kBlockwiseCases) {
    BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
    for (const char* activations : kActivationModes) {
      for (const char* gemm_type :
           {static_cast<const char*>(nullptr), "fp16", "bf16"}) {
        SCOPED_TRACE(std::string(c.name) + ", activations " +
                     Printable(activations) + ", product type " +
                     Printable(gemm_type));
        ScopedTestEnv activation_mode(kActivations, activations);
        ScopedTestEnv product_type(kGemmType, gemm_type);
        ASSERT_TRUE(graph.Supported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_FALSE(built->engine.empty());
      }
    }
  }
}

TEST(FluxLoweringBuildTest, BlockwiseInt4FullyConnectedWithBiasBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  BlockwiseFullyConnectedGraph graph(/*tokens=*/256, /*rows=*/1024,
                                     /*columns=*/2560, /*block=*/128,
                                     /*with_bias=*/true);
  for (const char* activations : kActivationModes) {
    for (const char* gemm_type : {"fp16", "bf16"}) {
      SCOPED_TRACE("activations " + Printable(activations) + ", product type " +
                   Printable(gemm_type));
      ScopedTestEnv activation_mode(kActivations, activations);
      ScopedTestEnv product_type(kGemmType, gemm_type);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    }
  }
}

// Under the diffusion policy unset activations are FP32, where every other
// policy runs BF16. Seen here through the size of a plan, the only thing a
// build shows of it: TensorRT stores the FP32 filter of a convolution in four
// bytes a weight with FP32 activations and in two with 16-bit ones.
TEST(FluxLoweringBuildTest, UnsetActivationsAreFloat32UnderDiffusion) {
  ScopedTestEnv conv_env(kFp16Conv, "0");
  ConvolutionGraph graph(/*size=*/32, /*in_channels=*/32, /*out_channels=*/512);
  const int64_t filter_bytes = 512 * 9 * 32 * sizeof(float);
  const auto plan_bytes = [&](const char* policy, const char* activations) {
    ScopedTestEnv partition_policy(kPolicy, policy);
    ScopedTestEnv activation_mode(kActivations, activations);
    auto built = graph.Build();
    EXPECT_TRUE(built.HasValue());
    return built.HasValue() ? static_cast<int64_t>(built->engine.size()) : 0;
  };
  const int64_t fp32 = plan_bytes("diffusion", "0");
  const int64_t bf16 = plan_bytes("diffusion", "bf16");
  // The two explicit modes differ by about half the filter.
  ASSERT_GT(fp32, bf16 + filter_bytes / 4);
  // Unset is the FP32 plan under diffusion and the BF16 plan otherwise.
  EXPECT_LT(std::abs(plan_bytes("diffusion", nullptr) - fp32),
            filter_bytes / 8);
  EXPECT_LT(std::abs(plan_bytes("all", nullptr) - bf16), filter_bytes / 8);
  EXPECT_LT(std::abs(plan_bytes(nullptr, nullptr) - bf16), filter_bytes / 8);
  // An explicit value keeps its meaning under diffusion.
  EXPECT_LT(std::abs(plan_bytes("all", "0") - fp32), filter_bytes / 8);
}

// Power-of-two pre/post shift for FP16 products with FP32 activations: k = 0,
// default (4), 8, and an out-of-range value (warns and falls back to default)
// all build on block-32 and block-128 FCs; BF16 ignores k.
TEST(FluxLoweringBuildTest, DiffusionGemmShiftBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activation_mode(kActivations, nullptr);
  // One block-128 shape (text encoder) and one block-32 shape (transformer).
  for (const BlockwiseCase& c : {kBlockwiseCases[0], kBlockwiseCases[2]}) {
    BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
    {
      ScopedTestEnv gemm_type(kGemmType, "fp16");
      for (const char* shift :
           {"0", static_cast<const char*>(nullptr), "8", "9"}) {
        SCOPED_TRACE(std::string(c.name) + " fp16 shift=" + Printable(shift));
        ScopedTestEnv shift_env(kGemmShift, shift);
        ASSERT_TRUE(graph.Supported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_FALSE(built->engine.empty());
      }
    }
    // BF16 ignores shift: k = 0 and k = 8 build identical networks.
    {
      ScopedTestEnv gemm_type(kGemmType, "bf16");
      std::vector<uint8_t> plan_0;
      std::vector<uint8_t> plan_8;
      {
        ScopedTestEnv shift_env(kGemmShift, "0");
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        plan_0 = std::move(built->engine);
      }
      {
        ScopedTestEnv shift_env(kGemmShift, "8");
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        plan_8 = std::move(built->engine);
      }
      EXPECT_EQ(plan_0, plan_8);
    }
  }
}

// A value of the product-type variable that is no type is ignored.
TEST(FluxLoweringBuildTest, UnknownProductTypeBuildsWithTheDefault) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activation_mode(kActivations, "0");
  ScopedTestEnv product_type(kGemmType, "fp64");
  BlockwiseFullyConnectedGraph graph(/*tokens=*/256, /*rows=*/1024,
                                     /*columns=*/2560, /*block=*/128);
  ASSERT_TRUE(graph.Supported());
  auto built = graph.Build();
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
}

// Diagnostic LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_TYPE=fp32 builds packed
// blockwise INT4 (block 32 and 128) without constant-folding weights to FP32,
// and ignores shift (shift=0 and shift=8 are byte-identical).
TEST(FluxLoweringBuildTest, DiagnosticFp32GemmTypeBuildsPackedAndIgnoresShift) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv gemm_env(kGemmType, "fp32");
  for (const BlockwiseCase& c : {kBlockwiseCases[0], kBlockwiseCases[2]}) {
    SCOPED_TRACE(c.name);
    BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
    const size_t fp32_weight_bytes =
        static_cast<size_t>(c.rows) * c.columns * sizeof(float);
    std::vector<uint8_t> plan_0;
    {
      ScopedTestEnv shift_env(kGemmShift, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_0 = std::move(built->engine);
    }
    std::vector<uint8_t> plan_8;
    {
      ScopedTestEnv shift_env(kGemmShift, "8");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_8 = std::move(built->engine);
    }
    EXPECT_EQ(plan_0, plan_8);
    // Must stay packed (far below dense FP32 O*K*4 bytes).
    EXPECT_LT(plan_0.size(), fp32_weight_bytes / 2)
        << "plan_bytes=" << plan_0.size()
        << " fp32_weight_bytes=" << fp32_weight_bytes;
    std::printf("FLUX_FP32_GEMM_PLAN_BYTES case=\"%s\" plan_bytes=%zu "
                "fp32_weight_bytes=%zu\n",
                c.name, plan_0.size(), fp32_weight_bytes);
    std::fflush(stdout);
  }
}

// Blocks of 128 have no lowering under any other policy; blocks of 32 keep
// the answer of the CUDA path, which FP32 activations turn off.
TEST(FluxLoweringBuildTest, BlockwiseInt4IsNativeUnderDiffusionOnly) {
  ScopedTestEnv activation_mode(kActivations, "0");
  for (const char* policy :
       {static_cast<const char*>(nullptr), "all", "gemma4", "qwen3_5"}) {
    SCOPED_TRACE("policy " + Printable(policy));
    ScopedTestEnv partition_policy(kPolicy, policy);
    for (const BlockwiseCase& c : kBlockwiseCases) {
      SCOPED_TRACE(c.name);
      BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
      EXPECT_FALSE(graph.Supported());
    }
  }
  // One graph through a change of policy and back: the policy of the moment
  // decides.
  ScopedTestEnv no_policy(kPolicy, nullptr);
  const BlockwiseCase& c = kBlockwiseCases[0];
  BlockwiseFullyConnectedGraph graph(c.tokens, c.rows, c.columns, c.block);
  EXPECT_FALSE(graph.Supported());
  {
    ScopedTestEnv partition_policy(kPolicy, "diffusion");
    EXPECT_TRUE(graph.Supported());
    for (const BlockwiseCase& other : kBlockwiseCases) {
      SCOPED_TRACE(other.name);
      BlockwiseFullyConnectedGraph other_graph(other.tokens, other.rows,
                                               other.columns, other.block);
      EXPECT_TRUE(other_graph.Supported());
    }
  }
  EXPECT_FALSE(graph.Supported());
}

// Scales that cannot scale a dequantize are declined.
TEST(FluxLoweringBuildTest, BlockwiseInt4WithZeroScalesIsDeclined) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activation_mode(kActivations, "0");
  BlockwiseFullyConnectedGraph graph(/*tokens=*/256, /*rows=*/1024,
                                     /*columns=*/2560, /*block=*/128,
                                     /*with_bias=*/false, /*scale=*/0.0f);
  EXPECT_FALSE(graph.Supported());
}

// A convolution computes in the type of its filter, whatever the type of the
// activations: the 3x3 convolution of 32 to 512 channels that opens the image
// decoder, with its FP32 filter, in every activation mode. With 16-bit
// activations TensorRT used to reject the layer (BF16 or FP16 input, FP32
// filter).
TEST(FluxLoweringBuildTest, ConvolutionBuildsInEveryActivationMode) {
  ConvolutionGraph graph(/*size=*/32, /*in_channels=*/32, /*out_channels=*/512);
  for (const char* policy : {"diffusion", "all"}) {
    ScopedTestEnv partition_policy(kPolicy, policy);
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE(std::string("policy ") + policy + ", activations " +
                   Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      ASSERT_TRUE(graph.ConvolutionSupported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
  }
}

// The result of the convolution returns to the type of the activations: a
// fully connected op over it builds in every mode. (Before the convolution
// took its input in the filter's type, this graph was the one whose rejected
// convolution left the fully connected op without an input shape.)
TEST(FluxLoweringBuildTest, FullyConnectedBehindAConvolutionBuilds) {
  ScopedTestEnv policy(kPolicy, "all");
  ConvolutionGraph graph(/*size=*/32, /*in_channels=*/32, /*out_channels=*/512,
                         /*fully_connected_units=*/64);
  for (const char* activations : kActivationModes) {
    SCOPED_TRACE("activations " + Printable(activations));
    ScopedTestEnv activation_mode(kActivations, activations);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  }
}

// AC C7 (N9): DEQUANTIZE(FLOAT16 const -> FLOAT32) feeding FULLY_CONNECTED is
// accepted under diffusion only, and folds so no FP32 copy of the weights
// reaches the plan (plan bytes < 1.25 * O * K * 2).
TEST(FluxLoweringBuildTest, Float16DequantizeFullyConnectedBuilds) {
  // Policy gating + C9 (unset -> diffusion -> unset on one graph).
  {
    Float16DequantizeFullyConnectedGraph small(/*tokens=*/16, /*rows=*/64,
                                               /*columns=*/32);
    for (const char* policy :
         {static_cast<const char*>(nullptr), "all", "gemma4", "qwen3_5"}) {
      SCOPED_TRACE("policy " + Printable(policy));
      ScopedTestEnv partition_policy(kPolicy, policy);
      EXPECT_FALSE(small.DequantizeSupported());
    }
    ScopedTestEnv unset_policy(kPolicy, nullptr);
    EXPECT_FALSE(small.DequantizeSupported());
    {
      ScopedTestEnv diff(kPolicy, "diffusion");
      EXPECT_TRUE(small.DequantizeSupported());
      EXPECT_TRUE(small.FullyConnectedSupported());
    }
    EXPECT_FALSE(small.DequantizeSupported());
  }

  ScopedTestEnv policy(kPolicy, "diffusion");
  for (const Float16FcCase& c : kFloat16FcCases) {
    Float16DequantizeFullyConnectedGraph graph(c.tokens, c.rows, c.columns);
    const size_t fp16_weight_bytes =
        static_cast<size_t>(c.rows) * c.columns * sizeof(uint16_t);
    const size_t max_plan_bytes = fp16_weight_bytes + fp16_weight_bytes / 4;
    for (const char* gemm_type :
         {static_cast<const char*>(nullptr), "fp16", "bf16"}) {
      for (const char* activations :
           {static_cast<const char*>(nullptr), "0", "bf16"}) {
        SCOPED_TRACE(std::string(c.name) + " gemm=" + Printable(gemm_type) +
                     " act=" + Printable(activations));
        ScopedTestEnv gemm_env(kGemmType, gemm_type);
        ScopedTestEnv act_env(kActivations, activations);
        ASSERT_TRUE(graph.DequantizeSupported());
        ASSERT_TRUE(graph.FullyConnectedSupported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_FALSE(built->engine.empty());
        EXPECT_LT(built->engine.size(), max_plan_bytes)
            << "plan_bytes=" << built->engine.size()
            << " limit=" << max_plan_bytes
            << " (FP32 copy would be >= " << (fp16_weight_bytes * 2) << ")";
      }
    }
  }

  // With bias and shift=0 / default.
  Float16DequantizeFullyConnectedGraph biased(/*tokens=*/64, /*rows=*/512,
                                              /*columns=*/256,
                                              /*with_bias=*/true);
  for (const char* shift : {static_cast<const char*>(nullptr), "0"}) {
    ScopedTestEnv shift_env(kGemmShift, shift);
    ScopedTestEnv act_env(kActivations, nullptr);
    auto built = biased.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  }
}

// Non-FC consumer (ADD), mixed FC+ADD consumer, and standalone DEQUANTIZE
// output all widen lazily and build across every activation mode.
TEST(FluxLoweringBuildTest, Float16DequantizeNonFcAndStandaloneBuild) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  Float16DequantizeNonFcGraph add_graph(/*rows=*/32, /*columns=*/64,
                                        /*with_add=*/true);
  Float16DequantizeNonFcGraph standalone(/*rows=*/32, /*columns=*/64,
                                         /*with_add=*/false);
  Float16DequantizeFullyConnectedGraph mixed(/*tokens=*/16, /*rows=*/32,
                                             /*columns=*/64,
                                             /*with_bias=*/false,
                                             /*also_add_consumer=*/true);
  for (const char* activations : kActivationModes) {
    SCOPED_TRACE("activations " + Printable(activations));
    ScopedTestEnv act_env(kActivations, activations);
    ASSERT_TRUE(add_graph.DequantizeSupported());
    ASSERT_TRUE(standalone.DequantizeSupported());
    auto b1 = add_graph.Build();
    ASSERT_TRUE(b1.HasValue()) << b1.Error().Message();
    auto b2 = standalone.Build();
    ASSERT_TRUE(b2.HasValue()) << b2.Error().Message();
    auto b3 = mixed.Build();
    ASSERT_TRUE(b3.HasValue()) << b3.Error().Message();
  }
}

// AC C8 (N10): direct FLOAT8_E4M3FN constant FC weights (per-tensor and
// per-channel along dim 0) accepted under diffusion only; builds at
// [3072, 3072] and [9216, 3072] x 512 rows and logs the serialized plan bytes.
TEST(FluxLoweringBuildTest, DirectFp8FullyConnectedBuilds) {
  // Policy gating + C9 (unset -> diffusion -> unset).
  for (bool per_channel : {false, true}) {
    DirectFp8FullyConnectedGraph small(/*tokens=*/16, /*rows=*/64,
                                       /*columns=*/32, per_channel);
    for (const char* policy :
         {static_cast<const char*>(nullptr), "all", "gemma4", "qwen3_5"}) {
      SCOPED_TRACE(std::string(per_channel ? "per_channel " : "per_tensor ") +
                   "policy " + Printable(policy));
      ScopedTestEnv partition_policy(kPolicy, policy);
      EXPECT_FALSE(small.Supported());
    }
    ScopedTestEnv unset_policy(kPolicy, nullptr);
    EXPECT_FALSE(small.Supported());
    {
      ScopedTestEnv diff(kPolicy, "diffusion");
      EXPECT_TRUE(small.Supported());
    }
    EXPECT_FALSE(small.Supported());
  }

  ScopedTestEnv policy(kPolicy, "diffusion");
  for (const DirectFp8FcCase& c : kDirectFp8FcCases) {
    const size_t fp8_bytes = static_cast<size_t>(c.rows) * c.columns;
    for (bool per_channel : {false, true}) {
      DirectFp8FullyConnectedGraph graph(c.tokens, c.rows, c.columns,
                                         per_channel);
      for (const char* gemm_type : {"fp16", "bf16"}) {
        const std::string tag = std::string(c.name) +
                                (per_channel ? " per_channel" : " per_tensor") +
                                " gemm=" + gemm_type;
        SCOPED_TRACE(tag);
        ScopedTestEnv act_env(kActivations, nullptr);
        ScopedTestEnv gemm_env(kGemmType, gemm_type);
        ASSERT_TRUE(graph.Supported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_FALSE(built->engine.empty());
        std::printf(
            "FLUX_FP8_PLAN_BYTES case=\"%s\" weights_fp8_bytes=%zu "
            "plan_bytes=%zu ratio=%.3f\n",
            tag.c_str(), fp8_bytes, built->engine.size(),
            static_cast<double>(built->engine.size()) /
                static_cast<double>(fp8_bytes));
        std::fflush(stdout);
      }
    }
  }

  // Biased + 16-bit activation mode smoke check.
  DirectFp8FullyConnectedGraph biased(/*tokens=*/32, /*rows=*/256,
                                      /*columns=*/128, /*per_channel=*/true,
                                      /*with_bias=*/true);
  for (const char* activations : kActivationModes) {
    ScopedTestEnv act_env(kActivations, activations);
    ASSERT_TRUE(biased.Supported());
    auto built = biased.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  }
}

// AC C8 (N10): a NaN encoding (0x7F or 0xFF) in direct FP8 FC weights returns
// a build-time error status that names the tensor.
TEST(FluxLoweringBuildTest, DirectFp8FullyConnectedRejectsNaNWeightsAtBuild) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  for (uint8_t nan_code : {uint8_t{0x7F}, uint8_t{0xFF}}) {
    for (bool per_channel : {false, true}) {
      SCOPED_TRACE("nan=0x" + std::to_string(nan_code) +
                   (per_channel ? " per_channel" : " per_tensor"));
      DirectFp8FullyConnectedGraph graph(/*tokens=*/16, /*rows=*/32,
                                         /*columns=*/32, per_channel,
                                         /*with_bias=*/false, std::nullopt,
                                         /*zero_point=*/0, /*quantized_dim=*/0,
                                         nan_code);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_FALSE(built.HasValue());
      EXPECT_THAT(built.Error().Message(), HasSubstr("weights_fp8"));
      EXPECT_THAT(built.Error().Message(), HasSubstr("NaN"));
    }
  }
}

// AC C8 (N10): non-zero zero points, quantized_dimension != 0, and non-finite
// or non-positive scales are declined by the predicate.
TEST(FluxLoweringBuildTest, DirectFp8FullyConnectedDeclinesInvalidQuant) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  EXPECT_FALSE(DirectFp8FullyConnectedGraph(16, 32, 32, false, false,
                                            std::nullopt, /*zero_point=*/1)
                   .Supported());
  EXPECT_FALSE(DirectFp8FullyConnectedGraph(16, 32, 32, true, false,
                                            std::nullopt, /*zero_point=*/-1)
                   .Supported());
  EXPECT_FALSE(DirectFp8FullyConnectedGraph(16, 32, 32, true, false,
                                            std::nullopt, 0,
                                            /*quantized_dim=*/1)
                   .Supported());
  for (float bad : {0.0f, -0.01f, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_FALSE(DirectFp8FullyConnectedGraph(16, 32, 32, false, false, bad)
                     .Supported());
    EXPECT_FALSE(
        DirectFp8FullyConnectedGraph(16, 32, 32, true, false, bad).Supported());
  }
}

// H2 (LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ATTENTION, default on, =0 rolls
// back): builds FP16 attention BATCH_MATMULs (QK^T, PV, and adj_y) under
// diffusion + FP32 activations; unset is byte-identical to =1; =0 rolls back
// to FP32; constant-operand BMMs stay FP32.
TEST(FluxLoweringBuildTest, Fp16AttentionBatchMatmulBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  // QK^T and PV at [1, 24, 512, 128] and adjoint [1, 4, 64, 32].
  BatchMatmulGraph qkt(/*heads=*/24, /*m=*/512, /*k=*/128, /*n=*/512);
  BatchMatmulGraph pv(/*heads=*/24, /*m=*/512, /*k=*/512, /*n=*/128);
  BatchMatmulGraph adj(/*heads=*/4, /*m=*/64, /*k=*/32, /*n=*/64,
                       /*adj_x=*/false, /*adj_y=*/true);
  for (BatchMatmulGraph* g : {&qkt, &pv, &adj}) {
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv attn_env(kFp16Attention, nullptr);
      ASSERT_TRUE(g->Supported());
      auto built = g->Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv attn_env(kFp16Attention, "1");
      auto built = g->Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan);
    }
    {
      ScopedTestEnv attn_env(kFp16Attention, "0");
      auto built = g->Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
      EXPECT_NE(built->engine, unset_plan);
    }
    {
      ScopedTestEnv attn_env(kFp16Attention, nullptr);
      ScopedTestEnv shift_env(kGemmShift, "0");
      auto built = g->Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
  }

  // Constant-operand BMM is unchanged between default and =0.
  BatchMatmulGraph const_rhs(/*heads=*/2, /*m=*/16, /*k=*/32, /*n=*/16,
                             /*adj_x=*/false, /*adj_y=*/false,
                             /*constant_rhs=*/true);
  std::vector<uint8_t> off_plan;
  {
    ScopedTestEnv attn_env(kFp16Attention, "0");
    auto built = const_rhs.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    off_plan = std::move(built->engine);
  }
  {
    ScopedTestEnv attn_env(kFp16Attention, nullptr);
    auto built = const_rhs.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(built->engine, off_plan);
  }
}

// N12 (AC C12): LITERT_NVIDIA_TENSORRT_DIFFUSION_HYBRID_INPUTS (default 0):
// builds block 32, block 128, and INT8 per-channel FCs for both 0 and 1;
// 0 is byte-identical to unset; N9 (FP16 const FC) and N10 (direct FP8 FC)
// are unaffected when HYBRID_INPUTS=1.
TEST(FluxLoweringBuildTest, HybridInputsBuildsAndLeavesNonIntegerFcsUntouched) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  // Blockwise INT4: block 32 and block 128.
  for (int32_t block : {32, 128}) {
    SCOPED_TRACE("int4 block=" + std::to_string(block));
    BlockwiseFullyConnectedGraph graph(/*tokens=*/16, /*rows=*/64,
                                       /*columns=*/256, block,
                                       /*with_bias=*/true);
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv hybrid_env(kHybridInputs, nullptr);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv hybrid_env(kHybridInputs, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan);
    }
    {
      ScopedTestEnv hybrid_env(kHybridInputs, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
      EXPECT_NE(built->engine, unset_plan);
    }
  }

  // INT8 per-channel FC.
  {
    Int8PerChannelFullyConnectedGraph graph(/*tokens=*/16, /*rows=*/64,
                                            /*columns=*/256,
                                            /*with_bias=*/true);
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv hybrid_env(kHybridInputs, nullptr);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv hybrid_env(kHybridInputs, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan);
    }
    {
      ScopedTestEnv hybrid_env(kHybridInputs, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
      EXPECT_NE(built->engine, unset_plan);
    }
  }

  // N9 (FP16 constant DEQUANTIZE -> FC) is untouched by HYBRID_INPUTS=1.
  {
    Float16DequantizeFullyConnectedGraph graph(/*tokens=*/16, /*rows=*/64,
                                               /*columns=*/128);
    std::vector<uint8_t> off_plan;
    {
      ScopedTestEnv hybrid_env(kHybridInputs, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      off_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv hybrid_env(kHybridInputs, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, off_plan);
    }
  }

  // N10 (direct FP8 FC) is untouched by HYBRID_INPUTS=1.
  {
    DirectFp8FullyConnectedGraph graph(/*tokens=*/16, /*rows=*/64,
                                       /*columns=*/128, /*per_channel=*/true);
    std::vector<uint8_t> off_plan;
    {
      ScopedTestEnv hybrid_env(kHybridInputs, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      off_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv hybrid_env(kHybridInputs, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, off_plan);
    }
  }
}

// H3 (LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT8_WEIGHTS, default on, =0 rolls
// back): folds constant per-channel INT8 FC weights into exact FLOAT32
// constants under diffusion + FP32 activations (plan bytes ~ O*K*4 vs ~ O*K
// when =0); unset is byte-identical to =1; 16-bit activation mode ignores it;
// composes cleanly with HYBRID_INPUTS=1.
TEST(FluxLoweringBuildTest, FoldInt8WeightsBuildsAtFp32Size) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  constexpr int32_t kTokens = 16;
  constexpr int32_t kRows = 1024;
  constexpr int32_t kColumns = 1024;
  const size_t fp32_bytes =
      static_cast<size_t>(kRows) * kColumns * sizeof(float);
  Int8PerChannelFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                          /*with_bias=*/true);

  ScopedTestEnv act_env(kActivations, nullptr);
  std::vector<uint8_t> unset_plan;
  {
    ScopedTestEnv fold_env(kFoldInt8Weights, nullptr);
    ASSERT_TRUE(graph.Supported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    unset_plan = std::move(built->engine);
  }
  EXPECT_GT(unset_plan.size(), fp32_bytes * 95 / 100);
  EXPECT_LT(unset_plan.size(), fp32_bytes + fp32_bytes / 4);

  {
    ScopedTestEnv fold_env(kFoldInt8Weights, "1");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(built->engine, unset_plan);
  }

  {
    ScopedTestEnv fold_env(kFoldInt8Weights, "0");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_LT(built->engine.size(), fp32_bytes / 2);
    EXPECT_NE(built->engine, unset_plan);
  }

  // Composes cleanly with HYBRID_INPUTS=1.
  {
    ScopedTestEnv fold_env(kFoldInt8Weights, nullptr);
    ScopedTestEnv hybrid_env(kHybridInputs, "1");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_GT(built->engine.size(), fp32_bytes * 95 / 100);
  }

  // BF16 activation mode engages FOLD_INT8_WEIGHTS (default != 0); FP16
  // activation mode ignores it (unset and =0 identical).
  {
    ScopedTestEnv bf16_act(kActivations, "bf16");
    std::vector<uint8_t> bf16_off;
    {
      ScopedTestEnv fold_env(kFoldInt8Weights, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      bf16_off = std::move(built->engine);
    }
    ScopedTestEnv fold_env(kFoldInt8Weights, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_NE(built->engine, bf16_off);
  }
  {
    ScopedTestEnv fp16_act(kActivations, "1");
    std::vector<uint8_t> fp16_off;
    {
      ScopedTestEnv fold_env(kFoldInt8Weights, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      fp16_off = std::move(built->engine);
    }
    ScopedTestEnv fold_env(kFoldInt8Weights, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(built->engine, fp16_off);
    EXPECT_LT(built->engine.size(), fp32_bytes / 2);
  }
}

// N14 (LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ, default on, =0 rolls back):
// fuses single-consumer QUANTIZE(FP8) -> DEQUANTIZE -> FC(FP8 const) at
// [3072, 3072] x 1536 rows (per-tensor and per-channel) under diffusion +
// FP32/BF16 activations; =1 matches unset; =0 rolls back to unfused;
// multi-consumer chains and FP16 activations stay unfused; NaN weights still
// fail at build time naming the tensor.
TEST(FluxLoweringBuildTest, Fp8QdqFullyConnectedBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  constexpr int32_t kTokens = 1536;
  constexpr int32_t kRows = 3072;
  constexpr int32_t kColumns = 3072;
  const size_t fp8_bytes = static_cast<size_t>(kRows) * kColumns;

  // Per-tensor FP8 weights: default fused (unset / =1, byte-identical) and
  // unfused rollback (=0) build cleanly on TensorRT-RTX 1.7 and 1.8.
  {
    SCOPED_TRACE("3072x3072x1536 per_tensor");
    Fp8QdqFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                    /*per_channel=*/false);
    ASSERT_TRUE(graph.AllOpsSupported());

    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv qdq_env(kFp8Qdq, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan);
    }
    {
      ScopedTestEnv qdq_env(kFp8Qdq, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
      EXPECT_NE(built->engine, unset_plan);
      std::printf(
          "FLUX_FP8_QDQ_PLAN_BYTES case=\"3072x3072x1536_per_tensor\" "
          "weights_fp8_bytes=%zu unfused_bytes=%zu fused_bytes=%zu "
          "ratio=%.3f\n",
          fp8_bytes, built->engine.size(), unset_plan.size(),
          static_cast<double>(unset_plan.size()) /
              static_cast<double>(fp8_bytes));
      std::fflush(stdout);
    }
  }

  // Per-channel FP8 weights: the default fused Q/DQ topology builds cleanly at
  // [3072, 3072] x 1536. (Unfused FP32-scale activation Q/DQ + per-channel FP8
  // weight DQ hits a TensorRT-RTX 1.7/1.8 Myelin exception when FP8_QDQ=0.)
  {
    SCOPED_TRACE("3072x3072x1536 per_channel");
    Fp8QdqFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                    /*per_channel=*/true);
    ASSERT_TRUE(graph.AllOpsSupported());
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_FALSE(built->engine.empty());
    std::printf(
        "FLUX_FP8_QDQ_PLAN_BYTES case=\"3072x3072x1536_per_channel\" "
        "weights_fp8_bytes=%zu fused_bytes=%zu ratio=%.3f\n",
        fp8_bytes, built->engine.size(),
        static_cast<double>(built->engine.size()) /
            static_cast<double>(fp8_bytes));
    std::fflush(stdout);
  }

  // Biased, bf16 gemm type, shift=0, BF16 activations engage default FP8_QDQ,
  // and FP16 activations ignore it.
  {
    Fp8QdqFullyConnectedGraph biased(/*tokens=*/64, /*rows=*/256,
                                     /*columns=*/128, /*per_channel=*/true,
                                     /*act_scale=*/0.25f, /*with_bias=*/true);
    for (const char* gemm_type : {"fp16", "bf16"}) {
      for (const char* shift : {static_cast<const char*>(nullptr), "0"}) {
        ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
        ScopedTestEnv gemm_env(kGemmType, gemm_type);
        ScopedTestEnv shift_env(kGemmShift, shift);
        auto built = biased.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      }
    }
    {
      ScopedTestEnv bf16_act(kActivations, "bf16");
      ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
      auto built = biased.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
    Fp8QdqFullyConnectedGraph per_tensor_small(
        /*tokens=*/64, /*rows=*/256, /*columns=*/128, /*per_channel=*/false,
        /*act_scale=*/0.25f, /*with_bias=*/true);
    {
      ScopedTestEnv bf16_act(kActivations, "bf16");
      std::vector<uint8_t> bf16_off;
      {
        ScopedTestEnv qdq_env(kFp8Qdq, "0");
        auto built = per_tensor_small.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        bf16_off = std::move(built->engine);
      }
      ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
      auto built = per_tensor_small.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, bf16_off);
    }
    {
      ScopedTestEnv fp16_act(kActivations, "1");
      std::vector<uint8_t> fp16_off;
      {
        ScopedTestEnv qdq_env(kFp8Qdq, "0");
        auto built = per_tensor_small.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        fp16_off = std::move(built->engine);
      }
      ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
      auto built = per_tensor_small.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, fp16_off);
    }
  }

  // Multi-consumer intermediate tensors stay unfused (byte-identical to =0).
  for (bool extra_q : {true, false}) {
    Fp8QdqFullyConnectedGraph multi(/*tokens=*/16, /*rows=*/64, /*columns=*/64,
                                    /*per_channel=*/false, /*act_scale=*/0.25f,
                                    /*with_bias=*/false, extra_q, !extra_q);
    ASSERT_TRUE(multi.AllOpsSupported());
    std::vector<uint8_t> off_plan;
    {
      ScopedTestEnv qdq_env(kFp8Qdq, "0");
      auto built = multi.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      off_plan = std::move(built->engine);
    }
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    auto built = multi.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(built->engine, off_plan);
  }

  // NaN weight byte still fails at build time naming the tensor by default.
  {
    Fp8QdqFullyConnectedGraph nan_graph(
        /*tokens=*/16, /*rows=*/32, /*columns=*/32, /*per_channel=*/false,
        /*act_scale=*/0.25f, /*with_bias=*/false, /*extra_q=*/false,
        /*extra_dq=*/false, /*inject_nan_byte=*/0x7F);
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    auto built = nan_graph.Build();
    ASSERT_FALSE(built.HasValue());
    EXPECT_THAT(built.Error().Message(), HasSubstr("weights_fp8"));
    EXPECT_THAT(built.Error().Message(), HasSubstr("NaN"));
  }
}

// LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED (candidate, off unless 1 or
// 2): three [3072, 3072] FP8 products on one QUANTIZE -> DEQUANTIZE pair over
// [1, 1536, 3072], as q, k and v of an attention stream. Unset, "0" and any
// other value build one plan (the printed fingerprint is compared with the
// parent commit's); 1 and 2 build other plans whose bytes stay within 5% of
// the FP8 weight bytes, so the weights are still FP8 in them.
TEST(FluxLoweringBuildTest, SharedFp8QdqProductsBuild) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv qdq_env(kFp8Qdq, nullptr);

  SharedFp8QdqProductsGraph graph(/*tokens=*/1536, /*rows=*/3072,
                                  /*columns=*/3072);
  ASSERT_TRUE(graph.AllOpsSupported());
  const double weight_bytes = static_cast<double>(graph.WeightBytes());

  std::vector<uint8_t> unset_plan;
  {
    ScopedTestEnv shared_env(kFp8QdqShared, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    unset_plan = std::move(built->engine);
    ASSERT_FALSE(unset_plan.empty());
    std::printf(
        "FLUX_BUILD_CHECK case=\"shared_fp8_qdq 3x3072x3072x1536 unset\" "
        "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
        unset_plan.size(),
        static_cast<double>(unset_plan.size()) / weight_bytes,
        static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
    std::fflush(stdout);
  }
  for (const char* off : {"0", "", "3", "true"}) {
    SCOPED_TRACE(off);
    ScopedTestEnv shared_env(kFp8QdqShared, off);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(built->engine, unset_plan);
  }
  for (const char* on : {"1", "2"}) {
    SCOPED_TRACE(on);
    ScopedTestEnv shared_env(kFp8QdqShared, on);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_NE(built->engine, unset_plan);
    const double ratio =
        static_cast<double>(built->engine.size()) / weight_bytes;
    EXPECT_LE(ratio, 1.05);
    std::printf(
        "FLUX_BUILD_CHECK case=\"shared_fp8_qdq 3x3072x3072x1536 =%s\" "
        "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
        on, built->engine.size(), ratio,
        static_cast<unsigned long long>(PlanFingerprint(built->engine)));
    std::fflush(stdout);
  }
}

// The shared switch acts only where FP8_QDQ does, and on a chain only when
// the products are every reader of its DEQUANTIZE: a MUL that also reads it,
// or the DEQUANTIZE output leaving the subgraph, keeps the plan built without
// the switch. A chain with one product is fused with or without it.
TEST(FluxLoweringBuildTest, SharedFp8QdqNeedsProductsOnlyAndFp8Qdq) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  constexpr int32_t kTokens = 16;
  constexpr int32_t kRows = 64;
  constexpr int32_t kColumns = 64;

  // Builds `graph` without the switch and with each of its values.
  auto plans = [](auto& graph, std::vector<uint8_t>* unset,
                  std::vector<uint8_t>* one, std::vector<uint8_t>* two) {
    const char* const values[] = {nullptr, "1", "2"};
    std::vector<uint8_t>* const built_plans[] = {unset, one, two};
    for (int i = 0; i < 3; ++i) {
      ScopedTestEnv shared_env(kFp8QdqShared, values[i]);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      ASSERT_FALSE(built->engine.empty());
      *built_plans[i] = std::move(built->engine);
    }
  };

  ScopedTestEnv act_env(kActivations, nullptr);
  std::vector<uint8_t> shared_unset;
  {
    SCOPED_TRACE("three products");
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns);
    ASSERT_TRUE(graph.AllOpsSupported());
    std::vector<uint8_t> one;
    std::vector<uint8_t> two;
    plans(graph, &shared_unset, &one, &two);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_NE(one, shared_unset);
    EXPECT_NE(two, shared_unset);
    EXPECT_NE(one, two);
  }
  {
    SCOPED_TRACE("three products, FP8_QDQ=0");
    ScopedTestEnv qdq_env(kFp8Qdq, "0");
    SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns);
    std::vector<uint8_t> unset;
    std::vector<uint8_t> one;
    std::vector<uint8_t> two;
    plans(graph, &unset, &one, &two);
    ASSERT_FALSE(HasFatalFailure());
    // Without the switch the chain is not fused, so FP8_QDQ changes nothing.
    EXPECT_EQ(unset, shared_unset);
    EXPECT_EQ(one, unset);
    EXPECT_EQ(two, unset);
  }
  {
    SCOPED_TRACE("three products, FP16 activations");
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    ScopedTestEnv fp16_act(kActivations, "1");
    SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns);
    std::vector<uint8_t> unset;
    std::vector<uint8_t> one;
    std::vector<uint8_t> two;
    plans(graph, &unset, &one, &two);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(one, unset);
    EXPECT_EQ(two, unset);
  }
  {
    SCOPED_TRACE("a MUL also reads the DEQUANTIZE");
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns, /*products=*/3,
                                    /*extra_mul_consumer=*/true);
    ASSERT_TRUE(graph.AllOpsSupported());
    std::vector<uint8_t> unset;
    std::vector<uint8_t> one;
    std::vector<uint8_t> two;
    plans(graph, &unset, &one, &two);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(one, unset);
    EXPECT_EQ(two, unset);
  }
  {
    SCOPED_TRACE("the DEQUANTIZE output is a subgraph output");
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns, /*products=*/3,
                                    /*extra_mul_consumer=*/false,
                                    /*dequantize_is_output=*/true);
    ASSERT_TRUE(graph.AllOpsSupported());
    std::vector<uint8_t> unset;
    std::vector<uint8_t> one;
    std::vector<uint8_t> two;
    plans(graph, &unset, &one, &two);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(one, unset);
    EXPECT_EQ(two, unset);
  }
  {
    SCOPED_TRACE("one product");
    ScopedTestEnv qdq_env(kFp8Qdq, nullptr);
    SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns, /*products=*/1);
    ASSERT_TRUE(graph.AllOpsSupported());
    std::vector<uint8_t> unset;
    std::vector<uint8_t> one;
    std::vector<uint8_t> two;
    plans(graph, &unset, &one, &two);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(one, unset);
    EXPECT_EQ(two, unset);
    // It is the fused plan: FP8_QDQ=0 builds another.
    ScopedTestEnv qdq_off(kFp8Qdq, "0");
    ScopedTestEnv shared_env(kFp8QdqShared, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_NE(built->engine, unset);
  }
}

// LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_DYNAMIC_INPUTS (default 1, =0 rolls
// back, =2 private quantize per product): per-row dynamic E4M3FN activation
// quantization on direct FP8 constant FCs without a static Q/DQ chain, at
// [3072, 3072] x 1536 (single FC and four FCs sharing one input). Unset and
// "1" build one plan (with plan bytes / FP8 weight bytes <= 1.05); "0" rolls
// back to the pre-W4-dyn plan; "2" builds its own plan on shared inputs.
// Static Q/DQ graphs, FP16 activations and other policies are untouched.
TEST(FluxLoweringBuildTest, Fp8DynamicInputsBuild) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  constexpr int32_t kTokens = 1536;
  constexpr int32_t kRows = 3072;
  constexpr int32_t kColumns = 3072;

  for (const bool per_channel : {true, false}) {
    const std::string tag = std::string("fp8_dyn 1x3072x3072x1536 ") +
                            (per_channel ? "per_channel" : "per_tensor");
    SCOPED_TRACE(tag);
    DirectFp8FullyConnectedGraph graph(kTokens, kRows, kColumns, per_channel);
    ASSERT_TRUE(graph.Supported());
    const double weight_bytes = static_cast<double>(graph.WeightBytes());

    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
      ASSERT_FALSE(unset_plan.empty());
      const double ratio =
          static_cast<double>(unset_plan.size()) / weight_bytes;
      EXPECT_LE(ratio, 1.05);
      std::printf(
          "FLUX_BUILD_CHECK case=\"%s unset\" "
          "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          tag.c_str(), unset_plan.size(), ratio,
          static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
      std::fflush(stdout);
    }
    for (const char* same : {"", "1", "true"}) {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, same);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan) << same;
    }
    {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, unset_plan);
      std::printf(
          "FLUX_BUILD_CHECK case=\"%s =0\" "
          "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          tag.c_str(), built->engine.size(),
          static_cast<double>(built->engine.size()) / weight_bytes,
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
    {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, "2");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      const double ratio =
          static_cast<double>(built->engine.size()) / weight_bytes;
      EXPECT_LE(ratio, 1.05);
      std::printf(
          "FLUX_BUILD_CHECK case=\"%s =2\" "
          "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          tag.c_str(), built->engine.size(), ratio,
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
  }

  // Four [3072, 3072] per-channel direct FP8 FCs sharing one [1, 1536, 3072]
  // input (q, k, v and MLP-in fanout).
  {
    SCOPED_TRACE("4x3072x3072x1536 shared input");
    SharedDirectFp8ProductsGraph graph(kTokens, kRows, kColumns, /*products=*/4,
                                       /*per_channel=*/true);
    ASSERT_TRUE(graph.AllOpsSupported());
    const double weight_bytes = static_cast<double>(graph.WeightBytes());
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
      ASSERT_FALSE(unset_plan.empty());
      const double ratio =
          static_cast<double>(unset_plan.size()) / weight_bytes;
      EXPECT_LE(ratio, 1.05);
      std::printf(
          "FLUX_BUILD_CHECK case=\"fp8_dyn 4x3072x3072x1536 unset\" "
          "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          unset_plan.size(), ratio,
          static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
      std::fflush(stdout);
    }
    {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan);
    }
    {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, unset_plan);
      std::printf(
          "FLUX_BUILD_CHECK case=\"fp8_dyn 4x3072x3072x1536 =0\" "
          "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          built->engine.size(),
          static_cast<double>(built->engine.size()) / weight_bytes,
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
    {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, "2");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, unset_plan);
      const double ratio =
          static_cast<double>(built->engine.size()) / weight_bytes;
      EXPECT_LE(ratio, 1.05);
      std::printf(
          "FLUX_BUILD_CHECK case=\"fp8_dyn 4x3072x3072x1536 =2\" "
          "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          built->engine.size(), ratio,
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
  }

  // Biased + fused RELU, BF16 engages by default (=0 rolls back), FP16
  // activations and static Q/DQ chains stay byte-identical across 0/unset/1/2.
  {
    SharedDirectFp8ProductsGraph biased(
        /*tokens=*/16, /*rows=*/64, /*columns=*/64, /*products=*/2,
        /*per_channel=*/true, /*with_bias=*/true,
        tflite::ActivationFunctionType_RELU);
    ASSERT_TRUE(biased.AllOpsSupported());
    {
      ScopedTestEnv dyn_env(kFp8DynamicInputs, nullptr);
      auto built = biased.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
    {
      ScopedTestEnv bf16_act(kActivations, "bf16");
      std::vector<uint8_t> bf16_off;
      {
        ScopedTestEnv dyn_env(kFp8DynamicInputs, "0");
        auto built = biased.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        bf16_off = std::move(built->engine);
      }
      ScopedTestEnv dyn_env(kFp8DynamicInputs, nullptr);
      auto built = biased.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, bf16_off);
    }
    {
      ScopedTestEnv fp16_act(kActivations, "1");
      std::vector<uint8_t> fp16_off;
      {
        ScopedTestEnv dyn_env(kFp8DynamicInputs, "0");
        auto built = biased.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        fp16_off = std::move(built->engine);
      }
      for (const char* v : {static_cast<const char*>(nullptr), "1", "2"}) {
        ScopedTestEnv dyn_env(kFp8DynamicInputs, v);
        auto built = biased.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_EQ(built->engine, fp16_off) << Printable(v);
      }
    }
    // Static Q/DQ chains (both single-consumer fused and multi-consumer
    // unfused, and with FP8_QDQ=0) must not be touched by dynamic FP8 inputs.
    for (const char* qdq_val : {static_cast<const char*>(nullptr), "0"}) {
      ScopedTestEnv qdq_env(kFp8Qdq, qdq_val);
      ScopedTestEnv shared_env(kFp8QdqShared, nullptr);
      SharedFp8QdqProductsGraph static_shared(/*tokens=*/16, /*rows=*/64,
                                              /*columns=*/64);
      std::vector<uint8_t> off;
      {
        ScopedTestEnv dyn_env(kFp8DynamicInputs, "0");
        auto built = static_shared.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        off = std::move(built->engine);
      }
      for (const char* v : {static_cast<const char*>(nullptr), "1", "2"}) {
        ScopedTestEnv dyn_env(kFp8DynamicInputs, v);
        auto built = static_shared.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_EQ(built->engine, off) << Printable(v);
      }
    }
    // NaN weight byte still fails at build time naming the tensor.
    DirectFp8FullyConnectedGraph nan_graph(
        /*tokens=*/16, /*rows=*/32, /*columns=*/32, /*per_channel=*/true,
        /*with_bias=*/false, /*scale_override=*/std::nullopt, /*zero_point=*/0,
        /*quantized_dim=*/0, /*inject_nan_byte=*/0x7F);
    ScopedTestEnv dyn_env(kFp8DynamicInputs, nullptr);
    auto built = nan_graph.Build();
    ASSERT_FALSE(built.HasValue());
    EXPECT_THAT(built.Error().Message(), HasSubstr("weights_fp8"));
    EXPECT_THAT(built.Error().Message(), HasSubstr("NaN"));
  }
}

// W5-int8 (LITERT_NVIDIA_TENSORRT_DIFFUSION_INT8_PRODUCTS, candidate, off
// unless 1 or 2): per-token dynamic INT8 x per-row INT8 products on direct FP8
// and FLOAT16-dequantize FCs with at least 2^16 weight elements under
// diffusion + FP32 activations. At [3072, 3072] x 1536, each weight kind
// builds cleanly with plan bytes / (rows * cols) <= 1.05; unset/0/invalid
// match the parent commit byte-for-byte; value 2 takes shared-input groups
// only; smaller weights, 16-bit activation modes, and other policies are
// untouched.
TEST(FluxLoweringBuildTest, Int8ProductsBuild) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  constexpr int32_t kTokens = 1536;
  constexpr int32_t kRows = 3072;
  constexpr int32_t kColumns = 3072;
  const double one_byte_weights =
      static_cast<double>(static_cast<size_t>(kRows) * kColumns);

  // 1) FLOAT16 behind DEQUANTIZE ([3072, 3072] x 1536).
  {
    SCOPED_TRACE("int8_prod fp16 1x3072x3072x1536");
    Float16DequantizeFullyConnectedGraph graph(kTokens, kRows, kColumns);
    ASSERT_TRUE(graph.DequantizeSupported());
    ASSERT_TRUE(graph.FullyConnectedSupported());
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv int8_env(kInt8Products, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"int8_prod fp16 1x3072x3072x1536 unset\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          unset_plan.size(),
          static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
      std::fflush(stdout);
    }
    for (const char* off : {"0", "", "3", "true"}) {
      ScopedTestEnv int8_env(kInt8Products, off);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan) << off;
    }
    // Single consumer: value 2 leaves it untouched.
    {
      ScopedTestEnv int8_env(kInt8Products, "2");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan);
    }
    // Value 1 shrinks 2-byte FP16 weights to 1-byte INT8 (ratio <= 1.05).
    {
      ScopedTestEnv int8_env(kInt8Products, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, unset_plan);
      const double ratio =
          static_cast<double>(built->engine.size()) / one_byte_weights;
      EXPECT_LE(ratio, 1.05);
      std::printf(
          "FLUX_BUILD_CHECK case=\"int8_prod fp16 1x3072x3072x1536 =1\" "
          "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          built->engine.size(), ratio,
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
  }

  // 2) Direct FP8 per-channel and per-tensor ([3072, 3072] x 1536).
  for (const bool per_channel : {true, false}) {
    const std::string tag = std::string("int8_prod fp8 ") +
                            (per_channel ? "per_channel" : "per_tensor") +
                            " 1x3072x3072x1536";
    SCOPED_TRACE(tag);
    DirectFp8FullyConnectedGraph graph(kTokens, kRows, kColumns, per_channel);
    ASSERT_TRUE(graph.Supported());
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv int8_env(kInt8Products, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"%s unset\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          tag.c_str(), unset_plan.size(),
          static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
      std::fflush(stdout);
    }
    {
      ScopedTestEnv int8_env(kInt8Products, "2");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan);
    }
    {
      ScopedTestEnv int8_env(kInt8Products, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, unset_plan);
      const double ratio =
          static_cast<double>(built->engine.size()) / one_byte_weights;
      EXPECT_LE(ratio, 1.05);
      std::printf(
          "FLUX_BUILD_CHECK case=\"%s =1\" "
          "plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          tag.c_str(), built->engine.size(), ratio,
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
  }

  // 3) Static FP8 Q/DQ shared by 3 products ([3072, 3072] x 1536): both =1
  // and =2 take all 3 products and bypass the Q/DQ pair cleanly.
  {
    SCOPED_TRACE("int8_prod shared_qdq 3x3072x3072x1536");
    SharedFp8QdqProductsGraph graph(kTokens, kRows, kColumns);
    ASSERT_TRUE(graph.AllOpsSupported());
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv int8_env(kInt8Products, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"int8_prod shared_qdq 3x3072x3072x1536 "
          "unset\" plan_bytes=%zu fingerprint=%016llx\n",
          unset_plan.size(),
          static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
      std::fflush(stdout);
    }
    std::vector<uint8_t> plan_one;
    for (const char* on : {"1", "2"}) {
      ScopedTestEnv int8_env(kInt8Products, on);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, unset_plan) << on;
      const double ratio = static_cast<double>(built->engine.size()) /
                           static_cast<double>(graph.WeightBytes());
      EXPECT_LE(ratio, 1.05) << on;
      std::printf(
          "FLUX_BUILD_CHECK case=\"int8_prod shared_qdq 3x3072x3072x1536 "
          "=%s\" plan_bytes=%zu ratio=%.3f fingerprint=%016llx\n",
          on, built->engine.size(), ratio,
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
      if (std::string(on) == "1") {
        plan_one = std::move(built->engine);
      } else {
        EXPECT_EQ(built->engine, plan_one);
      }
    }
  }

  // 4) Edge cases: below 2^16 threshold stays unchanged; shared consumer on
  // static Q/DQ pair or FP16 weight DEQUANTIZE stays valid; 16-bit modes and
  // other policies leave plan untouched; FP8 NaN weights still rejected.
  {
    DirectFp8FullyConnectedGraph tiny(/*tokens=*/16, /*rows=*/128,
                                      /*columns=*/256, /*per_channel=*/true);
    std::vector<uint8_t> tiny_unset;
    {
      ScopedTestEnv int8_env(kInt8Products, nullptr);
      auto built = tiny.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      tiny_unset = std::move(built->engine);
    }
    for (const char* on : {"1", "2"}) {
      ScopedTestEnv int8_env(kInt8Products, on);
      auto built = tiny.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, tiny_unset) << on;
    }

    // 256 x 256 == 65536 == 2^16 with extra MUL on Q/DQ pair -> pair stays
    // lowered for MUL while FCs run INT8 from the pair's source tensor.
    SharedFp8QdqProductsGraph mixed_qdq(
        /*tokens=*/8, /*rows=*/256, /*columns=*/256, /*products=*/2,
        /*extra_mul_consumer=*/true);
    {
      ScopedTestEnv int8_env(kInt8Products, "1");
      auto built = mixed_qdq.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->output_names.size(), 2u);
    }
    // 256 x 256 FP16 weights with extra ADD consumer -> weight DEQUANTIZE
    // stays lowered for ADD while FC runs INT8.
    Float16DequantizeFullyConnectedGraph mixed_fp16(
        /*tokens=*/8, /*rows=*/256, /*columns=*/256, /*with_bias=*/true,
        /*also_add_consumer=*/true);
    {
      ScopedTestEnv int8_env(kInt8Products, "1");
      auto built = mixed_fp16.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->output_names.size(), 2u);
    }
    // 16-bit activation modes (FP16 and BF16) leave plan untouched.
    DirectFp8FullyConnectedGraph eligible(/*tokens=*/8, /*rows=*/256,
                                          /*columns=*/256,
                                          /*per_channel=*/true);
    for (const char* act : {"1", "bf16"}) {
      ScopedTestEnv act_mode(kActivations, act);
      std::vector<uint8_t> unset;
      {
        ScopedTestEnv int8_env(kInt8Products, nullptr);
        auto built = eligible.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        unset = std::move(built->engine);
      }
      ScopedTestEnv int8_env(kInt8Products, "1");
      auto built = eligible.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset) << act;
    }
    // NaN FP8 weight byte still fails at build time naming the tensor.
    DirectFp8FullyConnectedGraph nan_graph(
        /*tokens=*/8, /*rows=*/256, /*columns=*/256, /*per_channel=*/true,
        /*with_bias=*/false, /*scale_override=*/std::nullopt, /*zero_point=*/0,
        /*quantized_dim=*/0, /*inject_nan_byte=*/0x7F);
    ScopedTestEnv int8_env(kInt8Products, "1");
    auto built = nan_graph.Build();
    ASSERT_FALSE(built.HasValue());
    EXPECT_THAT(built.Error().Message(), HasSubstr("weights_fp8"));
    EXPECT_THAT(built.Error().Message(), HasSubstr("NaN"));
  }
}

// H4 (LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV, default on, =0 rolls back):
// converts constant FLOAT32 CONV_2D filter/bias to FP16 on the host under
// diffusion + FP32/BF16 activations (plan bytes shrink by ~half the filter
// bytes vs =0); unset is byte-identical to =1; FP16 activation mode ignores it;
// a downstream FC still builds cleanly.
TEST(FluxLoweringBuildTest, Fp16ConvBuildsAtHalfWeightSize) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ConvolutionGraph graph(/*size=*/16, /*in_channels=*/256,
                         /*out_channels=*/256);
  const int64_t fp32_filter_bytes = 256 * 9 * 256 * sizeof(float);

  ScopedTestEnv act_env(kActivations, nullptr);
  std::vector<uint8_t> unset_plan;
  {
    ScopedTestEnv conv_env(kFp16Conv, nullptr);
    ASSERT_TRUE(graph.ConvolutionSupported());
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    unset_plan = std::move(built->engine);
  }
  {
    ScopedTestEnv conv_env(kFp16Conv, "1");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(built->engine, unset_plan);
  }
  std::vector<uint8_t> off_plan;
  {
    ScopedTestEnv conv_env(kFp16Conv, "0");
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    off_plan = std::move(built->engine);
    EXPECT_LT(static_cast<int64_t>(unset_plan.size()) + fp32_filter_bytes / 4,
              static_cast<int64_t>(off_plan.size()))
        << "fp16_conv_bytes=" << unset_plan.size()
        << " fp32_conv_bytes=" << off_plan.size();
  }

  // Output returns to FP32: a downstream FC builds cleanly by default.
  {
    ConvolutionGraph with_fc(/*size=*/32, /*in_channels=*/32,
                             /*out_channels=*/512,
                             /*fully_connected_units=*/64);
    ScopedTestEnv conv_env(kFp16Conv, nullptr);
    auto built = with_fc.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  }

  // BF16 activation mode engages default-on FP16_CONV (explicit FP16
  // filter/bias vs BF16-narrowed FP32 filter, still ~half the FP32 plan size);
  // FP16 activation mode ignores it.
  {
    ScopedTestEnv bf16_act(kActivations, "bf16");
    std::vector<uint8_t> bf16_off;
    {
      ScopedTestEnv conv_env(kFp16Conv, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      bf16_off = std::move(built->engine);
    }
    ScopedTestEnv conv_env(kFp16Conv, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_NE(built->engine, bf16_off);
    EXPECT_LT(static_cast<int64_t>(built->engine.size()) +
                  fp32_filter_bytes / 4,
              static_cast<int64_t>(off_plan.size()));
  }
  {
    ScopedTestEnv fp16_act(kActivations, "1");
    std::vector<uint8_t> fp16_off;
    {
      ScopedTestEnv conv_env(kFp16Conv, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      fp16_off = std::move(built->engine);
    }
    ScopedTestEnv conv_env(kFp16Conv, nullptr);
    auto built = graph.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(built->engine, fp16_off);
  }
}

constexpr EmbeddingTableKind kEmbeddingTableKinds[] = {
    EmbeddingTableKind::kFloat32, EmbeddingTableKind::kInt8PerTensor,
    EmbeddingTableKind::kInt8PerRow};

// M1: EMBEDDING_LOOKUP over a FLOAT32 table, an INT8 table with one scale and
// an INT8 table with a scale per row (one of them 0) builds under the
// diffusion policy in every activation mode, out of TensorRT layers alone:
// this test has no GPU.
TEST(FluxLoweringBuildTest, EmbeddingLookupBuildsInEveryActivationMode) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  for (const EmbeddingTableKind kind : kEmbeddingTableKinds) {
    EmbeddingLookupVariant variant;
    if (kind == EmbeddingTableKind::kInt8PerRow) {
      variant.zero_scale_row = 9;
    }
    EmbeddingLookupGraph graph(/*n=*/8, /*rows=*/64, /*columns=*/16, kind,
                               variant);
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE(std::string(EmbeddingTableKindName(kind)) +
                   ", activations " + Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
      EXPECT_EQ(built->input_names.size(), 1u);
      EXPECT_EQ(built->output_names.size(), 1u);
    }
  }
  // A table whose columns are not a multiple of four, one row, one id.
  for (const EmbeddingTableKind kind : kEmbeddingTableKinds) {
    SCOPED_TRACE(EmbeddingTableKindName(kind));
    ScopedTestEnv activation_mode(kActivations, nullptr);
    EmbeddingLookupGraph odd(/*n=*/3, /*rows=*/5, /*columns=*/7, kind);
    ASSERT_TRUE(odd.Supported());
    auto built = odd.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EmbeddingLookupGraph one(/*n=*/1, /*rows=*/1, /*columns=*/1, kind);
    ASSERT_TRUE(one.Supported());
    auto built_one = one.Build();
    ASSERT_TRUE(built_one.HasValue()) << built_one.Error().Message();
  }
}

// The plan holds an INT8 table once, as FP16 integers (two bytes per
// element), and no FP32 copy of it: [4096, 2560] with a scale per row and 256
// ids, the shape of a text encoder's token embedding with fewer rows.
TEST(FluxLoweringBuildTest, EmbeddingLookupInt8TableIsFp16InThePlan) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  constexpr int32_t kIds = 256;
  constexpr int32_t kRows = 4096;
  constexpr int32_t kColumns = 2560;
  const size_t elements = static_cast<size_t>(kRows) * kColumns;
  for (const EmbeddingTableKind kind :
       {EmbeddingTableKind::kInt8PerRow, EmbeddingTableKind::kInt8PerTensor}) {
    EmbeddingLookupGraph graph(kIds, kRows, kColumns, kind);
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE(std::string(EmbeddingTableKindName(kind)) +
                   ", activations " + Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      ASSERT_TRUE(graph.Supported());
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      std::printf(
          "FLUX_BUILD_CHECK case=\"embedding_lookup %s act=%s\" "
          "plan_bytes=%zu table_elements=%zu\n",
          EmbeddingTableKindName(kind), Printable(activations).c_str(),
          built->engine.size(), elements);
      std::fflush(stdout);
      EXPECT_GE(built->engine.size(), 2 * elements);
      EXPECT_LE(built->engine.size(), 2 * elements + elements / 4);
    }
  }
  // A FLOAT32 table is in the plan as it is.
  EmbeddingLookupGraph float_graph(kIds, /*rows=*/1024, /*columns=*/1024,
                                   EmbeddingTableKind::kFloat32);
  ScopedTestEnv activation_mode(kActivations, nullptr);
  ASSERT_TRUE(float_graph.Supported());
  auto built = float_graph.Build();
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  const size_t float_bytes = size_t{1024} * 1024 * sizeof(float);
  EXPECT_GE(built->engine.size(), float_bytes);
  EXPECT_LE(built->engine.size(), float_bytes + float_bytes / 4);
}

// Every other policy keeps its answer: no INT8 table, and a FLOAT32 table as
// the row gather plugin takes it (columns a multiple of four).
TEST(FluxLoweringBuildTest, EmbeddingLookupIsLayersUnderDiffusionOnly) {
  for (const char* activations : kActivationModes) {
    ScopedTestEnv activation_mode(kActivations, activations);
    for (const char* policy : {static_cast<const char*>(nullptr), "", "all",
                               "safe", "gemma4", "qwen3_5"}) {
      SCOPED_TRACE("policy " + Printable(policy) + ", activations " +
                   Printable(activations));
      ScopedTestEnv partition_policy(kPolicy, policy);
      for (const EmbeddingTableKind kind : {EmbeddingTableKind::kInt8PerTensor,
                                            EmbeddingTableKind::kInt8PerRow}) {
        SCOPED_TRACE(EmbeddingTableKindName(kind));
        EmbeddingLookupGraph graph(/*n=*/8, /*rows=*/64, /*columns=*/16, kind);
        EXPECT_FALSE(graph.Supported());
      }
      EmbeddingLookupGraph plugin_form(/*n=*/8, /*rows=*/64, /*columns=*/16,
                                       EmbeddingTableKind::kFloat32);
      EXPECT_TRUE(plugin_form.Supported());
      EmbeddingLookupGraph odd_columns(/*n=*/8, /*rows=*/64, /*columns=*/6,
                                       EmbeddingTableKind::kFloat32);
      EXPECT_FALSE(odd_columns.Supported());
    }
  }
  // One graph through a change of policy and back: the policy of the moment
  // decides.
  ScopedTestEnv no_policy(kPolicy, nullptr);
  EmbeddingLookupGraph int8_graph(/*n=*/8, /*rows=*/64, /*columns=*/16,
                                  EmbeddingTableKind::kInt8PerRow);
  EmbeddingLookupGraph odd_columns(/*n=*/8, /*rows=*/64, /*columns=*/6,
                                   EmbeddingTableKind::kFloat32);
  EXPECT_FALSE(int8_graph.Supported());
  EXPECT_FALSE(odd_columns.Supported());
  {
    ScopedTestEnv partition_policy(kPolicy, "diffusion");
    EXPECT_TRUE(int8_graph.Supported());
    EXPECT_TRUE(odd_columns.Supported());
  }
  EXPECT_FALSE(int8_graph.Supported());
  EXPECT_FALSE(odd_columns.Supported());
}

// Tables the diffusion policy does not take: scales along the columns, a zero
// point that is not 0, INT4.
TEST(FluxLoweringBuildTest, EmbeddingLookupDeclinesOtherTables) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  for (const char* activations : kActivationModes) {
    SCOPED_TRACE("activations " + Printable(activations));
    ScopedTestEnv activation_mode(kActivations, activations);
    {
      EmbeddingLookupVariant variant;
      variant.scales_along_columns = true;
      // With as many columns as rows, only the axis tells the scales apart.
      for (const int32_t columns : {16, 64}) {
        SCOPED_TRACE(columns);
        EmbeddingLookupGraph graph(/*n=*/8, /*rows=*/64, columns,
                                   EmbeddingTableKind::kInt8PerRow, variant);
        EXPECT_FALSE(graph.Supported());
      }
    }
    for (const EmbeddingTableKind kind : {EmbeddingTableKind::kInt8PerTensor,
                                          EmbeddingTableKind::kInt8PerRow}) {
      SCOPED_TRACE(EmbeddingTableKindName(kind));
      EmbeddingLookupVariant variant;
      variant.zero_point = 3;
      EmbeddingLookupGraph graph(/*n=*/8, /*rows=*/64, /*columns=*/16, kind,
                                 variant);
      EXPECT_FALSE(graph.Supported());
    }
    {
      EmbeddingLookupVariant variant;
      variant.int4 = true;
      EmbeddingLookupGraph graph(/*n=*/8, /*rows=*/64, /*columns=*/16,
                                 EmbeddingTableKind::kInt8PerTensor, variant);
      EXPECT_FALSE(graph.Supported());
    }
    // The forms next to them are taken.
    EmbeddingLookupGraph taken(/*n=*/8, /*rows=*/64, /*columns=*/16,
                               EmbeddingTableKind::kInt8PerRow);
    EXPECT_TRUE(taken.Supported());
  }
}

// The ONE_HOT -> BATCH_MATMUL row lookup of the other policies builds from the
// layers it shares with the diffusion EMBEDDING_LOOKUP, under every policy and
// in every activation mode, and one graph builds one plan each time. The
// lines it prints (size and fingerprint of each plan) are for comparing two
// builds of this test: a change that is not meant to alter this lowering
// leaves them as they were.
TEST(FluxLoweringBuildTest, OneHotTableLookupBuildsTheSamePlan) {
  for (const OneHotTableForm form :
       {OneHotTableForm::kFloat32, OneHotTableForm::kInt8PerTensor,
        OneHotTableForm::kInt8PerColumn}) {
    OneHotTableLookupGraph graph(/*n=*/16, /*depth=*/64, /*columns=*/24, form);
    for (const char* policy :
         {static_cast<const char*>(nullptr), "all", "diffusion"}) {
      ScopedTestEnv partition_policy(kPolicy, policy);
      for (const char* activations : kActivationModes) {
        const std::string label = std::string(OneHotTableFormName(form)) +
                                  " policy=" + Printable(policy) +
                                  " act=" + Printable(activations);
        SCOPED_TRACE(label);
        ScopedTestEnv activation_mode(kActivations, activations);
        ASSERT_TRUE(graph.AllOpsSupported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_FALSE(built->engine.empty());
        auto again = graph.Build();
        ASSERT_TRUE(again.HasValue()) << again.Error().Message();
        EXPECT_EQ(again->engine, built->engine);
        std::printf(
            "FLUX_BUILD_CHECK case=\"one_hot_lookup %s\" "
            "plan_bytes=%zu plan_fnv1a=%016llx\n",
            label.c_str(), built->engine.size(),
            static_cast<unsigned long long>(PlanFingerprint(built->engine)));
        std::fflush(stdout);
      }
    }
  }
}

// The values of LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS a test builds
// with: unset, off, on.
constexpr const char* kIslandsValues[] = {nullptr, "0", "1"};

struct ResnetBlockCase {
  const char* name;
  int32_t in_channels;
  ResnetBlockOptions options;
};

std::vector<ResnetBlockCase> ResnetBlockCases() {
  std::vector<ResnetBlockCase> cases;
  cases.push_back({"export form", 32, {}});
  ResnetBlockOptions keeps_dims;
  keeps_dims.variance_keeps_dims = true;
  cases.push_back({"variance keeps dims", 32, keeps_dims});
  ResnetBlockOptions upsample_nchw;
  upsample_nchw.upsample = true;
  upsample_nchw.nchw_output = true;
  cases.push_back({"upsample to nchw", 32, upsample_nchw});
  // The norm reads the input of the graph, and the residual adds it: an FP32
  // value next to the FP16 result of the convolution.
  ResnetBlockOptions no_stem;
  no_stem.stem_convolution = false;
  cases.push_back({"no stem", 128, no_stem});
  return cases;
}

// W1a (LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS, default ON, =0 rolls
// back): the residual block of an image decoder at [1, 64, 64, 128] with 32
// groups, its group norm written op by op, builds with the variable unset,
// "0" and "1" in every activation mode. Unset and "1" build the same plan;
// with FP32 activations "0" rolls back to another; with 16-bit activations the
// variable changes nothing.
TEST(FluxLoweringBuildTest, Fp16IslandsResnetBlockBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  for (const ResnetBlockCase& c : ResnetBlockCases()) {
    ResnetBlockGraph graph(/*size=*/64, c.in_channels, /*channels=*/128,
                           /*groups=*/32, c.options);
    for (const char* activations : kActivationModes) {
      ScopedTestEnv activation_mode(kActivations, activations);
      std::vector<std::vector<uint8_t>> plans;
      for (const char* islands : kIslandsValues) {
        const std::string label = std::string(c.name) +
                                  " act=" + Printable(activations) +
                                  " islands=" + Printable(islands);
        SCOPED_TRACE(label);
        ScopedTestEnv islands_env(kFp16Islands, islands);
        ASSERT_TRUE(graph.AllOpsSupported());
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_EQ(built->input_names.size(), 1u);
        EXPECT_EQ(built->output_names.size(), 1u);
        std::printf(
            "FLUX_BUILD_CHECK case=\"resnet_block %s\" "
            "plan_bytes=%zu plan_fnv1a=%016llx\n",
            label.c_str(), built->engine.size(),
            static_cast<unsigned long long>(PlanFingerprint(built->engine)));
        std::fflush(stdout);
        plans.push_back(std::move(built->engine));
      }
      SCOPED_TRACE(std::string(c.name) + " act=" + Printable(activations));
      ASSERT_EQ(plans.size(), 3u);
      // Unset and "1" build the same plan (default ON).
      EXPECT_EQ(plans[0], plans[2]);
      const bool fp32_activations =
          activations == nullptr || std::string(activations) == "0";
      if (fp32_activations) {
        EXPECT_NE(plans[1], plans[0]);
      } else {
        EXPECT_EQ(plans[1], plans[0]);
      }
    }
  }
}

// FP16 islands engage only in a graph with a convolution that computes in
// FP16: a norm and SiLU without one, the graphs of a transformer, and every
// graph with LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_CONV=0 build the plan they
// build without the variable.
TEST(FluxLoweringBuildTest, Fp16IslandsNeedAnFp16Convolution) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ResnetBlockOptions no_convolution;
  no_convolution.stem_convolution = false;
  no_convolution.convolution = false;
  ResnetBlockGraph norm_only(/*size=*/32, /*in_channels=*/64, /*channels=*/64,
                             /*groups=*/32, no_convolution);
  ResnetBlockGraph block(/*size=*/32, /*in_channels=*/32, /*channels=*/64,
                         /*groups=*/32);
  SquaredDifferenceGraph squared_difference(/*tokens=*/256, /*channels=*/3072);
  Int8PerChannelFullyConnectedGraph fully_connected(/*tokens=*/16, /*rows=*/64,
                                                    /*columns=*/64);
  const auto build = [](auto& graph, const char* islands) {
    ScopedTestEnv islands_env(kFp16Islands, islands);
    auto built = graph.Build();
    EXPECT_TRUE(built.HasValue());
    return built.HasValue() ? std::move(built->engine) : std::vector<uint8_t>();
  };
  for (const char* activations : kActivationModes) {
    SCOPED_TRACE("activations " + Printable(activations));
    ScopedTestEnv activation_mode(kActivations, activations);
    ASSERT_TRUE(norm_only.AllOpsSupported());
    EXPECT_EQ(build(norm_only, "0"), build(norm_only, nullptr));
    EXPECT_EQ(build(squared_difference, "0"),
              build(squared_difference, nullptr));
    EXPECT_EQ(build(fully_connected, "0"), build(fully_connected, nullptr));
    {
      // With FP32 convolutions there is no FP16 island to extend.
      ScopedTestEnv conv_env(kFp16Conv, "0");
      const std::vector<uint8_t> unset = build(block, nullptr);
      ASSERT_FALSE(unset.empty());
      EXPECT_EQ(build(block, "0"), unset);
    }
  }
}

// A norm whose SUB, square, ADD of epsilon or apply states a fused activation
// is not a norm core: it lowers op by op, each op with its activation, with
// FP16 islands as without. The plans tell: with the activation taken for no
// activation, the block would build the plan of the block without one.
TEST(FluxLoweringBuildTest, Fp16IslandsKeepTheFusedActivationsOfANorm) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activation_mode(kActivations, nullptr);
  using NormActivation = ResnetBlockOptions::NormActivation;
  const auto build = [](NormActivation norm_activation, const char* islands) {
    ResnetBlockOptions options;
    options.norm_activation = norm_activation;
    ResnetBlockGraph graph(/*size=*/16, /*in_channels=*/16, /*channels=*/32,
                           /*groups=*/8, options);
    ScopedTestEnv islands_env(kFp16Islands, islands);
    EXPECT_TRUE(graph.AllOpsSupported());
    auto built = graph.Build();
    EXPECT_TRUE(built.HasValue());
    return built.HasValue() ? std::move(built->engine) : std::vector<uint8_t>();
  };
  const std::vector<uint8_t> plain_off = build(NormActivation::kNone, "0");
  const std::vector<uint8_t> plain_islands =
      build(NormActivation::kNone, nullptr);
  ASSERT_FALSE(plain_off.empty());
  ASSERT_FALSE(plain_islands.empty());
  EXPECT_EQ(build(NormActivation::kNone, "1"), plain_islands);
  EXPECT_NE(plain_islands, plain_off);
  struct Case {
    const char* name;
    NormActivation norm_activation;
  };
  const Case cases[] = {
      {"RELU on the SUB", NormActivation::kSubRelu},
      {"RELU6 on the square", NormActivation::kSquareRelu6},
      {"RELU6 on the ADD of epsilon", NormActivation::kEpsilonAddRelu6},
      {"RELU on the apply", NormActivation::kApplyRelu},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    const std::vector<uint8_t> off = build(c.norm_activation, "0");
    const std::vector<uint8_t> islands = build(c.norm_activation, nullptr);
    std::printf(
        "FLUX_BUILD_CHECK case=\"norm with %s\" off_bytes=%zu "
        "off_fnv1a=%016llx islands_bytes=%zu islands_fnv1a=%016llx\n",
        c.name, off.size(),
        static_cast<unsigned long long>(PlanFingerprint(off)), islands.size(),
        static_cast<unsigned long long>(PlanFingerprint(islands)));
    std::fflush(stdout);
    ASSERT_FALSE(off.empty());
    ASSERT_FALSE(islands.empty());
    // The activation is in the plan, with islands off and on.
    EXPECT_NE(off, plain_off);
    EXPECT_NE(islands, plain_islands);
    // The convolutions of the block still give island values.
    EXPECT_NE(islands, off);
  }
}

// Only a FLOAT32 result is an island value. A convolution whose result the
// model states as BFLOAT16 does not engage FP16 islands on its own, and in a
// graph that another convolution engages it keeps its result type.
TEST(FluxLoweringBuildTest, Fp16IslandsAreOfFloat32ResultsOnly) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ConvolutionGraph bf16_result(/*size=*/8, /*in_channels=*/16,
                               /*out_channels=*/16,
                               /*fully_connected_units=*/0,
                               kLiteRtElementTypeBFloat16);
  ResnetBlockOptions bf16_tail;
  bf16_tail.residual = false;
  bf16_tail.bfloat16_convolution_result = true;
  ResnetBlockGraph block(/*size=*/16, /*in_channels=*/16, /*channels=*/32,
                         /*groups=*/8, bf16_tail);
  for (const char* activations : kActivationModes) {
    SCOPED_TRACE("activations " + Printable(activations));
    ScopedTestEnv activation_mode(kActivations, activations);
    ASSERT_TRUE(bf16_result.ConvolutionSupported());
    std::vector<uint8_t> off;
    {
      ScopedTestEnv islands_env(kFp16Islands, "0");
      auto built = bf16_result.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      off = std::move(built->engine);
    }
    {
      ScopedTestEnv islands_env(kFp16Islands, nullptr);
      auto built = bf16_result.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, off);
    }
    // The stem convolution engages FP16 islands; the last convolution gives
    // BFLOAT16 either way. What type the engine's output has can be read on
    // a GPU only; here the two plans build.
    ASSERT_TRUE(block.AllOpsSupported());
    for (const char* islands : {"0", static_cast<const char*>(nullptr)}) {
      ScopedTestEnv islands_env(kFp16Islands, islands);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
    }
  }
}

// Every other policy ignores the variable.
TEST(FluxLoweringBuildTest, Fp16IslandsAreOfTheDiffusionPolicyOnly) {
  ResnetBlockGraph block(/*size=*/32, /*in_channels=*/32, /*channels=*/64,
                         /*groups=*/32);
  for (const char* policy : {static_cast<const char*>(nullptr), "all"}) {
    ScopedTestEnv partition_policy(kPolicy, policy);
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE("policy " + Printable(policy) + ", activations " +
                   Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      std::vector<uint8_t> off;
      {
        ScopedTestEnv islands_env(kFp16Islands, "0");
        auto built = block.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        off = std::move(built->engine);
      }
      ScopedTestEnv islands_env(kFp16Islands, nullptr);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, off);
    }
  }
}

// W1b (LITERT_NVIDIA_TENSORRT_DIFFUSION_NCHW_TWINS, a candidate, default off):
// the residual block builds with the variable unset, "0" and "1", alone and
// with FP16 islands, in every activation mode. Unset and "0" build the same
// plan; with FP32 activations "1" builds another one, and another one again
// with FP16 islands; with 16-bit activations neither variable changes
// anything. One of the blocks swaps the halves of the image between the SiLU
// and the convolution, with SLICE and CONCATENATION on twins.
TEST(FluxLoweringBuildTest, NchwTwinsResnetBlockBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  std::vector<ResnetBlockCase> cases = ResnetBlockCases();
  ResnetBlockOptions swap_halves;
  swap_halves.swap_halves = true;
  cases.push_back({"swap halves", 32, swap_halves});
  ResnetBlockOptions swap_upsample;
  swap_upsample.swap_halves = true;
  swap_upsample.upsample = true;
  cases.push_back({"swap halves and upsample", 32, swap_upsample});
  for (const ResnetBlockCase& c : cases) {
    ResnetBlockGraph graph(/*size=*/64, c.in_channels, /*channels=*/128,
                           /*groups=*/32, c.options);
    for (const char* activations : kActivationModes) {
      ScopedTestEnv activation_mode(kActivations, activations);
      const bool fp32_activations =
          activations == nullptr || std::string(activations) == "0";
      // The plans for twins unset, "0" and "1": without islands (=0), then
      // with default islands (unset).
      std::vector<std::vector<uint8_t>> plans;
      for (const char* islands : {"0", static_cast<const char*>(nullptr)}) {
        ScopedTestEnv islands_env(kFp16Islands, islands);
        for (const char* twins : kIslandsValues) {
          const std::string label =
              std::string(c.name) + " act=" + Printable(activations) +
              " islands=" + Printable(islands) + " twins=" + Printable(twins);
          SCOPED_TRACE(label);
          ScopedTestEnv twins_env(kNchwTwins, twins);
          ASSERT_TRUE(graph.AllOpsSupported());
          auto built = graph.Build();
          ASSERT_TRUE(built.HasValue()) << built.Error().Message();
          EXPECT_EQ(built->input_names.size(), 1u);
          EXPECT_EQ(built->output_names.size(), 1u);
          std::printf(
              "FLUX_BUILD_CHECK case=\"resnet_block %s\" "
              "plan_bytes=%zu plan_fnv1a=%016llx\n",
              label.c_str(), built->engine.size(),
              static_cast<unsigned long long>(PlanFingerprint(built->engine)));
          std::fflush(stdout);
          plans.push_back(std::move(built->engine));
        }
      }
      SCOPED_TRACE(std::string(c.name) + " act=" + Printable(activations));
      ASSERT_EQ(plans.size(), 6u);
      // kIslandsValues = {nullptr, "0", "1"}: on a batch-1 FP16-conv graph,
      // unset defaults to ON (= "1") while "0" forces OFF.
      EXPECT_EQ(plans[0], plans[2]);
      EXPECT_EQ(plans[3], plans[5]);
      if (fp32_activations) {
        EXPECT_NE(plans[1], plans[0]);
        EXPECT_NE(plans[4], plans[3]);
        EXPECT_NE(plans[3], plans[0]);
      } else {
        for (size_t i = 1; i < plans.size(); ++i) {
          EXPECT_EQ(plans[i], plans[0]) << i;
        }
      }
    }
  }
}

// Under NCHW twins a TRANSPOSE between the layouts adds no layer, so one
// TensorRT tensor can stand for several tensors of the model: here two
// outputs are the input of the graph itself. Each output of the engine still
// has a tensor and a name of its own, alone and with FP16 islands.
TEST(FluxLoweringBuildTest, NchwTwinsGiveEachOutputItsOwnTensor) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activation_mode(kActivations, nullptr);
  LayoutAliasGraph graph(/*size=*/8, /*channels=*/16);
  std::vector<uint8_t> off;
  for (const char* islands : {"0", static_cast<const char*>(nullptr)}) {
    ScopedTestEnv islands_env(kFp16Islands, islands);
    for (const char* twins : kIslandsValues) {
      SCOPED_TRACE("islands " + Printable(islands) + ", twins " +
                   Printable(twins));
      ScopedTestEnv twins_env(kNchwTwins, twins);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_FALSE(built->engine.empty());
      EXPECT_EQ(built->input_names.size(), 1u);
      ASSERT_EQ(built->output_names.size(), 3u);
      EXPECT_NE(built->output_names[0], built->output_names[1]);
      EXPECT_NE(built->output_names[0], built->output_names[2]);
      EXPECT_NE(built->output_names[1], built->output_names[2]);
      // A plan holds the names of its inputs and outputs: a tensor that was
      // given a second name would have lost the first.
      const auto in_plan = [&built](const std::string& name) {
        return std::search(built->engine.begin(), built->engine.end(),
                           name.begin(), name.end()) != built->engine.end();
      };
      EXPECT_TRUE(in_plan(built->input_names[0])) << built->input_names[0];
      for (const std::string& name : built->output_names) {
        EXPECT_TRUE(in_plan(name)) << name;
      }
      if (islands != nullptr && std::string(islands) == "0" &&
          twins != nullptr && std::string(twins) == "0") {
        off = built->engine;
      } else if (twins == nullptr || std::string(twins) == "1") {
        if (!off.empty()) {
          EXPECT_NE(built->engine, off);
        }
      }
    }
  }
}

// A one-element constant of rank above 4 raises the result rank past 4, so
// the elementwise op must leave NCHW twins rather than placing a rank-5 tensor
// into the twin map (where a 4-axis transpose back to NHWC would fail).
TEST(FluxLoweringBuildTest, NchwTwinsLeaveHigherRankBroadcastInNhwc) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activation_mode(kActivations, nullptr);
  for (const bool constant_first : {false, true}) {
    ConvRankFiveBroadcastGraph graph(/*size=*/8, /*channels=*/16,
                                     constant_first);
    ASSERT_TRUE(graph.AllOpsSupported());
    for (const char* islands : {"0", static_cast<const char*>(nullptr)}) {
      ScopedTestEnv islands_env(kFp16Islands, islands);
      std::vector<uint8_t> unset;
      for (const char* twins : kIslandsValues) {
        SCOPED_TRACE(std::string(constant_first ? "const_lhs" : "const_rhs") +
                     " islands=" + Printable(islands) +
                     " twins=" + Printable(twins));
        ScopedTestEnv twins_env(kNchwTwins, twins);
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_FALSE(built->engine.empty());
        EXPECT_EQ(built->input_names.size(), 1u);
        EXPECT_EQ(built->output_names.size(), 1u);
        if (twins == nullptr) {
          unset = std::move(built->engine);
        } else if (std::string(twins) == "1") {
          EXPECT_EQ(built->engine, unset);
        }
      }
    }
  }
}

// NCHW twins engage only in a graph with a convolution, under the diffusion
// policy.
TEST(FluxLoweringBuildTest, NchwTwinsNeedAConvolutionAndTheDiffusionPolicy) {
  ResnetBlockOptions no_convolution;
  no_convolution.stem_convolution = false;
  no_convolution.convolution = false;
  ResnetBlockGraph norm_only(/*size=*/32, /*in_channels=*/64, /*channels=*/64,
                             /*groups=*/32, no_convolution);
  ResnetBlockGraph block(/*size=*/32, /*in_channels=*/32, /*channels=*/64,
                         /*groups=*/32);
  SquaredDifferenceGraph squared_difference(/*tokens=*/256, /*channels=*/3072);
  const auto build = [](auto& graph, const char* twins) {
    ScopedTestEnv twins_env(kNchwTwins, twins);
    auto built = graph.Build();
    EXPECT_TRUE(built.HasValue());
    return built.HasValue() ? std::move(built->engine) : std::vector<uint8_t>();
  };
  {
    ScopedTestEnv policy(kPolicy, "diffusion");
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE("activations " + Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      EXPECT_EQ(build(norm_only, "1"), build(norm_only, nullptr));
      EXPECT_EQ(build(squared_difference, "1"),
                build(squared_difference, nullptr));
    }
    // FP32 convolutions (FP16_CONV=0) keep twins off by default (unset == "0")
    // while "=1" still forces twins on.
    ScopedTestEnv activation_mode(kActivations, nullptr);
    ScopedTestEnv conv_env(kFp16Conv, "0");
    const std::vector<uint8_t> unset = build(block, nullptr);
    ASSERT_FALSE(unset.empty());
    EXPECT_EQ(build(block, "0"), unset);
    EXPECT_NE(build(block, "1"), unset);
  }
  for (const char* policy : {static_cast<const char*>(nullptr), "all"}) {
    ScopedTestEnv partition_policy(kPolicy, policy);
    for (const char* activations : kActivationModes) {
      SCOPED_TRACE("policy " + Printable(policy) + ", activations " +
                   Printable(activations));
      ScopedTestEnv activation_mode(kActivations, activations);
      const std::vector<uint8_t> unset = build(block, nullptr);
      ASSERT_FALSE(unset.empty());
      EXPECT_EQ(build(block, "0"), unset);
      EXPECT_EQ(build(block, "1"), unset);
    }
  }
}

// V2: unset NCHW_TWINS engages on FP16-conv subgraphs without frame
// re-indexing (including batch > 1 with channel-only slice/concat), and stays
// off by default on subgraphs with axis-0 rank-4 float SLICE or CONCATENATION
// whose input or output batch > 1 (where "=1" still forces twins on).
TEST(FluxLoweringBuildTest, NchwTwinsDefaultSkipsFrameReindexing) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  using Mode = litert::nvidia::flux_test::FramesAsBatchConvGraph::Mode;
  struct Case {
    const char* name;
    int32_t batch;
    Mode mode;
    bool expect_auto_on;
  };
  const Case cases[] = {
      {"axis0_slice_concat_b2", 2, Mode::kSliceAndConcatAxis0, false},
      {"axis0_slice_only_b2", 2, Mode::kSliceOnlyAxis0, false},
      {"axis0_concat_only_b1_to_b2", 1, Mode::kConcatOnlyAxis0, false},
      {"channel_slice_concat_b2", 2, Mode::kChannelSliceAndConcat, true},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    litert::nvidia::flux_test::FramesAsBatchConvGraph graph(
        c.batch, /*size=*/8, /*channels=*/16, c.mode);
    std::vector<uint8_t> plan_unset;
    std::vector<uint8_t> plan_off;
    std::vector<uint8_t> plan_on;
    {
      ScopedTestEnv twins(kNchwTwins, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_unset = std::move(built->engine);
    }
    {
      ScopedTestEnv twins(kNchwTwins, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_off = std::move(built->engine);
    }
    {
      ScopedTestEnv twins(kNchwTwins, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_on = std::move(built->engine);
    }
    EXPECT_NE(plan_on, plan_off) << c.name;
    if (c.expect_auto_on) {
      EXPECT_EQ(plan_unset, plan_on) << c.name;
      EXPECT_NE(plan_unset, plan_off) << c.name;
    } else {
      EXPECT_EQ(plan_unset, plan_off) << c.name;
      EXPECT_NE(plan_unset, plan_on) << c.name;
    }
    std::printf(
        "FLUX_BUILD_CHECK case=\"frame_reidx %s twins=<unset>\" "
        "plan_bytes=%zu fingerprint=%016llx\n",
        c.name, plan_unset.size(),
        static_cast<unsigned long long>(PlanFingerprint(plan_unset)));
    std::fflush(stdout);
  }
}

// The block of diffusion_block_bench_gpu_test at a small size: one block of
// a single-stream diffusion transformer, rebuilt op for op from an export.
// With each form of its weights, one block and two blocks in a graph have
// the ops of the export and build under each environment the bench sets. The
// products of the static Q/DQ form that share a pair (q, k, v and MLP-in)
// are what LITERT_NVIDIA_TENSORRT_DIFFUSION_FP8_QDQ_SHARED is for: it changes
// that plan and no other.
TEST(FluxLoweringBuildTest, SingleStreamBlockBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv shift_env(kGemmShift, nullptr);
  ScopedTestEnv shared_env(kFp8QdqShared, nullptr);
  ScopedTestEnv dyn_env(kFp8DynamicInputs, nullptr);
  constexpr char kMaxAuxStreams[] = "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS";
  ScopedTestEnv aux_env(kMaxAuxStreams, nullptr);

  // The ops of two blocks of the export, without those of the weight form.
  const std::map<LiteRtOpCode, size_t> two_blocks = {
      {kLiteRtOpCodeTflAdd, 30},          {kLiteRtOpCodeTflBatchMatmul, 4},
      {kLiteRtOpCodeTflConcatenation, 6}, {kLiteRtOpCodeTflFullyConnected, 12},
      {kLiteRtOpCodeTflLogistic, 2},      {kLiteRtOpCodeTflMean, 12},
      {kLiteRtOpCodeTflMul, 52},          {kLiteRtOpCodeTflReshape, 42},
      {kLiteRtOpCodeTflRsqrt, 8},         {kLiteRtOpCodeTflSlice, 22},
      {kLiteRtOpCodeTflSoftmax, 2},       {kLiteRtOpCodeTflSub, 8},
      {kLiteRtOpCodeTflTranspose, 8},
  };
  struct Set {
    const char* name;
    const char* variable;
    const char* value;
    // Non-nullopt when the set should change only that weight kind.
    std::optional<BlockWeightKind> target_kind;
  };
  const Set sets[] = {
      {"base", nullptr, nullptr, std::nullopt},
      {"aux0", kMaxAuxStreams, "0", std::nullopt},
      {"half", kActivations, "1", std::nullopt},
      {"shift0", kGemmShift, "0", std::nullopt},
      {"qdq_shared1", kFp8QdqShared, "1", BlockWeightKind::kFp8StaticQdq},
      {"qdq_shared2", kFp8QdqShared, "2", BlockWeightKind::kFp8StaticQdq},
      {"fp8_dyn0", kFp8DynamicInputs, "0", BlockWeightKind::kFp8PerRow},
      {"fp8_dyn2", kFp8DynamicInputs, "2", BlockWeightKind::kFp8PerRow},
  };

  for (const BlockWeightKind kind :
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow,
        BlockWeightKind::kFp8StaticQdq}) {
    SingleStreamBlockWeights weights(kind, /*heads=*/2, /*head_depth=*/16,
                                     /*blocks=*/2);
    for (const int32_t blocks : {1, 2}) {
      SCOPED_TRACE(std::string(BlockWeightKindName(kind)) + " x" +
                   std::to_string(blocks));
      SingleStreamBlockShape shape;
      shape.text_tokens = 6;
      shape.image_tokens = 10;
      shape.heads = 2;
      shape.head_depth = 16;
      shape.blocks = blocks;
      SingleStreamBlockGraph graph(shape, weights);
      ASSERT_TRUE(graph.AllOpsSupported());

      // 108 ops in the first block, 100 in a further one, and per product a
      // DEQUANTIZE of FLOAT16 weights, or per product input of the static
      // form a QUANTIZE and a DEQUANTIZE (three inputs a block).
      std::map<LiteRtOpCode, size_t> ops;
      for (const LiteRtOpCode code : graph.OpCodes()) {
        ++ops[code];
      }
      size_t expected_ops = blocks == 1 ? 108 : 208;
      std::map<LiteRtOpCode, size_t> expected = two_blocks;
      if (kind == BlockWeightKind::kFloat16) {
        expected_ops += 6 * blocks;
        expected[kLiteRtOpCodeTflDequantize] = 12;
      } else if (kind == BlockWeightKind::kFp8StaticQdq) {
        expected_ops += 6 * blocks;
        expected[kLiteRtOpCodeTflQuantize] = 6;
        expected[kLiteRtOpCodeTflDequantize] = 6;
      }
      EXPECT_EQ(graph.OpCodes().size(), expected_ops);
      if (blocks == 2) {
        EXPECT_EQ(ops, expected);
      }
      // The op codes in order, to set against a dump of an export.
      std::string sequence;
      for (const LiteRtOpCode code : graph.OpCodes()) {
        sequence += ' ';
        sequence += std::to_string(static_cast<int>(code));
      }
      std::printf(
          "FLUX_BLOCK_OPS case=\"single_stream_block %s x%d\" ops=%zu:%s\n",
          BlockWeightKindName(kind), blocks, graph.OpCodes().size(),
          sequence.c_str());

      std::vector<uint8_t> base;
      for (const Set& set : sets) {
        SCOPED_TRACE(set.name);
        std::optional<ScopedTestEnv> variable;
        if (set.variable != nullptr) {
          variable.emplace(set.variable, set.value);
        }
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        ASSERT_FALSE(built->engine.empty());
        EXPECT_EQ(built->input_names.size(), 7u);
        EXPECT_EQ(built->output_names.size(), 2u);
        std::printf(
            "FLUX_BUILD_CHECK case=\"single_stream_block %s x%d %s\" "
            "plan_bytes=%zu fingerprint=%016llx\n",
            BlockWeightKindName(kind), blocks, set.name, built->engine.size(),
            static_cast<unsigned long long>(PlanFingerprint(built->engine)));
        std::fflush(stdout);
        if (set.variable == nullptr) {
          base = std::move(built->engine);
        } else if (set.target_kind.has_value()) {
          if (kind == *set.target_kind) {
            EXPECT_NE(built->engine, base);
          } else {
            EXPECT_EQ(built->engine, base);
          }
        }
      }
    }
  }
}

// MAXIMUM(x [1, 1, N, C], 1e-5) -> LOG (vocoder clamped log): fully supported
// and builds cleanly under the diffusion policy with FP32 activations, alone
// and with the Wave-1 switches enabled.
TEST(FluxLoweringBuildTest, ClampedLogBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  ClampedLogGraph graph(/*width=*/64, /*channels=*/32, /*floor=*/1e-5f);
  ASSERT_TRUE(graph.AllOpsSupported());

  std::vector<uint8_t> base;
  for (const char* islands : {"0", static_cast<const char*>(nullptr)}) {
    for (const char* twins : {static_cast<const char*>(nullptr), "1"}) {
      SCOPED_TRACE("islands=" + Printable(islands) +
                   " twins=" + Printable(twins));
      ScopedTestEnv islands_env(kFp16Islands, islands);
      ScopedTestEnv twins_env(kNchwTwins, twins);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      ASSERT_FALSE(built->engine.empty());
      EXPECT_EQ(built->input_names.size(), 1u);
      EXPECT_EQ(built->output_names.size(), 1u);
      if (islands != nullptr && std::string(islands) == "0" &&
          twins == nullptr) {
        base = std::move(built->engine);
      } else {
        EXPECT_EQ(built->engine, base);
      }
    }
  }
}

// W1c: LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_RUNTIME_FC=1 lowers the decoder
// attention score product (runtime-weight rank-2 FLOAT32 FULLY_CONNECTED, no
// bias, no fused activation) in FP16 with GEMM_SHIFT on the weight operand.
TEST(FluxLoweringBuildTest, Fp16RuntimeFcDecoderAttentionBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv attn_env(kFp16Attention, nullptr);
  ScopedTestEnv shift_env(kGemmShift, nullptr);

  // Full decoder attention sequence: FC(runtime w) -> MUL(scale) -> SOFTMAX ->
  // RESHAPE -> BATCH_MATMUL.
  DecoderAttentionGraph attn(/*tokens=*/64, /*depth=*/64);
  ASSERT_TRUE(attn.AllOpsSupported());

  std::vector<uint8_t> unset_plan;
  {
    ScopedTestEnv env(kFp16RuntimeFc, nullptr);
    auto built = attn.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_FALSE(built->engine.empty());
    unset_plan = std::move(built->engine);
    std::printf(
        "FLUX_BUILD_CHECK case=\"decoder_attn runtime_fc=<unset>\" "
        "plan_bytes=%zu fingerprint=%016llx\n",
        unset_plan.size(),
        static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
    std::fflush(stdout);
  }
  // Unset is default ON (matches "1" and other non-zero values).
  for (const char* on : {"1", "2"}) {
    ScopedTestEnv env(kFp16RuntimeFc, on);
    auto built = attn.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    EXPECT_EQ(built->engine, unset_plan) << "runtime_fc=" << on;
  }
  // "0" rolls back to FP32 runtime-weight FC.
  std::vector<uint8_t> rollback_plan;
  {
    ScopedTestEnv env(kFp16RuntimeFc, "0");
    auto built = attn.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_FALSE(built->engine.empty());
    rollback_plan = std::move(built->engine);
    EXPECT_NE(rollback_plan, unset_plan);
    std::printf(
        "FLUX_BUILD_CHECK case=\"decoder_attn runtime_fc=0\" "
        "plan_bytes=%zu fingerprint=%016llx\n",
        rollback_plan.size(),
        static_cast<unsigned long long>(PlanFingerprint(rollback_plan)));
    std::fflush(stdout);
  }
  {
    ScopedTestEnv env(kFp16RuntimeFc, nullptr);
    ScopedTestEnv shift0(kGemmShift, "0");
    auto built = attn.Build();
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    ASSERT_FALSE(built->engine.empty());
    EXPECT_NE(built->engine, rollback_plan);
  }
  // FP16_ATTENTION=0 disables W1c too.
  {
    ScopedTestEnv attn_off(kFp16Attention, "0");
    std::vector<uint8_t> off_base;
    {
      ScopedTestEnv env(kFp16RuntimeFc, "0");
      auto built = attn.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      off_base = std::move(built->engine);
    }
    {
      ScopedTestEnv env(kFp16RuntimeFc, nullptr);
      auto built = attn.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, off_base);
    }
  }
  // 16-bit activations and non-diffusion policies are untouched.
  for (const char* act : {"1", "bf16"}) {
    ScopedTestEnv act_override(kActivations, act);
    std::vector<uint8_t> base_plan;
    {
      ScopedTestEnv env(kFp16RuntimeFc, "0");
      auto built = attn.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv env(kFp16RuntimeFc, nullptr);
      auto built = attn.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base_plan) << "act=" << act;
    }
  }
  {
    ScopedTestEnv other_policy(kPolicy, "all");
    std::vector<uint8_t> base_plan;
    {
      ScopedTestEnv env(kFp16RuntimeFc, "0");
      auto built = attn.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv env(kFp16RuntimeFc, nullptr);
      auto built = attn.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base_plan);
    }
  }
  // Negative graph forms: bias or fused activation on the runtime-weight FC
  // leaves the plan unchanged between unset and "0".
  for (const bool with_bias : {true, false}) {
    DecoderAttentionOptions opts;
    opts.scores_only = true;
    opts.with_bias = with_bias;
    opts.fused_activation = with_bias ? tflite::ActivationFunctionType_NONE
                                      : tflite::ActivationFunctionType_RELU;
    DecoderAttentionGraph neg(/*tokens=*/32, /*depth=*/32, opts);
    ASSERT_TRUE(neg.AllOpsSupported());
    std::vector<uint8_t> base_plan;
    {
      ScopedTestEnv env(kFp16RuntimeFc, "0");
      auto built = neg.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base_plan = std::move(built->engine);
    }
    {
      ScopedTestEnv env(kFp16RuntimeFc, nullptr);
      auto built = neg.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base_plan)
          << (with_bias ? "with_bias" : "with_relu");
    }
  }
}

// W1d: LITERT_NVIDIA_TENSORRT_DIFFUSION_GROUP_NORM defaults to native under
// FP16 islands; "core" rolls back and "native32" opts into FP32 normalization.
TEST(FluxLoweringBuildTest, GroupNormResnetBlockBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv islands_env(kFp16Islands, nullptr);

  struct GroupNormCase {
    const char* name;
    int32_t in_channels;
    int32_t channels;
    int32_t groups;
    ResnetBlockOptions options;
  };
  ResnetBlockOptions keeps_dims;
  keeps_dims.variance_keeps_dims = true;
  ResnetBlockOptions no_stem;
  no_stem.stem_convolution = false;
  ResnetBlockOptions upsample_nchw;
  upsample_nchw.upsample = true;
  upsample_nchw.nchw_output = true;
  const GroupNormCase cases[] = {
      {"export form", 32, 128, 32, {}},
      {"variance keeps dims", 32, 128, 32, keeps_dims},
      {"no stem", 128, 128, 32, no_stem},
      {"upsample nchw", 32, 128, 32, upsample_nchw},
      {"single group", 32, 64, 1, {}},
      {"instance groups", 32, 64, 64, {}},
  };

  for (const GroupNormCase& c : cases) {
    ResnetBlockGraph graph(/*size=*/32, c.in_channels, c.channels, c.groups,
                           c.options);
    ASSERT_TRUE(graph.AllOpsSupported()) << c.name;
    for (const char* twins : {"0", static_cast<const char*>(nullptr)}) {
      ScopedTestEnv twins_env(kNchwTwins, twins);
      std::vector<uint8_t> unset_plan;
      {
        ScopedTestEnv gn_env(kGroupNorm, nullptr);
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue())
            << c.name << ": " << built.Error().Message();
        ASSERT_FALSE(built->engine.empty());
        unset_plan = std::move(built->engine);
        std::printf(
            "FLUX_BUILD_CHECK case=\"group_norm %s twins=%s mode=<unset>\" "
            "plan_bytes=%zu fingerprint=%016llx\n",
            c.name, Printable(twins).c_str(), unset_plan.size(),
            static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
        std::fflush(stdout);
      }
      // "native" and unrecognized values (incl. removed stats) match unset.
      for (const char* def : {"native", "unknown", "stats"}) {
        ScopedTestEnv gn_env(kGroupNorm, def);
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue())
            << c.name << " mode=" << def << ": " << built.Error().Message();
        EXPECT_EQ(built->engine, unset_plan) << c.name << " mode=" << def;
      }
      // "core" (rollback) and "native32" (opt-in) build cleanly and differ
      // from "core" (and when the norm input is a kHALF island value from a
      // stem convolution, native32 also differs from native; without a stem
      // convolution the subgraph input is already kFLOAT so native ==
      // native32).
      std::vector<uint8_t> core_plan;
      for (const char* mode : {"core", "native32"}) {
        ScopedTestEnv gn_env(kGroupNorm, mode);
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue())
            << c.name << " twins=" << Printable(twins) << " mode=" << mode
            << ": " << built.Error().Message();
        ASSERT_FALSE(built->engine.empty());
        if (std::string(mode) == "core") {
          EXPECT_NE(built->engine, unset_plan)
              << c.name << " twins=" << Printable(twins) << " mode=" << mode;
          core_plan = built->engine;
        } else {
          EXPECT_NE(built->engine, core_plan)
              << c.name << " twins=" << Printable(twins);
          if (c.options.stem_convolution) {
            EXPECT_NE(built->engine, unset_plan)
                << c.name << " twins=" << Printable(twins) << " mode=" << mode;
          } else {
            EXPECT_EQ(built->engine, unset_plan)
                << c.name << " twins=" << Printable(twins) << " mode=" << mode;
          }
        }
        std::printf(
            "FLUX_BUILD_CHECK case=\"group_norm %s twins=%s mode=%s\" "
            "plan_bytes=%zu fingerprint=%016llx\n",
            c.name, Printable(twins).c_str(), mode, built->engine.size(),
            static_cast<unsigned long long>(PlanFingerprint(built->engine)));
        std::fflush(stdout);
      }
    }
  }

  // A second consumer on the norm core's output rejects spatial GroupNorm and
  // keeps the reshaped core plan for every mode.
  {
    ResnetBlockOptions extra_consumer;
    extra_consumer.norm_core_extra_consumer = true;
    ResnetBlockGraph graph(/*size=*/16, /*in_channels=*/16, /*channels=*/32,
                           /*groups=*/8, extra_consumer);
    ASSERT_TRUE(graph.AllOpsSupported());
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv gn_env(kGroupNorm, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
    }
    for (const char* mode : {"core", "native", "native32"}) {
      ScopedTestEnv gn_env(kGroupNorm, mode);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan) << "extra_consumer mode=" << mode;
    }
  }

  // FP16_ISLANDS=0, 16-bit activations, other policies, and graphs without an
  // FP16 convolution leave every mode byte-identical to unset.
  ResnetBlockGraph block(/*size=*/16, /*in_channels=*/16, /*channels=*/32,
                         /*groups=*/8);
  {
    ScopedTestEnv islands_off(kFp16Islands, "0");
    std::vector<uint8_t> base;
    {
      ScopedTestEnv gn_env(kGroupNorm, nullptr);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base = std::move(built->engine);
    }
    for (const char* mode : {"core", "native", "native32"}) {
      ScopedTestEnv gn_env(kGroupNorm, mode);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base) << "islands=0 mode=" << mode;
    }
  }
  for (const char* act : {"1", "bf16"}) {
    ScopedTestEnv act_override(kActivations, act);
    std::vector<uint8_t> base;
    {
      ScopedTestEnv gn_env(kGroupNorm, nullptr);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base = std::move(built->engine);
    }
    for (const char* mode : {"core", "native", "native32"}) {
      ScopedTestEnv gn_env(kGroupNorm, mode);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base) << "act=" << act << " mode=" << mode;
    }
  }
  {
    ScopedTestEnv other_policy(kPolicy, "all");
    std::vector<uint8_t> base;
    {
      ScopedTestEnv gn_env(kGroupNorm, nullptr);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base = std::move(built->engine);
    }
    for (const char* mode : {"core", "native", "native32"}) {
      ScopedTestEnv gn_env(kGroupNorm, mode);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base) << "policy=all mode=" << mode;
    }
  }
  {
    ResnetBlockOptions no_conv;
    no_conv.stem_convolution = false;
    no_conv.convolution = false;
    no_conv.residual = false;
    ResnetBlockGraph norm_only(/*size=*/16, /*in_channels=*/32, /*channels=*/32,
                               /*groups=*/8, no_conv);
    std::vector<uint8_t> base;
    {
      ScopedTestEnv gn_env(kGroupNorm, nullptr);
      auto built = norm_only.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base = std::move(built->engine);
    }
    for (const char* mode : {"core", "native", "native32"}) {
      ScopedTestEnv gn_env(kGroupNorm, mode);
      auto built = norm_only.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base) << "no_conv mode=" << mode;
    }
  }
}

// HS: LITERT_NVIDIA_TENSORRT_DIFFUSION_HALF_SCORES=1 keeps attention scores,
// optional scale multiply, optional mask add, and softmax in kHALF between P1
// and P2.
TEST(FluxLoweringBuildTest, HalfScoresBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);
  ScopedTestEnv attn_env(kFp16Attention, nullptr);

  // (1) MaskedAttentionGraph: runtime mask, constant mask, and no mask.
  for (const auto mode : {MaskedAttentionOptions::MaskMode::kRuntime,
                          MaskedAttentionOptions::MaskMode::kConstant,
                          MaskedAttentionOptions::MaskMode::kNone}) {
    const char* name =
        mode == MaskedAttentionOptions::MaskMode::kRuntime
            ? "runtime_mask"
            : (mode == MaskedAttentionOptions::MaskMode::kConstant
                   ? "const_mask"
                   : "no_mask");
    MaskedAttentionOptions opts;
    opts.mask_mode = mode;
    MaskedAttentionGraph graph(/*heads=*/4, /*tokens=*/64, /*depth=*/32, opts);
    ASSERT_TRUE(graph.AllOpsSupported()) << name;
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv hs_env(kHalfScores, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << name << ": " << built.Error().Message();
      ASSERT_FALSE(built->engine.empty());
      unset_plan = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"half_scores %s hs=<unset>\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          name, unset_plan.size(),
          static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
      std::fflush(stdout);
    }
    // Unset is default ON (matches "1"); "0" rolls back and differs.
    {
      ScopedTestEnv hs_env(kHalfScores, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << name << ": " << built.Error().Message();
      EXPECT_EQ(built->engine, unset_plan) << name;
    }
    {
      ScopedTestEnv hs_env(kHalfScores, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << name << ": " << built.Error().Message();
      ASSERT_FALSE(built->engine.empty());
      EXPECT_NE(built->engine, unset_plan) << name;
      std::printf(
          "FLUX_BUILD_CHECK case=\"half_scores %s hs=0\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          name, built->engine.size(),
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
    // FP16_ATTENTION=0 disables HS too.
    {
      ScopedTestEnv attn_off(kFp16Attention, "0");
      std::vector<uint8_t> base;
      {
        ScopedTestEnv hs_env(kHalfScores, "0");
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        base = std::move(built->engine);
      }
      {
        ScopedTestEnv hs_env(kHalfScores, nullptr);
        auto built = graph.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_EQ(built->engine, base) << name;
      }
    }
  }

  // (2) DecoderAttentionGraph with default W1c (unset) and rollback (W1c=0):
  // P1 is a runtime-weight FC followed by scale MUL -> SOFTMAX -> RESHAPE ->
  // BATCH_MATMUL.
  {
    DecoderAttentionGraph dec(/*tokens=*/64, /*depth=*/64);
    ASSERT_TRUE(dec.AllOpsSupported());
    {
      ScopedTestEnv w1c_env(kFp16RuntimeFc, nullptr);
      std::vector<uint8_t> rollback;
      {
        ScopedTestEnv hs_env(kHalfScores, "0");
        auto built = dec.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        rollback = std::move(built->engine);
      }
      {
        ScopedTestEnv hs_env(kHalfScores, nullptr);
        auto built = dec.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        ASSERT_FALSE(built->engine.empty());
        EXPECT_NE(built->engine, rollback);
      }
    }
    {
      ScopedTestEnv w1c_off(kFp16RuntimeFc, "0");
      std::vector<uint8_t> rollback;
      {
        ScopedTestEnv hs_env(kHalfScores, "0");
        auto built = dec.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        rollback = std::move(built->engine);
      }
      {
        ScopedTestEnv hs_env(kHalfScores, nullptr);
        auto built = dec.Build();
        ASSERT_TRUE(built.HasValue()) << built.Error().Message();
        EXPECT_EQ(built->engine, rollback);
      }
    }
  }

  // (3) SingleStreamBlockGraph builds with default HALF_SCORES (unset) and
  // differs from HALF_SCORES=0 for all 3 kinds.
  for (const BlockWeightKind kind :
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow,
        BlockWeightKind::kFp8StaticQdq}) {
    SingleStreamBlockWeights weights(kind, /*heads=*/4, /*head_depth=*/32,
                                     /*blocks=*/1);
    SingleStreamBlockShape shape;
    shape.text_tokens = 16;
    shape.image_tokens = 32;
    shape.heads = 4;
    shape.head_depth = 32;
    shape.blocks = 1;
    SingleStreamBlockGraph block(shape, weights);
    ASSERT_TRUE(block.AllOpsSupported());
    std::vector<uint8_t> rollback;
    {
      ScopedTestEnv hs_env(kHalfScores, "0");
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      rollback = std::move(built->engine);
    }
    {
      ScopedTestEnv hs_env(kHalfScores, nullptr);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      ASSERT_FALSE(built->engine.empty());
      EXPECT_NE(built->engine, rollback) << BlockWeightKindName(kind);
    }
  }

  // (4) Negative cases: extra consumer or subgraph output on the path leaves
  // the plan unchanged between unset and "0".
  for (const bool expose_sm : {true, false}) {
    MaskedAttentionOptions opts;
    opts.expose_softmax_output = expose_sm;
    opts.extra_scores_consumer = !expose_sm;
    MaskedAttentionGraph neg(/*heads=*/2, /*tokens=*/32, /*depth=*/16, opts);
    ASSERT_TRUE(neg.AllOpsSupported());
    std::vector<uint8_t> rollback;
    {
      ScopedTestEnv hs_env(kHalfScores, "0");
      auto built = neg.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      rollback = std::move(built->engine);
    }
    {
      ScopedTestEnv hs_env(kHalfScores, nullptr);
      auto built = neg.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, rollback)
          << (expose_sm ? "expose_softmax" : "extra_scores_consumer");
    }
  }
}

// NP: LITERT_NVIDIA_TENSORRT_DIFFUSION_NARROW_PRODUCTS=int8|fp8 dynamically
// quantizes narrow private-input FCs (rows <= cols, single FC consumer) while
// leaving wide (rows > cols) and shared-input FCs unchanged.
TEST(FluxLoweringBuildTest, NarrowProductsBuild) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act_env(kActivations, nullptr);

  // (1) Narrow FLOAT16-dequantize FC (rows <= cols, 1536 x 3072): both int8
  // and fp8 shrink weights from 2 bytes to 1 byte per element and differ from
  // unset.
  {
    Float16DequantizeFullyConnectedGraph narrow(/*tokens=*/64, /*rows=*/1536,
                                                /*columns=*/3072,
                                                /*with_bias=*/true);
    std::vector<uint8_t> unset_plan;
    {
      ScopedTestEnv np_env(kNarrowProducts, nullptr);
      auto built = narrow.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      unset_plan = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"narrow_prod fp16 1536x3072 np=<unset>\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          unset_plan.size(),
          static_cast<unsigned long long>(PlanFingerprint(unset_plan)));
      std::fflush(stdout);
    }
    for (const char* mode : {"int8", "fp8"}) {
      ScopedTestEnv np_env(kNarrowProducts, mode);
      auto built = narrow.Build();
      ASSERT_TRUE(built.HasValue()) << mode << ": " << built.Error().Message();
      EXPECT_NE(built->engine, unset_plan) << mode;
      const double ratio = static_cast<double>(built->engine.size()) /
                           static_cast<double>(1536 * 3072);
      EXPECT_LE(ratio, 1.10) << mode << " bytes=" << built->engine.size();
      EXPECT_LT(built->engine.size() * 10, unset_plan.size() * 6)
          << mode << " bytes=" << built->engine.size()
          << " unset=" << unset_plan.size();
      std::printf(
          "FLUX_BUILD_CHECK case=\"narrow_prod fp16 1536x3072 np=%s\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          mode, built->engine.size(),
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
  }

  // (2) Wide FLOAT16-dequantize FC (rows > cols, 512 x 256): unchanged under
  // both int8 and fp8.
  {
    Float16DequantizeFullyConnectedGraph wide(/*tokens=*/32, /*rows=*/512,
                                              /*columns=*/256,
                                              /*with_bias=*/false);
    std::vector<uint8_t> base;
    {
      ScopedTestEnv np_env(kNarrowProducts, nullptr);
      auto built = wide.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base = std::move(built->engine);
    }
    for (const char* mode : {"int8", "fp8"}) {
      ScopedTestEnv np_env(kNarrowProducts, mode);
      auto built = wide.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base) << "wide mode=" << mode;
    }
  }

  // (3) Shared-input FCs (3 FCs sharing one input, even with rows <= cols):
  // unchanged under both int8 and fp8.
  {
    SharedDirectFp8ProductsGraph shared(/*tokens=*/32, /*rows=*/256,
                                        /*columns=*/512, /*products=*/3,
                                        /*per_channel=*/true);
    std::vector<uint8_t> base;
    {
      ScopedTestEnv np_env(kNarrowProducts, nullptr);
      auto built = shared.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base = std::move(built->engine);
    }
    for (const char* mode : {"int8", "fp8"}) {
      ScopedTestEnv np_env(kNarrowProducts, mode);
      auto built = shared.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_EQ(built->engine, base) << "shared mode=" << mode;
    }
  }

  // (4) Direct FP8 narrow private FC (256 x 512): int8 differs; fp8 builds.
  {
    DirectFp8FullyConnectedGraph narrow_fp8(/*tokens=*/32, /*rows=*/256,
                                            /*columns=*/512,
                                            /*per_channel=*/true,
                                            /*with_bias=*/true);
    std::vector<uint8_t> base;
    {
      ScopedTestEnv np_env(kNarrowProducts, nullptr);
      auto built = narrow_fp8.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base = std::move(built->engine);
    }
    for (const char* mode : {"int8", "fp8"}) {
      ScopedTestEnv np_env(kNarrowProducts, mode);
      auto built = narrow_fp8.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      ASSERT_FALSE(built->engine.empty());
      if (std::string(mode) == "int8") {
        EXPECT_NE(built->engine, base);
      }
    }
  }

  // (5) SingleStreamBlockGraph (fp16 and fp8_per_row): builds under both int8
  // and fp8 and differs from unset.
  for (const BlockWeightKind kind :
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow}) {
    SingleStreamBlockWeights weights(kind, /*heads=*/4, /*head_depth=*/64,
                                     /*blocks=*/1);
    SingleStreamBlockShape shape;
    shape.text_tokens = 16;
    shape.image_tokens = 32;
    shape.heads = 4;
    shape.head_depth = 64;
    shape.blocks = 1;
    SingleStreamBlockGraph block(shape, weights);
    std::vector<uint8_t> base;
    {
      ScopedTestEnv np_env(kNarrowProducts, nullptr);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      base = std::move(built->engine);
    }
    for (const char* mode : {"int8", "fp8"}) {
      ScopedTestEnv np_env(kNarrowProducts, mode);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << BlockWeightKindName(kind) << " " << mode
                                    << ": " << built.Error().Message();
      ASSERT_FALSE(built->engine.empty());
      if (kind == BlockWeightKind::kFloat16 || std::string(mode) == "int8") {
        EXPECT_NE(built->engine, base)
            << BlockWeightKindName(kind) << " " << mode;
      }
    }
  }
}

TEST(FluxLoweringBuildTest, Fp8QdqNarrowFusesOnlyNarrowChain) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act(kActivations, nullptr);
  ScopedTestEnv int8_env(kInt8Products, nullptr);
  ScopedTestEnv np_env(kNarrowProducts, nullptr);
  ScopedTestEnv shared_env(kFp8QdqShared, nullptr);

  // (1) Independent inputs: one wide (512 x 256) and one narrow (256 x 256)
  // private static FP8 Q/DQ chain. Unset fuses both, narrow fuses only the
  // narrow chain, and 0 fuses neither.
  {
    litert::nvidia::flux_test::WideAndNarrowFp8QdqGraph graph(
        /*tokens=*/32, /*wide_rows=*/512, /*narrow_rows=*/256,
        /*columns=*/256, /*share_source_input=*/false);
    std::vector<uint8_t> plan_unset;
    std::vector<uint8_t> plan_narrow;
    std::vector<uint8_t> plan_off;
    {
      ScopedTestEnv qdq(kFp8Qdq, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_unset = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"fp8_qdq_narrow independent qdq=<unset>\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          plan_unset.size(),
          static_cast<unsigned long long>(PlanFingerprint(plan_unset)));
      std::fflush(stdout);
    }
    {
      ScopedTestEnv qdq(kFp8Qdq, "narrow");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_narrow = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"fp8_qdq_narrow independent qdq=narrow\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          plan_narrow.size(),
          static_cast<unsigned long long>(PlanFingerprint(plan_narrow)));
      std::fflush(stdout);
    }
    {
      ScopedTestEnv qdq(kFp8Qdq, "0");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_off = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"fp8_qdq_narrow independent qdq=0\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          plan_off.size(),
          static_cast<unsigned long long>(PlanFingerprint(plan_off)));
      std::fflush(stdout);
    }
    EXPECT_NE(plan_narrow, plan_unset);
    EXPECT_NE(plan_narrow, plan_off);
    EXPECT_NE(plan_unset, plan_off);
  }

  // (2) Shared source input feeding two private static FP8 Q/DQ pairs (both
  // rows <= cols): input_fc_consumers == 2, so narrow fuses neither (matches
  // FP8_QDQ=0).
  {
    litert::nvidia::flux_test::WideAndNarrowFp8QdqGraph shared_src(
        /*tokens=*/32, /*wide_rows=*/256, /*narrow_rows=*/128,
        /*columns=*/256, /*share_source_input=*/true);
    std::vector<uint8_t> plan_narrow;
    std::vector<uint8_t> plan_off;
    {
      ScopedTestEnv qdq(kFp8Qdq, "narrow");
      auto built = shared_src.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_narrow = std::move(built->engine);
    }
    {
      ScopedTestEnv qdq(kFp8Qdq, "0");
      auto built = shared_src.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_off = std::move(built->engine);
    }
    EXPECT_EQ(plan_narrow, plan_off);
  }
}

TEST(FluxLoweringBuildTest, Int8ProductsHalfDequantProbeBuilds) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act(kActivations, nullptr);
  ScopedTestEnv np_env(kNarrowProducts, nullptr);

  constexpr int32_t kTokens = 1536;
  constexpr int32_t kRows = 3072;
  constexpr int32_t kColumns = 3072;
  const double one_byte_weights =
      static_cast<double>(static_cast<size_t>(kRows) * kColumns);

  // (1) FLOAT16-dequantize FC: INT8_PRODUCTS=4 builds cleanly with 1-byte
  // INT8 weights and differs from both unset and INT8_PRODUCTS=1.
  {
    Float16DequantizeFullyConnectedGraph graph(kTokens, kRows, kColumns,
                                               /*with_bias=*/true);
    std::vector<uint8_t> plan_unset;
    std::vector<uint8_t> plan_1;
    std::vector<uint8_t> plan_4;
    {
      ScopedTestEnv int8_env(kInt8Products, nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_unset = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"int8_half fp16 3072x3072 int8=<unset>\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          plan_unset.size(),
          static_cast<unsigned long long>(PlanFingerprint(plan_unset)));
      std::fflush(stdout);
    }
    {
      ScopedTestEnv int8_env(kInt8Products, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_1 = std::move(built->engine);
    }
    {
      ScopedTestEnv int8_env(kInt8Products, "4");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_4 = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"int8_half fp16 3072x3072 int8=4\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          plan_4.size(),
          static_cast<unsigned long long>(PlanFingerprint(plan_4)));
      std::fflush(stdout);
    }
    EXPECT_NE(plan_4, plan_unset);
    EXPECT_NE(plan_4, plan_1);
    EXPECT_LE(static_cast<double>(plan_4.size()) / one_byte_weights, 1.05);
  }

  // (2) SingleStreamBlockGraph across all three weight kinds builds cleanly
  // under INT8_PRODUCTS=4 and differs from unset and =1.
  for (const BlockWeightKind kind :
       {BlockWeightKind::kFloat16, BlockWeightKind::kFp8PerRow,
        BlockWeightKind::kFp8StaticQdq}) {
    SingleStreamBlockWeights weights(kind, /*heads=*/4, /*head_depth=*/64,
                                     /*blocks=*/1);
    SingleStreamBlockShape shape;
    shape.text_tokens = 16;
    shape.image_tokens = 32;
    shape.heads = 4;
    shape.head_depth = 64;
    shape.blocks = 1;
    SingleStreamBlockGraph block(shape, weights);
    std::vector<uint8_t> plan_unset;
    std::vector<uint8_t> plan_1;
    std::vector<uint8_t> plan_4;
    {
      ScopedTestEnv int8_env(kInt8Products, nullptr);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_unset = std::move(built->engine);
    }
    {
      ScopedTestEnv int8_env(kInt8Products, "1");
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_1 = std::move(built->engine);
    }
    {
      ScopedTestEnv int8_env(kInt8Products, "4");
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue())
          << BlockWeightKindName(kind) << ": " << built.Error().Message();
      plan_4 = std::move(built->engine);
    }
    EXPECT_NE(plan_4, plan_unset) << BlockWeightKindName(kind);
    EXPECT_NE(plan_4, plan_1) << BlockWeightKindName(kind);
  }
}

// F4: LITERT_NVIDIA_TENSORRT_DIFFUSION_FOLD_INT4_WEIGHTS=1 folds blockwise
// INT4 weights on the host to FLOAT16 constants (~2 bytes per weight in the
// plan instead of ~0.5 bytes).
TEST(FluxLoweringBuildTest, FoldInt4WeightsBuild) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv act(kActivations, nullptr);

  constexpr int32_t kTokens = 64;
  constexpr int32_t kRows = 1536;
  constexpr int32_t kColumns = 3072;
  constexpr int32_t kBlock = 32;
  const double weight_count =
      static_cast<double>(static_cast<size_t>(kRows) * kColumns);

  // (1) Large blockwise INT4 FC: unset matches "0"/""/"2", while "1" folds
  // weights to ~2 bytes per weight and differs from unset.
  {
    BlockwiseFullyConnectedGraph graph(kTokens, kRows, kColumns, kBlock,
                                       /*with_bias=*/true);
    ASSERT_TRUE(graph.Supported());
    std::vector<uint8_t> plan_unset;
    {
      ScopedTestEnv fold_env(litert::nvidia::flux_test::kFoldInt4Weights,
                             nullptr);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_unset = std::move(built->engine);
      std::printf(
          "FLUX_BUILD_CHECK case=\"fold_int4 1536x3072 fold=<unset>\" "
          "plan_bytes=%zu fingerprint=%016llx\n",
          plan_unset.size(),
          static_cast<unsigned long long>(PlanFingerprint(plan_unset)));
      std::fflush(stdout);
    }
    for (const char* off : {"0", "", "2"}) {
      ScopedTestEnv fold_env(litert::nvidia::flux_test::kFoldInt4Weights, off);
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << off << ": " << built.Error().Message();
      EXPECT_EQ(built->engine, plan_unset) << off;
    }
    {
      ScopedTestEnv fold_env(litert::nvidia::flux_test::kFoldInt4Weights, "1");
      auto built = graph.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, plan_unset);
      const double bytes_per_weight =
          static_cast<double>(built->engine.size()) / weight_count;
      EXPECT_GE(bytes_per_weight, 1.9);
      EXPECT_LE(bytes_per_weight, 2.2);
      EXPECT_GT(built->engine.size(), plan_unset.size() * 3);
      std::printf(
          "FLUX_BUILD_CHECK case=\"fold_int4 1536x3072 fold=1\" "
          "plan_bytes=%zu bytes_per_w=%.3f fingerprint=%016llx\n",
          built->engine.size(), bytes_per_weight,
          static_cast<unsigned long long>(PlanFingerprint(built->engine)));
      std::fflush(stdout);
    }
  }

  // (2) SingleStreamBlockGraph with kInt4Blockwise builds cleanly under both
  // unset and FOLD_INT4_WEIGHTS=1 and differs.
  {
    SingleStreamBlockWeights weights(BlockWeightKind::kInt4Blockwise,
                                     /*heads=*/4, /*head_depth=*/32,
                                     /*blocks=*/1);
    SingleStreamBlockShape shape;
    shape.text_tokens = 16;
    shape.image_tokens = 32;
    shape.heads = 4;
    shape.head_depth = 32;
    shape.blocks = 1;
    SingleStreamBlockGraph block(shape, weights);
    ASSERT_TRUE(block.AllOpsSupported());
    std::vector<uint8_t> plan_unset;
    {
      ScopedTestEnv fold_env(litert::nvidia::flux_test::kFoldInt4Weights,
                             nullptr);
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      plan_unset = std::move(built->engine);
    }
    {
      ScopedTestEnv fold_env(litert::nvidia::flux_test::kFoldInt4Weights, "1");
      auto built = block.Build();
      ASSERT_TRUE(built.HasValue()) << built.Error().Message();
      EXPECT_NE(built->engine, plan_unset);
    }
  }
}

}  // namespace
