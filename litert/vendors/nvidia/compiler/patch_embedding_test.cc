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

#include "litert/vendors/nvidia/compiler/patch_embedding.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

// A CONV_2D with the tensors around it. The defaults are a patch embedding:
// an image of 32 x 32 pixels in 8 x 8 patches, each projected to 16 channels.
struct Conv {
  std::vector<int32_t> image = {1, 32, 32, 3};
  std::vector<int32_t> filter = {16, 8, 8, 3};
  std::vector<int32_t> output = {1, 4, 4, 16};
  int32_t stride_h = 8;
  int32_t stride_w = 8;
  int32_t dilation = 1;
  tflite::Padding padding = tflite::Padding_VALID;
  tflite::ActivationFunctionType activation =
      tflite::ActivationFunctionType_NONE;
  bool bias = true;
  bool options = true;
  LiteRtElementType output_type = kLiteRtElementTypeFloat32;
};

// A constant of zeros of `element_bytes` bytes per element.
LiteRtTensorT& Constant(Graph& graph, const char* name, LiteRtElementType type,
                        const std::vector<int32_t>& dims,
                        size_t element_bytes = sizeof(float)) {
  size_t bytes = element_bytes;
  for (const int32_t dim : dims) {
    bytes *= static_cast<size_t>(dim);
  }
  return graph.Zeros(name, type, dims, bytes);
}

// The CONV_2D of `conv` over the given tensors (`bias` may be null).
LiteRtOpT& AddConv2d(Graph& graph, const Conv& conv, LiteRtTensorT& image,
                     LiteRtTensorT& filter, LiteRtTensorT* bias) {
  auto& output = graph.Tensor("patches", conv.output_type, conv.output);
  std::vector<LiteRtTensorT*> inputs = {&image, &filter};
  if (bias != nullptr) {
    inputs.push_back(bias);
  }
  auto& op = graph.Op(kLiteRtOpCodeTflConv2d, std::move(inputs), {&output});
  if (conv.options) {
    tflite::Conv2DOptionsT options;
    options.padding = conv.padding;
    options.stride_h = conv.stride_h;
    options.stride_w = conv.stride_w;
    options.dilation_h_factor = conv.dilation;
    options.dilation_w_factor = conv.dilation;
    options.fused_activation_function = conv.activation;
    tflite::BuiltinOptionsUnion holder;
    holder.Set(std::move(options));
    litert::internal::SetTflOptions(op, std::move(holder));
  }
  graph.Output(output);
  return op;
}

// The CONV_2D of `conv` over an image that is a graph input, with a constant
// filter and, with `conv.bias`, a constant bias.
LiteRtOpT& AddConv2d(Graph& graph, const Conv& conv = {}) {
  auto& image = graph.Input("image", kF32, conv.image);
  auto& filter = Constant(graph, "filter", kF32, conv.filter);
  LiteRtTensorT* bias =
      conv.bias ? &Constant(graph, "bias", kF32, {conv.filter[0]}) : nullptr;
  return AddConv2d(graph, conv, image, filter, bias);
}

TEST(PatchEmbeddingTest,
     TakesAConvolutionOverNonOverlappingPatchesOfAGraphInput) {
  Graph graph;
  EXPECT_TRUE(IsPatchEmbeddingConv2d(View(AddConv2d(graph))));
}

TEST(PatchEmbeddingTest, TakesItWithoutABias) {
  Graph graph;
  EXPECT_TRUE(IsPatchEmbeddingConv2d(View(AddConv2d(graph, {.bias = false}))));
}

TEST(PatchEmbeddingTest, TakesRectangularPatches) {
  Graph graph;
  EXPECT_TRUE(IsPatchEmbeddingConv2d(View(AddConv2d(
      graph,
      {.filter = {16, 4, 8, 3}, .output = {1, 8, 4, 16}, .stride_h = 4}))));
}

TEST(PatchEmbeddingTest, LeavesOverlappingWindows) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(AddConv2d(
      graph, {.output = {1, 7, 7, 16}, .stride_h = 4, .stride_w = 4}))));
}

TEST(PatchEmbeddingTest, LeavesStridesBeyondTheKernel) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(AddConv2d(
      graph, {.output = {1, 2, 2, 16}, .stride_h = 16, .stride_w = 16}))));
}

// One axis in patches is not enough, whichever output shape the op declares.
TEST(PatchEmbeddingTest, LeavesAStrideThatMatchesTheKernelOnOneAxisOnly) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(AddConv2d(graph, {.stride_w = 4}))));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, {.output = {1, 4, 7, 16}, .stride_w = 4}))));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(AddConv2d(graph, {.stride_h = 4}))));
}

TEST(PatchEmbeddingTest, LeavesSamePadding) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, {.padding = tflite::Padding_SAME}))));
}

TEST(PatchEmbeddingTest, LeavesDilation) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(AddConv2d(graph, {.dilation = 2}))));
}

TEST(PatchEmbeddingTest, LeavesAFusedActivation) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(
      AddConv2d(graph, {.activation = tflite::ActivationFunctionType_RELU}))));
}

TEST(PatchEmbeddingTest, LeavesAnImageThatIsNotAGraphInput) {
  Graph graph;
  const Conv conv;
  auto& input = graph.Input("input", kF32, conv.image);
  auto& image = graph.Tensor("image", kF32, conv.image);
  graph.Op(kLiteRtOpCodeTflExp, {&input}, {&image});
  auto& filter = Constant(graph, "filter", kF32, conv.filter);
  auto& bias = Constant(graph, "bias", kF32, {conv.filter[0]});
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, filter, &bias))));
}

TEST(PatchEmbeddingTest, LeavesAConstantImage) {
  Graph graph;
  const Conv conv;
  auto& image = Constant(graph, "image", kF32, conv.image);
  auto& filter = Constant(graph, "filter", kF32, conv.filter);
  auto& bias = Constant(graph, "bias", kF32, {conv.filter[0]});
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, filter, &bias))));
}

TEST(PatchEmbeddingTest, LeavesAnImageWithQuantizationParameters) {
  Graph graph;
  const Conv conv;
  auto& image = graph.Input("image", kF32, conv.image, /*scale=*/0.5f);
  auto& filter = Constant(graph, "filter", kF32, conv.filter);
  auto& bias = Constant(graph, "bias", kF32, {conv.filter[0]});
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, filter, &bias))));
}

TEST(PatchEmbeddingTest, LeavesARuntimeFilterOrBias) {
  Graph graph;
  const Conv conv;
  auto& image = graph.Input("image", kF32, conv.image);
  auto& filter = Constant(graph, "filter", kF32, conv.filter);
  auto& bias = Constant(graph, "bias", kF32, {conv.filter[0]});
  auto& runtime_filter = graph.Input("runtime_filter", kF32, conv.filter);
  auto& runtime_bias = graph.Input("runtime_bias", kF32, {conv.filter[0]});
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, runtime_filter, &bias))));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, filter, &runtime_bias))));
  // The same image with both of them constant is taken.
  EXPECT_TRUE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, filter, &bias))));
}

TEST(PatchEmbeddingTest, LeavesOtherWeightTypes) {
  Graph graph;
  const Conv conv;
  auto& image = graph.Input("image", kF32, conv.image);
  auto& bias = Constant(graph, "bias", kF32, {conv.filter[0]});
  auto& half_filter =
      Constant(graph, "half_filter", kLiteRtElementTypeFloat16, conv.filter,
               /*element_bytes=*/2);
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, half_filter, &bias))));
  auto& quantized_filter =
      Constant(graph, "quantized_filter", kLiteRtElementTypeInt8, conv.filter,
               /*element_bytes=*/1);
  quantized_filter.SetQarams(
      MakePerTensorQuantization(/*scale=*/0.5f, /*zero_point=*/0));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, quantized_filter, &bias))));
  auto& filter = Constant(graph, "filter", kF32, conv.filter);
  auto& half_bias = Constant(graph, "half_bias", kLiteRtElementTypeFloat16,
                             {conv.filter[0]}, /*element_bytes=*/2);
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, conv, image, filter, &half_bias))));
}

TEST(PatchEmbeddingTest, LeavesAnOutputOfAnotherType) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, {.output_type = kLiteRtElementTypeFloat16}))));
}

TEST(PatchEmbeddingTest, LeavesPointwiseAndOneDimensionalKernels) {
  Graph graph;
  EXPECT_FALSE(
      IsPatchEmbeddingConv2d(View(AddConv2d(graph, {.filter = {16, 1, 1, 3},
                                                    .output = {1, 32, 32, 16},
                                                    .stride_h = 1,
                                                    .stride_w = 1}))));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(AddConv2d(
      graph,
      {.filter = {16, 1, 8, 3}, .output = {1, 32, 4, 16}, .stride_h = 1}))));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(AddConv2d(
      graph,
      {.filter = {16, 8, 1, 3}, .output = {1, 4, 32, 16}, .stride_w = 1}))));
}

TEST(PatchEmbeddingTest, LeavesAnImageThePatchesDoNotCover) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, {.image = {1, 36, 32, 3}}))));
}

TEST(PatchEmbeddingTest, LeavesShapesThatDisagree) {
  Graph graph;
  // The filter's input channels are not the image's.
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, {.filter = {16, 8, 8, 4}}))));
  // The output is not one value per patch and output channel.
  EXPECT_FALSE(
      IsPatchEmbeddingConv2d(View(AddConv2d(graph, {.output = {1, 4, 4, 8}}))));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(
      View(AddConv2d(graph, {.output = {2, 4, 4, 16}}))));
  EXPECT_FALSE(
      IsPatchEmbeddingConv2d(View(AddConv2d(graph, {.output = {1, 16, 16}}))));
}

TEST(PatchEmbeddingTest, LeavesDynamicShapes) {
  Graph graph;
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(
      AddConv2d(graph, {.image = {-1, 32, 32, 3}, .output = {-1, 4, 4, 16}}))));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(
      AddConv2d(graph, {.image = {1, -1, 32, 3}, .output = {1, -1, 4, 16}}))));
}

TEST(PatchEmbeddingTest, LeavesAConvolutionWithoutOptions) {
  Graph graph;
  EXPECT_FALSE(
      IsPatchEmbeddingConv2d(View(AddConv2d(graph, {.options = false}))));
}

TEST(PatchEmbeddingTest, LeavesAFourthInput) {
  Graph graph;
  auto& op = AddConv2d(graph);
  ASSERT_TRUE(IsPatchEmbeddingConv2d(View(op)));
  litert::internal::AttachInput(&Constant(graph, "extra", kF32, {16}), op);
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(op)));
}

TEST(PatchEmbeddingTest, LeavesOtherOps) {
  Graph graph;
  const Conv conv;
  auto& image = graph.Input("image", kF32, conv.image);
  auto& filter = Constant(graph, "filter", kF32, {1, 8, 8, 3});
  auto& bias = Constant(graph, "bias", kF32, {3});
  auto& planes = graph.Tensor("planes", kF32, {1, 4, 4, 3});
  auto& depthwise = graph.Op(kLiteRtOpCodeTflDepthwiseConv2d,
                             {&image, &filter, &bias}, {&planes});
  tflite::DepthwiseConv2DOptionsT depthwise_options;
  depthwise_options.padding = tflite::Padding_VALID;
  depthwise_options.stride_h = 8;
  depthwise_options.stride_w = 8;
  depthwise_options.depth_multiplier = 1;
  tflite::BuiltinOptionsUnion holder;
  holder.Set(std::move(depthwise_options));
  litert::internal::SetTflOptions(depthwise, std::move(holder));
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(depthwise)));

  auto& row = graph.Input("row", kF32, {1, 192});
  auto& weights = Constant(graph, "weights", kF32, {16, 192});
  auto& projected = graph.Tensor("projected", kF32, {1, 16});
  auto& fully_connected =
      graph.Op(kLiteRtOpCodeTflFullyConnected, {&row, &weights}, {&projected});
  EXPECT_FALSE(IsPatchEmbeddingConv2d(View(fully_connected)));
}

}  // namespace
}  // namespace litert::nvidia
