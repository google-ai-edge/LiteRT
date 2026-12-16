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

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "tflite/schema/schema_generated.h"

namespace {

// Sets or clears an environment variable for a scope and restores the prior
// value on exit.
class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_(name) {
    if (const char* current = std::getenv(name); current != nullptr) {
      previous_ = current;
    }
    if (value == nullptr) {
      unsetenv(name_.c_str());
    } else {
      setenv(name_.c_str(), value, 1);
    }
  }
  ~ScopedTestEnv() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ScopedTestEnv(const ScopedTestEnv&) = delete;
  ScopedTestEnv& operator=(const ScopedTestEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

constexpr char kPolicy[] = "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY";
constexpr char kActivations[] = "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS";
constexpr char kGemmType[] = "LITERT_NVIDIA_TENSORRT_DIFFUSION_GEMM_TYPE";

// The values of LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS: FP32 activations,
// FP16, BF16, and unset (null).
constexpr const char* kActivationModes[] = {"0", "1", "bf16", nullptr};

std::string Printable(const char* value) {
  return value == nullptr ? "<unset>" : value;
}

// The bits of the FLOAT16 nearest to `value`, for zero and the normal values
// the tests use as scales.
uint16_t Fp16Bits(float value) {
  if (value == 0.0f) {
    return 0;
  }
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000;
  const uint32_t exponent = ((bits >> 23) & 0xFF) - 112;
  uint32_t half = sign | (exponent << 10) | ((bits & 0x7FFFFF) >> 13);
  const uint32_t rest = bits & 0x1FFF;
  if (rest > 0x1000 || (rest == 0x1000 && (half & 1))) {
    ++half;
  }
  return static_cast<uint16_t>(half);
}

// A graph of one FULLY_CONNECTED over blockwise INT4 weights
// [rows, columns], with FLOAT16 scales [rows, columns / block]:
// input [1, tokens, columns] FLOAT32 -> output [1, tokens, rows] FLOAT32.
class BlockwiseFullyConnectedGraph {
 public:
  BlockwiseFullyConnectedGraph(int32_t tokens, int32_t rows, int32_t columns,
                               int32_t block, bool with_bias = false,
                               float scale = 0.01f)
      : packed_((static_cast<size_t>(rows) * columns + 1) / 2),
        scales_(static_cast<size_t>(rows) * (columns / block)),
        bias_(rows, 0.5f) {
    // Every INT4 value, by position.
    for (size_t i = 0; i < packed_.size(); ++i) {
      packed_[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
    }
    for (size_t i = 0; i < scales_.size(); ++i) {
      scales_[i] = Fp16Bits(scale * static_cast<float>(1 + i % 7));
    }
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, columns}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& scales = graph.EmplaceTensor();
    scales.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16,
                                        {rows, columns / block}));
    scales.SetName("weights_scales");
    SetWeightsFromUnownedBuffer(
        scales.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(scales_.data()),
                              scales_.size() * sizeof(uint16_t)));

    auto& weights = graph.EmplaceTensor();
    weights.SetType(
        MakeRankedTensorType(kLiteRtElementTypeInt4, {rows, columns}));
    weights.SetName("weights");
    SetWeightsFromUnownedBuffer(
        weights.Weights(),
        litert::BufferRef<uint8_t>(packed_.data(), packed_.size()));
    weights.SetQarams(MakeBlockWiseQuantization(&scales, nullptr, block));

    auto& output = graph.EmplaceTensor();
    output.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, tokens, rows}));
    output.SetName("output");
    graph.Outputs().push_back(&output);

    auto& fc = graph.EmplaceOp();
    op_ = &fc;
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(options));
    litert::internal::AttachInput(&input, fc);
    litert::internal::AttachInput(&weights, fc);
    if (with_bias) {
      auto& bias = graph.EmplaceTensor();
      bias.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {rows}));
      bias.SetName("bias");
      SetWeightsFromUnownedBuffer(
          bias.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(bias_.data()),
                              bias_.size() * sizeof(float)));
      litert::internal::AttachInput(&bias, fc);
    }
    litert::internal::AttachOutput(&output, fc);
  }

  bool Supported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), op_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

 private:
  std::vector<uint8_t> packed_;
  std::vector<uint16_t> scales_;
  std::vector<float> bias_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* op_ = nullptr;
};

// A graph of one 3x3 CONV_2D with SAME padding and a bias, FLOAT32 filter,
// and optionally a FULLY_CONNECTED with FLOAT32 weights over its result:
// input [1, size, size, in] FLOAT32 -> [1, size, size, out] FLOAT32
// (-> [1, size, size, units] FLOAT32).
class ConvolutionGraph {
 public:
  ConvolutionGraph(int32_t size, int32_t in_channels, int32_t out_channels,
                   int32_t fully_connected_units = 0)
      : filter_(static_cast<size_t>(out_channels) * 9 * in_channels),
        bias_(out_channels, 0.25f),
        fc_weights_(static_cast<size_t>(fully_connected_units) * out_channels) {
    for (size_t i = 0; i < filter_.size(); ++i) {
      filter_[i] = 0.001f * static_cast<float>(static_cast<int>(i % 41) - 20);
    }
    for (size_t i = 0; i < fc_weights_.size(); ++i) {
      fc_weights_[i] = 0.01f * static_cast<float>(static_cast<int>(i % 13) - 6);
    }
    auto& graph = model_.EmplaceSubgraph();
    graph_ = &graph;
    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                       {1, size, size, in_channels}));
    input.SetName("input");
    graph.Inputs().push_back(&input);

    auto& filter = graph.EmplaceTensor();
    filter.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                        {out_channels, 3, 3, in_channels}));
    filter.SetName("filter");
    SetFloatWeights(filter, filter_);
    auto& bias = graph.EmplaceTensor();
    bias.SetType(
        MakeRankedTensorType(kLiteRtElementTypeFloat32, {out_channels}));
    bias.SetName("bias");
    SetFloatWeights(bias, bias_);

    auto& conv_output = graph.EmplaceTensor();
    conv_output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32,
                                             {1, size, size, out_channels}));
    conv_output.SetName("conv_output");

    auto& conv = graph.EmplaceOp();
    conv_ = &conv;
    conv.SetOpCode(kLiteRtOpCodeTflConv2d);
    tflite::Conv2DOptionsT conv_options;
    conv_options.padding = tflite::Padding_SAME;
    conv_options.stride_w = 1;
    conv_options.stride_h = 1;
    conv_options.dilation_w_factor = 1;
    conv_options.dilation_h_factor = 1;
    tflite::BuiltinOptionsUnion conv_union;
    conv_union.Set(std::move(conv_options));
    litert::internal::SetTflOptions(conv, std::move(conv_union));
    litert::internal::AttachInput(&input, conv);
    litert::internal::AttachInput(&filter, conv);
    litert::internal::AttachInput(&bias, conv);
    litert::internal::AttachOutput(&conv_output, conv);

    if (fully_connected_units == 0) {
      graph.Outputs().push_back(&conv_output);
      return;
    }
    auto& fc_weights = graph.EmplaceTensor();
    fc_weights.SetType(MakeRankedTensorType(
        kLiteRtElementTypeFloat32, {fully_connected_units, out_channels}));
    fc_weights.SetName("fc_weights");
    SetFloatWeights(fc_weights, fc_weights_);
    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(
        kLiteRtElementTypeFloat32, {1, size, size, fully_connected_units}));
    output.SetName("output");
    graph.Outputs().push_back(&output);
    auto& fc = graph.EmplaceOp();
    fc.SetOpCode(kLiteRtOpCodeTflFullyConnected);
    tflite::FullyConnectedOptionsT fc_options;
    fc_options.keep_num_dims = true;
    tflite::BuiltinOptionsUnion fc_union;
    fc_union.Set(std::move(fc_options));
    litert::internal::SetTflOptions(fc, std::move(fc_union));
    litert::internal::AttachInput(&conv_output, fc);
    litert::internal::AttachInput(&fc_weights, fc);
    litert::internal::AttachOutput(&output, fc);
  }

  bool ConvolutionSupported() {
    return litert::nvidia::IsTensorRtOpSupported(
        litert::compiler::Op(LrtGetCompilerContext(), conv_));
  }

  litert::Expected<litert::nvidia::TensorRtBuildResult> Build() {
    return litert::nvidia::BuildTensorRtEngine(
        litert::compiler::Subgraph(LrtGetCompilerContext(), graph_));
  }

 private:
  static void SetFloatWeights(LiteRtTensorT& tensor,
                              const std::vector<float>& values) {
    SetWeightsFromUnownedBuffer(
        tensor.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(values.data()),
                              values.size() * sizeof(float)));
  }

  std::vector<float> filter_;
  std::vector<float> bias_;
  std::vector<float> fc_weights_;
  LiteRtModelT model_;
  LiteRtSubgraphT* graph_ = nullptr;
  LiteRtOpT* conv_ = nullptr;
};

// The projections of the published FLUX.2 klein export: text encoder shards
// in blocks of 128 over 256 tokens, transformer chunks in blocks of 32 over
// 256 and 512 tokens.
struct BlockwiseCase {
  const char* name;
  int32_t tokens;
  int32_t rows;
  int32_t columns;
  int32_t block;
};
constexpr BlockwiseCase kBlockwiseCases[] = {
    {"text encoder k_proj", 256, 1024, 2560, 128},
    {"text encoder down_proj", 256, 2560, 9728, 128},
    {"transformer attention", 256, 3072, 3072, 32},
    {"transformer single-block out", 512, 3072, 12288, 32},
};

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

// A value of the product-type variable that is no type is ignored.
TEST(FluxLoweringBuildTest, UnknownProductTypeBuildsWithTheDefault) {
  ScopedTestEnv policy(kPolicy, "diffusion");
  ScopedTestEnv activation_mode(kActivations, "0");
  ScopedTestEnv product_type(kGemmType, "fp32");
  BlockwiseFullyConnectedGraph graph(/*tokens=*/256, /*rows=*/1024,
                                     /*columns=*/2560, /*block=*/128);
  ASSERT_TRUE(graph.Supported());
  auto built = graph.Build();
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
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

}  // namespace
