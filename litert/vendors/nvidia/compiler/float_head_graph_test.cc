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

// A vocabulary head with float weights above the cap on the float weights of
// one FULLY_CONNECTED op (float_head_chunks.h), as a graph holds it, lowered
// by the graph builder with the cap forced low:
//  - the head and its soft-cap tail compute in FP32 over row ranges of the
//    weights and give the host's logits, across the ranges' boundaries and a
//    last range of fewer rows;
//  - the engine agrees with the one that takes the same head whole, within
//    the precision of the activations;
//  - without FP32 logits the ranges compute in the activation type;
//  - with LITERT_NVIDIA_TENSORRT_FLOAT_HEAD_CHUNKS=0, for a head that is not
//    terminal, and for a row above the cap, the op is not taken and the
//    compile log's token says why.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/float_head_chunks.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "tflite/schema/schema_generated.h"

namespace {

using litert::nvidia::quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;

// A head's sizes: the width of the activations and the vocabulary. With the
// cap below, 32 rows of weights fit a range: three whole ranges and one of
// four rows.
constexpr int kDim = 64;
constexpr int kVocab = 100;
constexpr char kCapBytes[] = "8192";
constexpr int kRanges = 4;
constexpr float kSoftCap = 30.0f;

constexpr char kCapVariable[] = "LITERT_NVIDIA_TENSORRT_MAX_FC_WEIGHT_BYTES";
constexpr char kSwitch[] = "LITERT_NVIDIA_TENSORRT_FLOAT_HEAD_CHUNKS";
constexpr char kFp32Logits[] = "LITERT_NVIDIA_TENSORRT_FP32_LOGITS";

void SetEnvironment(const char* name, const char* value) {
#ifdef _WIN32
  _putenv_s(name, value == nullptr ? "" : value);
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

// The constants of a graph, which point into this storage.
struct Constants {
  std::vector<float> weights;  // [vocab, dim]
  float inverse_cap = 1.0f / kSoftCap;
  float cap = kSoftCap;
};

// Weights in [-1, 1): a row's product with activations of the same range
// stays far inside what the soft cap passes.
Constants MakeConstants() {
  Constants constants;
  constants.weights.resize(static_cast<size_t>(kVocab) * kDim);
  uint32_t state = 2463534242u;
  for (float& value : constants.weights) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    value = static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
  }
  return constants;
}

LiteRtTensorT& FloatConstant(Graph* graph, const char* name,
                             std::vector<int32_t> dims, const float* values,
                             size_t count) {
  auto& tensor = graph->Tensor(name, kF32, std::move(dims));
  SetWeightsFromUnownedBuffer(
      tensor.Weights(),
      litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(values),
                                 count * sizeof(float)));
  return tensor;
}

LiteRtTensorT& Scaled(Graph* graph, LiteRtTensorT& x, LiteRtTensorT& factor,
                      const char* name, int rows = 1) {
  auto& out = graph->Tensor(name, kF32, {1, rows, kVocab});
  auto& op = graph->Op(kLiteRtOpCodeTflMul, {&x, &factor}, {&out});
  tflite::BuiltinOptionsUnion options;
  options.Set(tflite::MulOptionsT{});
  litert::internal::SetTflOptions(op, std::move(options));
  return out;
}

// hidden [1, rows, dim] -> FULLY_CONNECTED -> output = cap * tanh(. / cap),
// an output of the graph; with `terminal` false a LOGISTIC of the head's
// result instead. Returns the head.
LiteRtOpT& BuildHead(Graph* graph, const Constants& constants,
                     bool terminal = true, int rows = 1,
                     const char* input_name = "hidden",
                     const char* output_name = "logits") {
  auto& hidden = graph->Input(input_name, kF32, {1, rows, kDim});
  auto& weights =
      FloatConstant(graph, "head_weights", {kVocab, kDim},
                    constants.weights.data(), constants.weights.size());
  auto& raw = graph->Tensor("raw_logits", kF32, {1, rows, kVocab});
  auto& head =
      graph->Op(kLiteRtOpCodeTflFullyConnected, {&hidden, &weights}, {&raw});
  tflite::FullyConnectedOptionsT head_options;
  head_options.keep_num_dims = true;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(head_options));
  litert::internal::SetTflOptions(head, std::move(options));
  if (!terminal) {
    auto& probabilities = graph->Tensor(output_name, kF32, {1, rows, kVocab});
    graph->Op(kLiteRtOpCodeTflLogistic, {&raw}, {&probabilities});
    graph->Output(probabilities);
    return head;
  }
  auto& scaled =
      Scaled(graph, raw,
             FloatConstant(graph, "inverse_cap", {}, &constants.inverse_cap, 1),
             "scaled_logits", rows);
  auto& squashed = graph->Tensor("squashed_logits", kF32, {1, rows, kVocab});
  graph->Op(kLiteRtOpCodeTflTanh, {&scaled}, {&squashed});
  graph->Output(Scaled(graph, squashed,
                       FloatConstant(graph, "cap", {}, &constants.cap, 1),
                       output_name, rows));
  return head;
}

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

// Activations that FLOAT32 and BF16 hold exactly, so that the engine, whose
// activations are BF16, computes from the values the host does.
std::vector<float> Hidden() {
  std::vector<float> hidden(kDim);
  uint32_t state = 88172645u;
  for (float& value : hidden) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    value =
        static_cast<float>(static_cast<int>(state >> 9) % 255 - 127) / 64.0f;
  }
  return hidden;
}

// The logits in double.
std::vector<double> HostLogits(const Constants& constants,
                               const std::vector<float>& hidden) {
  std::vector<double> logits(kVocab);
  for (int row = 0; row < kVocab; ++row) {
    double sum = 0.0;
    for (int d = 0; d < kDim; ++d) {
      sum += static_cast<double>(
                 constants.weights[static_cast<size_t>(row) * kDim + d]) *
             hidden[d];
    }
    logits[row] = static_cast<double>(constants.cap) *
                  std::tanh(sum * static_cast<double>(constants.inverse_cap));
  }
  return logits;
}

// The engine of the head's graph, run once: its logits. When `build_log` is
// non-null, captures stderr during engine compilation.
void BuildAndRun(const Constants& constants, const std::vector<float>& hidden,
                 std::vector<float>* logits, int rows = 1,
                 const char* input_name = "hidden",
                 const char* output_name = "logits",
                 std::string* build_log = nullptr) {
  ASSERT_EQ(hidden.size(), static_cast<size_t>(rows) * kDim);
  Graph graph;
  BuildHead(&graph, constants, /*terminal=*/true, rows, input_name,
            output_name);
  const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                            &graph.Get());
  for (const auto& op : subgraph.Ops()) {
    ASSERT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
        << "op code " << op.Code();
  }
  if (build_log != nullptr) {
    testing::internal::CaptureStderr();
  }
  auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
  if (build_log != nullptr) {
    *build_log = testing::internal::GetCapturedStderr();
  }
  ASSERT_TRUE(built.HasValue()) << built.Error().Message();
  ASSERT_EQ(built->input_names.size(), 1u);
  ASSERT_EQ(built->output_names.size(), 1u);
  litert::nvidia::TensorRtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime(
      nvinfer1::createInferRuntime(logger));
  ASSERT_NE(runtime, nullptr);
  std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
      built->engine.data(), built->engine.size()));
  ASSERT_NE(engine, nullptr);
  // FLOAT32 at the engine's boundary in both directions.
  const char* input = built->input_names[0].c_str();
  const char* output = built->output_names[0].c_str();
  ASSERT_EQ(engine->getTensorDataType(input), nvinfer1::DataType::kFLOAT);
  ASSERT_EQ(engine->getTensorDataType(output), nvinfer1::DataType::kFLOAT);
  std::unique_ptr<nvinfer1::IExecutionContext> context(
      engine->createExecutionContext());
  ASSERT_NE(context, nullptr);
  const size_t input_bytes = static_cast<size_t>(rows) * kDim * sizeof(float);
  const size_t output_bytes =
      static_cast<size_t>(rows) * kVocab * sizeof(float);
  void* input_device = nullptr;
  void* output_device = nullptr;
  ASSERT_EQ(cudaMalloc(&input_device, input_bytes), cudaSuccess);
  ASSERT_EQ(cudaMalloc(&output_device, output_bytes), cudaSuccess);
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(input_device, hidden.data(), input_bytes,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  EXPECT_TRUE(context->setTensorAddress(input, input_device));
  EXPECT_TRUE(context->setTensorAddress(output, output_device));
  EXPECT_TRUE(context->enqueueV3(stream));
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  logits->resize(static_cast<size_t>(rows) * kVocab);
  EXPECT_EQ(cudaMemcpy(logits->data(), output_device, output_bytes,
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  cudaStreamDestroy(stream);
  cudaFree(input_device);
  cudaFree(output_device);
}

// Every logit within `tolerance` of the largest magnitude among `want`.
void ExpectNear(const std::vector<float>& got, const std::vector<double>& want,
                double tolerance) {
  ASSERT_EQ(got.size(), want.size());
  double scale = 1.0;
  for (const double value : want) {
    scale = std::max(scale, std::fabs(value));
  }
  for (size_t i = 0; i < got.size(); ++i) {
    EXPECT_NEAR(got[i], want[i], tolerance * scale) << "logit " << i;
  }
}

class FloatHeadGraphTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
    ClearEnvironment();
  }
  void TearDown() override { ClearEnvironment(); }

  static void ClearEnvironment() {
    for (const char* name : {kCapVariable, kSwitch, kFp32Logits}) {
      SetEnvironment(name, nullptr);
    }
  }
};

TEST_F(FloatHeadGraphTest, ComputesTheHeadAndItsTailInFp32OverRowRanges) {
  const Constants constants = MakeConstants();
  const std::vector<float> hidden = Hidden();
  SetEnvironment(kCapVariable, kCapBytes);
  ASSERT_EQ(
      litert::nvidia::PlanFloatHeadChunks(kVocab, kDim, sizeof(float), 8192)
          ->size(),
      static_cast<size_t>(kRanges));
  std::vector<float> logits;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(constants, hidden, &logits));
  // FP32 products of FP32 weights: the host's logits to FP32's precision,
  // which no 16-bit product over these values reaches.
  ExpectNear(logits, HostLogits(constants, hidden), 1.0e-5);
}

TEST_F(FloatHeadGraphTest, AgreesWithTheHeadTakenWhole) {
  const Constants constants = MakeConstants();
  const std::vector<float> hidden = Hidden();
  // Under the default cap the head is one product in the activation type.
  std::vector<float> whole;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(constants, hidden, &whole));
  SetEnvironment(kCapVariable, kCapBytes);
  std::vector<float> ranges;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(constants, hidden, &ranges));
  ExpectNear(whole, std::vector<double>(ranges.begin(), ranges.end()), 3.0e-2);
}

TEST_F(FloatHeadGraphTest, ComputesInTheActivationTypeWithoutFp32Logits) {
  const Constants constants = MakeConstants();
  const std::vector<float> hidden = Hidden();
  SetEnvironment(kCapVariable, kCapBytes);
  SetEnvironment(kFp32Logits, "0");
  std::vector<float> logits;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(constants, hidden, &logits));
  ExpectNear(logits, HostLogits(constants, hidden), 3.0e-2);
}

TEST_F(FloatHeadGraphTest, AHeadUnderTheCapIsNotTracked) {
  const Constants constants = MakeConstants();
  Graph graph;
  LiteRtOpT& head = BuildHead(&graph, constants);
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(View(head)));
  EXPECT_EQ(litert::nvidia::DescribeTrackedTensorRtOp(View(head)).kind,
            nullptr);
}

TEST_F(FloatHeadGraphTest, SwitchOffLeavesTheHeadToTheCpu) {
  const Constants constants = MakeConstants();
  Graph graph;
  LiteRtOpT& head = BuildHead(&graph, constants);
  SetEnvironment(kCapVariable, kCapBytes);
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(View(head)));
  auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(head));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kFloatHeadTrackedKind);
  EXPECT_EQ(tracked.reject_reason, nullptr);

  SetEnvironment(kSwitch, "0");
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(View(head)));
  tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(head));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kFloatHeadTrackedKind);
  EXPECT_STREQ(tracked.reject_reason, litert::nvidia::kFloatHeadSwitchOff);
}

TEST_F(FloatHeadGraphTest, AHeadThatIsNotTerminalStaysOnTheCpu) {
  const Constants constants = MakeConstants();
  Graph graph;
  LiteRtOpT& head = BuildHead(&graph, constants, /*terminal=*/false);
  // Under the default cap it is a product like any other.
  EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(View(head)));
  SetEnvironment(kCapVariable, kCapBytes);
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(View(head)));
  const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(head));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kFloatHeadTrackedKind);
  EXPECT_STREQ(tracked.reject_reason, litert::nvidia::kFloatHeadNotTerminal);
}

TEST_F(FloatHeadGraphTest, ARowAboveTheCapHasNoPlan) {
  const Constants constants = MakeConstants();
  Graph graph;
  LiteRtOpT& head = BuildHead(&graph, constants);
  // A row of the weights is 256 bytes.
  SetEnvironment(kCapVariable, "255");
  EXPECT_FALSE(litert::nvidia::IsTensorRtOpSupported(View(head)));
  const auto tracked = litert::nvidia::DescribeTrackedTensorRtOp(View(head));
  EXPECT_STREQ(tracked.kind, litert::nvidia::kFloatHeadTrackedKind);
  EXPECT_STREQ(tracked.reject_reason, litert::nvidia::kFloatHeadChunkPlan);
}

TEST_F(FloatHeadGraphTest, UnnamedMultiRowHeadComputesInFp32AndMatchesOneRow) {
  constexpr int kRows = 4;
  const Constants constants = MakeConstants();
  // Distinct BF16-exact rows.
  std::vector<float> multi_hidden(static_cast<size_t>(kRows) * kDim);
  uint32_t state = 135792468u;
  for (float& value : multi_hidden) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    value =
        static_cast<float>(static_cast<int>(state >> 9) % 255 - 127) / 64.0f;
  }
  SetEnvironment(kCapVariable, kCapBytes);

  std::vector<float> multi_logits;
  std::string build_log;
  ASSERT_NO_FATAL_FAILURE(BuildAndRun(constants, multi_hidden, &multi_logits,
                                      kRows, /*input_name=*/"embeddings",
                                      /*output_name=*/"scores", &build_log));
  EXPECT_NE(build_log.find("lowered in FP32 (float_chunks"), std::string::npos)
      << build_log;
  ASSERT_EQ(multi_logits.size(), static_cast<size_t>(kRows) * kVocab);

  for (int row = 0; row < kRows; ++row) {
    SCOPED_TRACE(row);
    const std::vector<float> single_hidden(
        multi_hidden.begin() + static_cast<ptrdiff_t>(row) * kDim,
        multi_hidden.begin() + static_cast<ptrdiff_t>(row + 1) * kDim);
    std::vector<float> single_logits;
    ASSERT_NO_FATAL_FAILURE(BuildAndRun(constants, single_hidden,
                                        &single_logits, /*rows=*/1,
                                        /*input_name=*/"embeddings",
                                        /*output_name=*/"scores"));
    const std::vector<float> multi_row(
        multi_logits.begin() + static_cast<ptrdiff_t>(row) * kVocab,
        multi_logits.begin() + static_cast<ptrdiff_t>(row + 1) * kVocab);
    // Measured on an sm_89 device: the product of several rows differs from
    // the one-row product by up to 2.5e-4 of the largest logit, with
    // LITERT_NVIDIA_TENSORRT_ALLOW_TF32 set or not. The cause inside
    // TensorRT-RTX is not established. 3.0e-3 holds there and stays below
    // the error of a BF16 head (about 9e-3).
    ExpectNear(multi_row,
               std::vector<double>(single_logits.begin(), single_logits.end()),
               3.0e-3);
  }
}

}  // namespace
