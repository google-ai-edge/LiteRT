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

// A Gated DeltaNet mixer as an exported graph holds it -- odml.short_conv_step
// over a channels-last state, then odml.gated_delta_block over the recurrent
// state -- next to a delay stage (a short convolution that names no
// activation), lowered by the graph builder and run step by step with every
// state in place (as LiteRT-LM binds it), against the host references of
// trtllm/gated_delta_reference.h: decode steps, the constant mask a decode
// graph passes, and right-padded prefill chunks. Then the graph of a pass
// that also gives the states as they were after each of its rows, whose
// states have several readers, against the engines of the graphs above.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "cuda_runtime_api.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/tensorrt_graph_builder.h"
#include "litert/vendors/nvidia/tensorrt_logger.h"
#include "NvInfer.h"
#include "litert/vendors/nvidia/trtllm/gated_delta.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_reference.h"
#include "litert/vendors/nvidia/trtllm/qsa_reference.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace {

namespace ref = litert::nvidia::gated_delta_reference;
using litert::nvidia::quant_test::Graph;

// A reduced mixer: 4 value heads of 32 on 2 key heads of 64, a convolution
// of 4 taps over its 384 channels, and a delay stage of 4 taps over 48.
constexpr int kKeyHeads = 2;
constexpr int kValueHeads = 4;
constexpr int kKeyDim = 64;
constexpr int kValueDim = 32;
constexpr int kKeys = kKeyHeads * kKeyDim;
constexpr int kValues = kValueHeads * kValueDim;
constexpr int kChannels = 2 * kKeys + kValues;
constexpr int kGates = kValues + 2 * kValueHeads;
constexpr int kTaps = 4;
constexpr int kDelayChannels = 48;
constexpr float kEps = 1e-6f;
constexpr float kNormEps = 1e-5f;

class Random {
 public:
  explicit Random(uint32_t seed) : state_(seed * 2654435761u + 7u) {}
  float Next() {  // [-1, 1)
    state_ = state_ * 1664525u + 1013904223u;
    return static_cast<float>(state_ >> 8) / 8388608.0f - 1.0f;
  }
  std::vector<float> Values(size_t count, float range = 1.0f) {
    std::vector<float> values(count);
    for (auto& value : values) value = Next() * range;
    return values;
  }

 private:
  uint32_t state_;
};

// The values a FLOAT32 graph input has inside the engine (BF16 activations).
std::vector<float> AsBf16(std::vector<float> values) {
  for (auto& value : values) {
    value = litert::nvidia::qsa_reference::Bf16BitsToFloat(
        litert::nvidia::qsa_reference::FloatToBf16Bits(value));
  }
  return values;
}

template <typename T>
std::vector<T> FromBytes(const std::vector<uint8_t>& bytes) {
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

// The mask operand of the block: none, the constant a decode graph passes
// (ones, or zeros for a constant that drops its row), or a graph input, with
// which the convolutions take the count of valid rows.
enum class Mask { kNone, kConstantOnes, kConstantZeros, kInput };

// The mixer's graph for steps of `tokens` rows. Inputs, in order: x, zba, the
// convolution's state, the recurrent state, the delay stage's input and its
// state, then with Mask::kInput the mask and the count of valid rows.
// Outputs: the block's rows, the convolution's rows, the three states in the
// inputs' order with the delayed rows before the delay stage's.
struct MixerGraph {
  Graph graph;
  Mask mask;
  bool sigmoid_gate;
  std::vector<float> conv_weight, delay_weight, a_log, dt_bias, norm_weight;
  std::vector<float> constant_mask;

  MixerGraph(int tokens, Mask mask_kind, bool sigmoid = false)
      : mask(mask_kind), sigmoid_gate(sigmoid) {
    Random random(4321);
    conv_weight = random.Values(static_cast<size_t>(kTaps) * kChannels);
    // The delay stage: its oldest tap alone, at one.
    delay_weight.assign(static_cast<size_t>(kTaps) * kDelayChannels, 0.0f);
    std::fill(delay_weight.begin(), delay_weight.begin() + kDelayChannels,
              1.0f);
    a_log = random.Values(kValueHeads, 1.25f);
    for (auto& value : a_log) value -= 0.75f;
    dt_bias = random.Values(kValueHeads);
    norm_weight = random.Values(kValueDim, 0.5f);
    for (auto& value : norm_weight) value += 1.0f;
    constant_mask.assign(tokens,
                         mask_kind == Mask::kConstantOnes ? 1.0f : 0.0f);

    const auto f32 = kLiteRtElementTypeFloat32;
    auto& x = graph.Input("x", f32, {1, tokens, kChannels});
    auto& zba = graph.Input("zba", f32, {1, tokens, kGates});
    auto& conv_state =
        graph.Input("kv_cache_c_0", f32, {1, kTaps - 1, kChannels});
    auto& state =
        graph.Input("kv_cache_r_0", f32, {1, kValueHeads, kKeyDim, kValueDim});
    auto& delay_x = graph.Input("delay_x", f32, {1, tokens, kDelayChannels});
    auto& delay_state =
        graph.Input("kv_cache_ple_c_0_0", f32, {1, kTaps - 1, kDelayChannels});
    LiteRtTensorT* mask_tensor = nullptr;
    LiteRtTensorT* valid = nullptr;
    if (mask_kind == Mask::kInput) {
      mask_tensor = &graph.Input("valid_mask", f32, {1, tokens});
      valid = &graph.Input("num_valid", kLiteRtElementTypeInt32, {1});
    } else if (mask_kind != Mask::kNone) {
      mask_tensor = &FloatConstant("valid_mask", {1, tokens}, constant_mask);
    }

    auto& conv_w =
        FloatConstant("conv_weight", {1, kTaps, kChannels}, conv_weight);
    auto& conv_out = graph.Tensor("conv_out", f32, {1, tokens, kChannels});
    auto& conv_state_out =
        graph.Tensor("kv_cache_c_0_out", f32, {1, kTaps - 1, kChannels});
    std::vector<LiteRtTensorT*> conv_inputs = {&x, &conv_state, &conv_w};
    if (valid != nullptr) conv_inputs.push_back(valid);
    graph.Composite("odml.short_conv_step",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("conv_L_cache", kTaps);
                      attributes->Bool("is_gated", false);
                      attributes->Bool("use_silu", true);
                    },
                    conv_inputs, {&conv_out, &conv_state_out});

    auto& a_log_t = FloatConstant("a_log", {kValueHeads}, a_log);
    auto& dt_bias_t = FloatConstant("dt_bias", {kValueHeads}, dt_bias);
    auto& norm_t = FloatConstant("norm_weight", {kValueDim}, norm_weight);
    auto& out = graph.Tensor("out", f32, {1, tokens, kValues});
    auto& state_out = graph.Tensor("kv_cache_r_0_out", f32,
                                   {1, kValueHeads, kKeyDim, kValueDim});
    std::vector<LiteRtTensorT*> block_inputs = {&conv_out,  &zba,    &a_log_t,
                                                &dt_bias_t, &norm_t, &state};
    if (mask_tensor != nullptr) block_inputs.push_back(mask_tensor);
    graph.Composite("odml.gated_delta_block",
                    [sigmoid](flexbuffers::Builder* attributes) {
                      attributes->Float("eps", kEps);
                      attributes->Int("mode", 0);
                      attributes->Float("norm_eps", kNormEps);
                      if (sigmoid)
                        attributes->String("output_gate_type", "sigmoid");
                    },
                    block_inputs, {&out, &state_out});

    // The delay stage says nothing of an activation: it has none.
    auto& delay_w =
        FloatConstant("delay_weight", {1, kTaps, kDelayChannels}, delay_weight);
    auto& delayed = graph.Tensor("delayed", f32, {1, tokens, kDelayChannels});
    auto& delay_state_out = graph.Tensor("kv_cache_ple_c_0_0_out", f32,
                                         {1, kTaps - 1, kDelayChannels});
    std::vector<LiteRtTensorT*> delay_inputs = {&delay_x, &delay_state,
                                                &delay_w};
    if (valid != nullptr) delay_inputs.push_back(valid);
    graph.Composite("odml.short_conv_step",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("conv_L_cache", kTaps);
                      attributes->Bool("is_gated", false);
                    },
                    delay_inputs, {&delayed, &delay_state_out});

    for (auto* output : {&out, &conv_out, &conv_state_out, &state_out, &delayed,
                         &delay_state_out}) {
      graph.Output(*output);
    }
  }

  LiteRtTensorT& FloatConstant(const char* name, std::vector<int32_t> dims,
                               const std::vector<float>& values) {
    auto& tensor = graph.Tensor(name, kLiteRtElementTypeFloat32, dims);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(values.data(), values.size() * 4));
    return tensor;
  }
};

// The indexes of the graph's outputs.
enum OutputIndex {
  kOut = 0,
  kConvOut = 1,
  kConvState = 2,
  kState = 3,
  kDelayed = 4,
  kDelayState = 5,
};

// The engine of a mixer graph with a device buffer per input and output, the
// state outputs in their inputs' buffers. Every boundary tensor has four
// bytes per element (FLOAT32, and the INT32 count of valid rows).
class Session {
 public:
  void Build(MixerGraph* mixer) {
    // LiteRT-LM binds a state's input and output to one buffer.
    Build(&mixer->graph, mixer->mask == Mask::kInput ? 8u : 6u, 6u,
          {{kConvState, 2}, {kState, 3}, {kDelayState, 5}});
  }

  // The engine of `graph`, of `inputs` inputs and `outputs` outputs; each
  // (output, input) of `in_place` in one buffer.
  void Build(Graph* graph, size_t inputs, size_t outputs,
             const std::vector<std::pair<int, int>>& in_place) {
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &graph->Get());
    for (const auto& op : subgraph.Ops()) {
      EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
          << "op code " << op.Code();
    }
    auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    input_names_ = built->input_names;
    output_names_ = built->output_names;
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(built->engine.data(),
                                                  built->engine.size()));
    ASSERT_NE(engine_, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine_->createEngineInspector());
    layers_ = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kJSON);
    context_.reset(engine_->createExecutionContext());
    ASSERT_NE(context_, nullptr);
    ASSERT_EQ(input_names_.size(), inputs);
    ASSERT_EQ(output_names_.size(), outputs);
    inputs_.assign(input_names_.size(), nullptr);
    outputs_.assign(output_names_.size(), nullptr);
    for (size_t i = 0; i < inputs_.size(); ++i) {
      input_bytes_.push_back(Bytes(input_names_[i]));
      ASSERT_GT(input_bytes_[i], 0u) << input_names_[i];
      ASSERT_EQ(cudaMalloc(&inputs_[i], input_bytes_[i]), cudaSuccess);
      ASSERT_TRUE(
          context_->setTensorAddress(input_names_[i].c_str(), inputs_[i]));
    }
    for (const auto& [output, input] : in_place) {
      outputs_[output] = inputs_[input];
    }
    for (size_t i = 0; i < outputs_.size(); ++i) {
      output_bytes_.push_back(Bytes(output_names_[i]));
      ASSERT_GT(output_bytes_[i], 0u) << output_names_[i];
      if (outputs_[i] == nullptr) {
        ASSERT_EQ(cudaMalloc(&outputs_[i], output_bytes_[i]), cudaSuccess);
        owned_.push_back(outputs_[i]);
      }
      ASSERT_TRUE(
          context_->setTensorAddress(output_names_[i].c_str(), outputs_[i]));
    }
    ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
  }

  ~Session() {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    for (void* pointer : inputs_) cudaFree(pointer);
    for (void* pointer : owned_) cudaFree(pointer);
  }

  template <typename T>
  void SetInput(int index, const std::vector<T>& host) {
    ASSERT_EQ(host.size() * sizeof(T), input_bytes_[index])
        << input_names_[index];
    ASSERT_EQ(cudaMemcpy(inputs_[index], host.data(), input_bytes_[index],
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  void Run() {
    ASSERT_TRUE(context_->enqueueV3(stream_));
    ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }
  std::vector<float> Output(int index) {
    std::vector<uint8_t> host(output_bytes_[index]);
    EXPECT_EQ(cudaMemcpy(host.data(), outputs_[index], host.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return FromBytes<float>(host);
  }
  bool LayersMention(const std::string& text) const {
    return layers_.find(text) != std::string::npos;
  }
  const std::vector<std::string>& output_names() const { return output_names_; }

 private:
  // The bytes of a boundary tensor, 0 for one that does not have four bytes
  // per element.
  size_t Bytes(const std::string& name) const {
    const nvinfer1::DataType type = engine_->getTensorDataType(name.c_str());
    if (type != nvinfer1::DataType::kFLOAT &&
        type != nvinfer1::DataType::kINT32) {
      return 0;
    }
    const nvinfer1::Dims dims = engine_->getTensorShape(name.c_str());
    size_t count = 1;
    for (int d = 0; d < dims.nbDims; ++d) {
      count *= static_cast<size_t>(dims.d[d]);
    }
    return count * 4;
  }

  litert::nvidia::TensorRtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<std::string> input_names_, output_names_;
  std::vector<void*> inputs_, outputs_, owned_;
  std::vector<size_t> input_bytes_, output_bytes_;
  std::string layers_;
  cudaStream_t stream_ = nullptr;
};

// The mixer's states on the host, as the engine holds them: FP32.
struct State {
  std::vector<float> conv, recurrent, delay;
};

State RandomState(uint32_t seed) {
  Random random(seed);
  State state;
  state.conv = random.Values(static_cast<size_t>(kTaps - 1) * kChannels);
  state.recurrent = random.Values(
      static_cast<size_t>(kValueHeads) * kKeyDim * kValueDim, 0.5f);
  state.delay = random.Values(static_cast<size_t>(kTaps - 1) * kDelayChannels);
  return state;
}

// Within the rounding of a BF16 activation, which is what the engine holds
// between the graph's ops and at its float outputs.
void ExpectNear(const std::vector<float>& got, const std::vector<float>& want,
                const char* what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], 1e-2f * (1.0f + std::fabs(want[i])))
        << what << " " << i;
  }
}

// One step of `tokens` rows of which the first `valid` are real, run on the
// engine and the references, compared, the states carried on.
void Step(Session& session, MixerGraph& mixer, State& state, int tokens,
          int valid, uint32_t seed) {
  SCOPED_TRACE(::testing::Message()
               << "tokens=" << tokens << " valid=" << valid);
  const bool masked = mixer.mask == Mask::kInput;
  Random random(seed);
  const auto x = random.Values(static_cast<size_t>(tokens) * kChannels);
  const auto zba = random.Values(static_cast<size_t>(tokens) * kGates, 4.0f);
  const auto delay_x =
      random.Values(static_cast<size_t>(tokens) * kDelayChannels);
  std::vector<float> row_mask(tokens, 0.0f);
  std::fill(row_mask.begin(), row_mask.begin() + valid, 1.0f);
  session.SetInput(0, x);
  session.SetInput(1, zba);
  session.SetInput(2, state.conv);
  session.SetInput(3, state.recurrent);
  session.SetInput(4, delay_x);
  session.SetInput(5, state.delay);
  if (masked) {
    session.SetInput(6, row_mask);
    session.SetInput(7, std::vector<int32_t>{valid});
  }
  ASSERT_NO_FATAL_FAILURE(session.Run());
  const std::optional<int32_t> valid_len =
      masked ? std::optional<int32_t>(valid) : std::nullopt;

  // The convolution, on the values the engine holds of its input.
  const LiteRtNvidiaShortConvParams conv = {kChannels, tokens, kTaps,
                                            /*silu=*/1, /*channels_last=*/1};
  std::vector<float> want_conv, want_conv_state;
  ref::ShortConv(conv, AsBf16(x), state.conv, mixer.conv_weight, valid_len,
                 want_conv, want_conv_state);
  const auto conv_out = session.Output(kConvOut);
  ASSERT_NO_FATAL_FAILURE(ExpectNear(conv_out, want_conv, "conv_out"));
  const auto conv_state = session.Output(kConvState);
  ASSERT_NO_FATAL_FAILURE(
      ExpectNear(conv_state, want_conv_state, "conv state"));

  // The block, on the convolution's rows as the engine hands them on.
  LiteRtNvidiaGatedDeltaBlockParams block = {};
  block.tokens = tokens;
  block.key_heads = kKeyHeads;
  block.value_heads = kValueHeads;
  block.key_dim = kKeyDim;
  block.value_dim = kValueDim;
  block.eps = kEps;
  block.norm_eps = kNormEps;
  block.sigmoid_gate = mixer.sigmoid_gate ? 1 : 0;
  ref::BlockOperands operands;
  operands.conv_out = conv_out;
  operands.zba = AsBf16(zba);
  operands.a_log = mixer.a_log;
  operands.dt_bias = mixer.dt_bias;
  operands.norm_weight = mixer.norm_weight;
  operands.state = state.recurrent;
  if (masked) {
    operands.mask = row_mask;
  } else if (mixer.mask != Mask::kNone) {
    operands.mask = mixer.constant_mask;
  }
  std::vector<float> want_out, want_state;
  ref::Block(block, operands, want_out, want_state);
  const auto out = session.Output(kOut);
  ASSERT_NO_FATAL_FAILURE(ExpectNear(out, want_out, "out"));
  const auto recurrent = session.Output(kState);
  ASSERT_NO_FATAL_FAILURE(ExpectNear(recurrent, want_state, "state"));
  // The rows a mask drops are zeros, not small values.
  if (operands.mask.has_value()) {
    for (int t = 0; t < tokens; ++t) {
      if ((*operands.mask)[t] != 0.0f) continue;
      for (int i = 0; i < kValues; ++i) {
        ASSERT_EQ(out[static_cast<size_t>(t) * kValues + i], 0.0f)
            << "row " << t << " value " << i;
      }
    }
  }

  // The delay stage: no activation, so its rows are those of its window.
  const LiteRtNvidiaShortConvParams delay = {kDelayChannels, tokens, kTaps,
                                             /*silu=*/0, /*channels_last=*/1};
  std::vector<float> want_delayed, want_delay_state;
  ref::ShortConv(delay, AsBf16(delay_x), state.delay, mixer.delay_weight,
                 valid_len, want_delayed, want_delay_state);
  ASSERT_NO_FATAL_FAILURE(
      ExpectNear(session.Output(kDelayed), want_delayed, "delayed"));
  const auto delay_state = session.Output(kDelayState);
  ASSERT_NO_FATAL_FAILURE(
      ExpectNear(delay_state, want_delay_state, "delay state"));

  state.conv = conv_state;
  state.recurrent = recurrent;
  state.delay = delay_state;
}

void CheckLowered(const Session& session) {
  EXPECT_TRUE(session.LayersMention("cuda_short_conv"));
  EXPECT_TRUE(session.LayersMention("cuda_gated_delta_block"));
  // The states name the inputs that the plugins write them over, for the
  // runtime: the convolution's state (input 2), the recurrent state (3) and
  // the delay stage's (5). The rows carry no mark.
  const auto& outputs = session.output_names();
  ASSERT_EQ(outputs.size(), 6u);
  const int marks[6] = {-1, -1, 2, 3, -1, 5};
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(outputs[i]), marks[i])
        << outputs[i];
  }
}

TEST(GatedDeltaBlockGraphTest, DecodeSteps) {
  MixerGraph mixer(/*tokens=*/1, Mask::kNone);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&mixer));
  CheckLowered(session);
  State state = RandomState(1);
  for (int step = 0; step < 6; ++step) {
    ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 1, 1, 100 + step));
  }
}

// A decode graph passes the block a constant mask of ones, which the
// lowering drops.
TEST(GatedDeltaBlockGraphTest, DecodeStepsUnderAConstantMaskOfOnes) {
  MixerGraph mixer(/*tokens=*/1, Mask::kConstantOnes, /*sigmoid=*/true);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&mixer));
  CheckLowered(session);
  State state = RandomState(2);
  for (int step = 0; step < 4; ++step) {
    ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 1, 1, 200 + step));
  }
}

// A constant mask that drops its row reaches the plugin: the block outputs
// zeros and keeps its state, while the convolutions move on.
TEST(GatedDeltaBlockGraphTest, DecodeStepUnderAConstantMaskOfZeros) {
  MixerGraph mixer(/*tokens=*/1, Mask::kConstantZeros);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&mixer));
  CheckLowered(session);
  State state = RandomState(3);
  const std::vector<float> before = state.recurrent;
  ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 1, 1, 300));
  EXPECT_EQ(state.recurrent, before);
}

TEST(GatedDeltaBlockGraphTest, VerifyStep) {
  MixerGraph mixer(/*tokens=*/4, Mask::kNone);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&mixer));
  CheckLowered(session);
  State state = RandomState(4);
  ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 4, 4, 400));
  ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 4, 4, 401));
}

TEST(GatedDeltaBlockGraphTest, RightPaddedPrefillChunks) {
  MixerGraph mixer(/*tokens=*/16, Mask::kInput);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&mixer));
  CheckLowered(session);
  State state = RandomState(5);
  // Chunks of a 37-token prompt: two full ones and a padded third (5 real
  // rows), then a chunk of padding alone and one with fewer real rows than
  // the convolutions keep of their history.
  ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 16, 16, 500));
  ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 16, 16, 501));
  ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 16, 5, 502));
  const State before = state;
  ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 16, 0, 503));
  EXPECT_EQ(state.conv, before.conv);
  EXPECT_EQ(state.recurrent, before.recurrent);
  EXPECT_EQ(state.delay, before.delay);
  ASSERT_NO_FATAL_FAILURE(Step(session, mixer, state, 16, 2, 504));
}

// What the lowerings do not take stays with LiteRT, whole.
TEST(GatedDeltaBlockGraphTest, LeavesOtherFormsToTheCpu) {
  const auto supported = [](Graph& graph) {
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &graph.Get());
    bool all = true;
    for (const auto& op : subgraph.Ops()) {
      all = all && litert::nvidia::IsTensorRtOpSupported(op);
    }
    return all;
  };
  const auto f32 = kLiteRtElementTypeFloat32;
  const std::vector<float> weight(static_cast<size_t>(kTaps) * kDelayChannels,
                                  0.5f);
  // A channels-last convolution that does not say it is ungated is gated, a
  // form the plugin does not have; one whose state is FLOAT16 is not the
  // FP32 state the plugin updates in place.
  for (const bool half_state : {false, true}) {
    Graph graph;
    auto& x = graph.Input("x", f32, {1, 1, kDelayChannels});
    auto& state = graph.Input("kv_cache_c_0",
                              half_state ? kLiteRtElementTypeFloat16 : f32,
                              {1, kTaps - 1, kDelayChannels});
    auto& w = graph.Tensor("w", f32, {1, kTaps, kDelayChannels});
    SetWeightsFromUnownedBuffer(
        w.Weights(),
        litert::BufferRef<uint8_t>(weight.data(), weight.size() * 4));
    auto& y = graph.Tensor("y", f32, {1, 1, kDelayChannels});
    auto& state_out = graph.Tensor("kv_cache_c_0_out",
                                   half_state ? kLiteRtElementTypeFloat16 : f32,
                                   {1, kTaps - 1, kDelayChannels});
    graph.Composite("odml.short_conv_step",
                    [half_state](flexbuffers::Builder* attributes) {
                      attributes->Int("conv_L_cache", kTaps);
                      if (half_state) attributes->Bool("is_gated", false);
                    },
                    {&x, &state, &w}, {&y, &state_out});
    graph.Output(y);
    graph.Output(state_out);
    EXPECT_FALSE(supported(graph)) << "half_state=" << half_state;
  }
}

// A constant of floats that `values`, which outlives the graph, holds.
LiteRtTensorT& FloatConstant(Graph& graph, const char* name,
                             std::vector<int32_t> dims,
                             const std::vector<float>& values) {
  auto& tensor = graph.Tensor(name, kLiteRtElementTypeFloat32, std::move(dims));
  SetWeightsFromUnownedBuffer(
      tensor.Weights(),
      litert::BufferRef<uint8_t>(values.data(), values.size() * 4));
  return tensor;
}

// The mixer's graph for a pass of `rows` rows that also gives its states as
// they were after each row but the last: the graph of a model that checks
// drafted rows, whose caller keeps the rows it accepts and the states after
// them. The recurrent state is read by a block per state: the block of all
// rows, and for each earlier row a block under the mask of the rows up to it
// (the mask of the rows times a constant), whose rows nothing reads. The
// convolution's state is read by the convolution and by a window,
// CONCATENATION(state, x), of which each state is a SLICE. Inputs, in order:
// x, zba, the convolution's state, the recurrent state, the mask of the rows
// and the count of valid rows. Outputs: the block's rows, the convolution's
// rows, the two states (as kOut to kState), then the recurrent state after
// each row but the last, then the convolution's.
struct RowStatesGraph {
  Graph graph;
  // The weights of the mixer `like`, copied: the graph's constants point
  // here.
  std::vector<float> conv_weight, a_log, dt_bias, norm_weight;
  std::deque<std::vector<float>> prefixes;

  RowStatesGraph(const MixerGraph& like, int rows)
      : conv_weight(like.conv_weight),
        a_log(like.a_log),
        dt_bias(like.dt_bias),
        norm_weight(like.norm_weight) {
    const auto f32 = kLiteRtElementTypeFloat32;
    const std::vector<int32_t> conv_state_dims = {1, kTaps - 1, kChannels};
    const std::vector<int32_t> state_dims = {1, kValueHeads, kKeyDim,
                                             kValueDim};
    auto& x = graph.Input("x", f32, {1, rows, kChannels});
    auto& zba = graph.Input("zba", f32, {1, rows, kGates});
    auto& conv_state = graph.Input("kv_cache_c_0", f32, conv_state_dims);
    auto& state = graph.Input("kv_cache_r_0", f32, state_dims);
    auto& mask = graph.Input("valid_mask", f32, {1, rows});
    auto& valid = graph.Input("num_valid", kLiteRtElementTypeInt32, {1});

    auto& conv_w =
        FloatConstant(graph, "conv_weight", {1, kTaps, kChannels}, conv_weight);
    auto& conv_out = graph.Tensor("conv_out", f32, {1, rows, kChannels});
    auto& conv_state_out =
        graph.Tensor("kv_cache_c_0_out", f32, conv_state_dims);
    graph.Composite("odml.short_conv_step",
                    [](flexbuffers::Builder* attributes) {
                      attributes->Int("conv_L_cache", kTaps);
                      attributes->Bool("is_gated", false);
                      attributes->Bool("use_silu", true);
                    },
                    {&x, &conv_state, &conv_w, &valid},
                    {&conv_out, &conv_state_out});

    auto& a_log_t = FloatConstant(graph, "a_log", {kValueHeads}, a_log);
    auto& dt_bias_t = FloatConstant(graph, "dt_bias", {kValueHeads}, dt_bias);
    auto& norm_t =
        FloatConstant(graph, "norm_weight", {kValueDim}, norm_weight);
    const auto block = [&](LiteRtTensorT& row_mask, LiteRtTensorT& rows_out,
                           LiteRtTensorT& state_out) {
      graph.Composite(
          "odml.gated_delta_block",
          [](flexbuffers::Builder* attributes) {
            attributes->Float("eps", kEps);
            attributes->Int("mode", 0);
            attributes->Float("norm_eps", kNormEps);
          },
          {&conv_out, &zba, &a_log_t, &dt_bias_t, &norm_t, &state, &row_mask},
          {&rows_out, &state_out});
    };
    auto& out = graph.Tensor("out", f32, {1, rows, kValues});
    auto& state_out = graph.Tensor("kv_cache_r_0_out", f32, state_dims);
    block(mask, out, state_out);
    std::vector<LiteRtTensorT*> outputs = {&out, &conv_out, &conv_state_out,
                                           &state_out};
    for (int row = 0; row + 1 < rows; ++row) {
      const std::string suffix = std::to_string(row);
      prefixes.emplace_back(rows, 0.0f);
      std::fill(prefixes.back().begin(), prefixes.back().begin() + row + 1,
                1.0f);
      auto& prefix = FloatConstant(graph, ("prefix" + suffix).c_str(),
                                   {1, rows}, prefixes.back());
      auto& row_mask =
          graph.Tensor(("row_mask" + suffix).c_str(), f32, {1, rows});
      auto& multiply =
          graph.Op(kLiteRtOpCodeTflMul, {&mask, &prefix}, {&row_mask});
      tflite::BuiltinOptionsUnion multiply_options;
      multiply_options.Set(tflite::MulOptionsT());
      litert::internal::SetTflOptions(multiply, std::move(multiply_options));
      auto& unread =
          graph.Tensor(("row_out" + suffix).c_str(), f32, {1, rows, kValues});
      auto& row_state = graph.Tensor(
          ("kv_cache_vstep" + suffix + "_r_0").c_str(), f32, state_dims);
      block(row_mask, unread, row_state);
      outputs.push_back(&row_state);
    }
    auto& window =
        graph.Tensor("conv_window", f32, {1, kTaps - 1 + rows, kChannels});
    auto& concatenate =
        graph.Op(kLiteRtOpCodeTflConcatenation, {&conv_state, &x}, {&window});
    tflite::ConcatenationOptionsT concatenation;
    concatenation.axis = 1;
    tflite::BuiltinOptionsUnion concatenation_options;
    concatenation_options.Set(std::move(concatenation));
    litert::internal::SetTflOptions(concatenate,
                                    std::move(concatenation_options));
    for (int row = 0; row + 1 < rows; ++row) {
      const std::string suffix = std::to_string(row);
      auto& row_state = graph.Tensor(
          ("kv_cache_vstep" + suffix + "_c_0").c_str(), f32, conv_state_dims);
      graph.Op(kLiteRtOpCodeTflSlice,
               {&window,
                &graph.Constant(("begin" + suffix).c_str(), {0, row + 1, 0}),
                &graph.Constant(("size" + suffix).c_str(), conv_state_dims)},
               {&row_state});
      outputs.push_back(&row_state);
    }
    for (auto* output : outputs) {
      graph.Output(*output);
    }
  }
};

// Within `bound` of the largest magnitude of `want`.
void ExpectClose(const std::vector<float>& got, const std::vector<float>& want,
                 float bound, const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  float largest = 0.0f;
  for (const float value : want) largest = std::max(largest, std::fabs(value));
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], bound * largest) << what << " " << i;
  }
}

// The same bits.
void ExpectSameBits(const std::vector<float>& got,
                    const std::vector<float>& want, const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  ASSERT_EQ(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)), 0)
      << what;
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, std::optional<std::string> value) : name_(name) {
    if (const char* prev = std::getenv(name); prev != nullptr) {
      previous_ = std::string(prev);
    }
    if (value.has_value()) {
      setenv(name_.c_str(), value->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  ~ScopedEnv() {
    if (previous_.has_value()) {
      setenv(name_.c_str(), previous_->c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::optional<std::string> previous_;
};

// A mixer preceded by blockwise INT4 input projections sharing one activation
// (matching the published Gated DeltaNet block pattern).
struct PublishedMixerOptions {
  int tokens = 1;
  Mask mask = Mask::kNone;
  bool sigmoid_gate = false;
  bool silu = true;
  bool extra_sibling_fc = false;
  bool zba_before_conv = false;
  bool expose_conv_out = false;
  bool separate_zba_input = false;
  bool emit_row_states = false;
  bool direct_conv_slice_when_folded = false;
  std::optional<std::vector<float>> conv_weight_override;
  std::optional<std::vector<float>> norm_weight_override;
};

constexpr int kProjIn = 64;
constexpr int kScaleBlock = 32;
constexpr int kExtraSiblingCols = 64;

struct PublishedMixerGraph {
  Graph graph;
  PublishedMixerOptions options;
  std::deque<std::vector<uint8_t>> packed_weights;
  std::deque<std::vector<uint16_t>> block_scales;
  std::deque<std::vector<float>> row_prefixes;
  std::vector<float> conv_weight, a_log, dt_bias, norm_weight, constant_mask;
  int conv_state_input_idx = -1;
  int state_input_idx = -1;
  int mask_input_idx = -1;
  int valid_input_idx = -1;
  int zba_x_input_idx = -1;
  int conv_state_output_idx = 1;
  int state_output_idx = 2;
  int first_row_state_output_idx = -1;

  explicit PublishedMixerGraph(PublishedMixerOptions opts)
      : options(std::move(opts)) {
    Random random(9876);
    conv_weight = options.conv_weight_override.has_value()
                      ? *options.conv_weight_override
                      : random.Values(static_cast<size_t>(kTaps) * kChannels);
    a_log = random.Values(kValueHeads, 1.25f);
    for (auto& value : a_log) value -= 0.75f;
    dt_bias = random.Values(kValueHeads);
    if (options.norm_weight_override.has_value()) {
      norm_weight = *options.norm_weight_override;
    } else {
      norm_weight = random.Values(kValueDim, 0.5f);
      for (auto& value : norm_weight) value += 1.0f;
    }
    constant_mask.assign(options.tokens,
                         options.mask == Mask::kConstantOnes ? 1.0f : 0.0f);

    const auto f32 = kLiteRtElementTypeFloat32;
    auto& x = graph.Input("x", f32, {1, options.tokens, kProjIn});
    LiteRtTensorT* zba_src = &x;
    int next_input = 1;
    if (options.separate_zba_input) {
      zba_x_input_idx = next_input++;
      zba_src = &graph.Input("zba_x", f32, {1, options.tokens, kProjIn});
    }
    conv_state_input_idx = next_input++;
    auto& conv_state =
        graph.Input("kv_cache_c_0", f32, {1, kTaps - 1, kChannels});
    state_input_idx = next_input++;
    auto& state =
        graph.Input("kv_cache_r_0", f32, {1, kValueHeads, kKeyDim, kValueDim});
    LiteRtTensorT* mask_tensor = nullptr;
    LiteRtTensorT* valid = nullptr;
    if (options.mask == Mask::kInput) {
      mask_input_idx = next_input++;
      mask_tensor = &graph.Input("valid_mask", f32, {1, options.tokens});
      valid_input_idx = next_input++;
      valid = &graph.Input("num_valid", kLiteRtElementTypeInt32, {1});
    } else if (options.mask != Mask::kNone) {
      mask_tensor =
          &FloatConstant("valid_mask", {1, options.tokens}, constant_mask);
    }

    auto add_blockwise_fc = [&](const char* prefix, LiteRtTensorT& in_tensor,
                                int rows, uint32_t seed) -> LiteRtTensorT& {
      Random w_rng(seed);
      packed_weights.emplace_back(static_cast<size_t>(rows) * (kProjIn / 2));
      for (uint8_t& byte : packed_weights.back()) {
        const uint8_t lo = static_cast<uint8_t>(
            std::clamp<int>(static_cast<int>(w_rng.Next() * 7.0f), -7, 7) &
            0x0f);
        const uint8_t hi = static_cast<uint8_t>(
            std::clamp<int>(static_cast<int>(w_rng.Next() * 7.0f), -7, 7) &
            0x0f);
        byte = static_cast<uint8_t>(lo | (hi << 4));
      }
      // Small finite FP16 scales in [2^-6, 2^-4] so projections stay well
      // inside BF16 normal range.
      block_scales.emplace_back(static_cast<size_t>(rows) *
                                (kProjIn / kScaleBlock));
      for (size_t i = 0; i < block_scales.back().size(); ++i) {
        block_scales.back()[i] =
            static_cast<uint16_t>(0x2400u + ((i * 37u + seed) & 0x07ffu));
      }
      const std::string p(prefix);
      auto& scales_t =
          graph.Tensor((p + "_scales").c_str(), kLiteRtElementTypeFloat16,
                       {rows, kProjIn / kScaleBlock});
      SetWeightsFromUnownedBuffer(
          scales_t.Weights(),
          litert::BufferRef<uint8_t>(
              reinterpret_cast<const uint8_t*>(block_scales.back().data()),
              block_scales.back().size() * sizeof(uint16_t)));
      auto& weights_t = graph.Tensor((p + "_weights").c_str(),
                                     kLiteRtElementTypeInt4, {rows, kProjIn});
      SetWeightsFromUnownedBuffer(
          weights_t.Weights(),
          litert::BufferRef<uint8_t>(packed_weights.back().data(),
                                     packed_weights.back().size()));
      weights_t.SetQarams(
          MakeBlockWiseQuantization(&scales_t, nullptr, kScaleBlock));
      auto& out_t =
          graph.Tensor((p + "_out").c_str(), f32, {1, options.tokens, rows});
      auto& fc = graph.Op(kLiteRtOpCodeTflFullyConnected,
                          {&in_tensor, &weights_t}, {&out_t});
      tflite::FullyConnectedOptionsT fc_options;
      fc_options.keep_num_dims = true;
      tflite::BuiltinOptionsUnion fc_union;
      fc_union.Set(std::move(fc_options));
      litert::internal::SetTflOptions(fc, std::move(fc_union));
      return out_t;
    };

    LiteRtTensorT* extra_out = nullptr;
    if (options.extra_sibling_fc) {
      extra_out = &add_blockwise_fc("extra_proj", x, kExtraSiblingCols, 111);
    }
    LiteRtTensorT* conv_in = nullptr;
    LiteRtTensorT* zba_in = nullptr;
    if (options.zba_before_conv) {
      zba_in = &add_blockwise_fc("zba_proj", *zba_src, kGates, 222);
      conv_in = &add_blockwise_fc("conv_proj", x, kChannels, 333);
    } else {
      conv_in = &add_blockwise_fc("conv_proj", x, kChannels, 333);
      zba_in = &add_blockwise_fc("zba_proj", *zba_src, kGates, 222);
    }

    auto& conv_w =
        FloatConstant("conv_weight", {1, kTaps, kChannels}, conv_weight);
    auto& conv_out =
        graph.Tensor("conv_out", f32, {1, options.tokens, kChannels});
    auto& conv_state_out =
        graph.Tensor("kv_cache_c_0_out", f32, {1, kTaps - 1, kChannels});
    std::vector<LiteRtTensorT*> conv_inputs = {conv_in, &conv_state, &conv_w};
    if (valid != nullptr) conv_inputs.push_back(valid);
    const bool use_silu = options.silu;
    graph.Composite("odml.short_conv_step",
                    [use_silu](flexbuffers::Builder* attributes) {
                      attributes->Int("conv_L_cache", kTaps);
                      attributes->Bool("is_gated", false);
                      if (use_silu) attributes->Bool("use_silu", true);
                    },
                    conv_inputs, {&conv_out, &conv_state_out});

    auto& a_log_t = FloatConstant("a_log", {kValueHeads}, a_log);
    auto& dt_bias_t = FloatConstant("dt_bias", {kValueHeads}, dt_bias);
    auto& norm_t = FloatConstant("norm_weight", {kValueDim}, norm_weight);
    const bool sigmoid = options.sigmoid_gate;
    const auto add_block = [&](LiteRtTensorT* row_mask, LiteRtTensorT& out_t,
                               LiteRtTensorT& state_out_t) {
      std::vector<LiteRtTensorT*> block_inputs = {&conv_out,  zba_in,  &a_log_t,
                                                  &dt_bias_t, &norm_t, &state};
      if (row_mask != nullptr) block_inputs.push_back(row_mask);
      graph.Composite("odml.gated_delta_block",
                      [sigmoid](flexbuffers::Builder* attributes) {
                        attributes->Float("eps", kEps);
                        attributes->Int("mode", 0);
                        attributes->Float("norm_eps", kNormEps);
                        if (sigmoid)
                          attributes->String("output_gate_type", "sigmoid");
                      },
                      block_inputs, {&out_t, &state_out_t});
    };

    std::vector<LiteRtTensorT*> extra_row_state_outputs;
    if (options.emit_row_states && options.tokens >= 2) {
      // Emit prefix-masked sibling blocks BEFORE the primary block (matching
      // verify exports) and short-conv window slices (plus XLA-folded direct
      // slice on conv_in when tokens >= kTaps).
      for (int row = 0; row + 1 < options.tokens; ++row) {
        const std::string suffix = std::to_string(row);
        row_prefixes.emplace_back(options.tokens, 0.0f);
        std::fill(row_prefixes.back().begin(),
                  row_prefixes.back().begin() + row + 1, 1.0f);
        auto& prefix = FloatConstant(("row_prefix_" + suffix).c_str(),
                                     {1, options.tokens}, row_prefixes.back());
        LiteRtTensorT* sibling_mask = &prefix;
        if (mask_tensor != nullptr) {
          auto& masked = graph.Tensor(("row_mask_" + suffix).c_str(), f32,
                                      {1, options.tokens});
          auto& mul = graph.Op(kLiteRtOpCodeTflMul, {mask_tensor, &prefix},
                               {&masked});
          tflite::BuiltinOptionsUnion mul_options;
          mul_options.Set(tflite::MulOptionsT());
          litert::internal::SetTflOptions(mul, std::move(mul_options));
          sibling_mask = &masked;
        }
        auto& unread = graph.Tensor(("row_unread_" + suffix).c_str(), f32,
                                    {1, options.tokens, kValues});
        auto& row_rec =
            graph.Tensor(("kv_cache_vstep" + suffix + "_r_0").c_str(), f32,
                         {1, kValueHeads, kKeyDim, kValueDim});
        add_block(sibling_mask, unread, row_rec);
        extra_row_state_outputs.push_back(&row_rec);
      }

      const std::vector<int32_t> conv_state_dims = {1, kTaps - 1, kChannels};
      auto& window = graph.Tensor("conv_window", f32,
                                  {1, kTaps - 1 + options.tokens, kChannels});
      auto& concat = graph.Op(kLiteRtOpCodeTflConcatenation,
                              {&conv_state, conv_in}, {&window});
      tflite::ConcatenationOptionsT concat_opt;
      concat_opt.axis = 1;
      tflite::BuiltinOptionsUnion concat_union;
      concat_union.Set(std::move(concat_opt));
      litert::internal::SetTflOptions(concat, std::move(concat_union));
      for (int row = 0; row + 1 < options.tokens; ++row) {
        const std::string suffix = std::to_string(row);
        const bool direct =
            options.direct_conv_slice_when_folded && row + 1 >= kTaps - 1;
        LiteRtTensorT* slice_src = direct ? conv_in : &window;
        const int32_t row_begin = direct ? (row + 1 - (kTaps - 1)) : (row + 1);
        auto& begin = graph.Constant(("conv_begin_" + suffix).c_str(),
                                     {0, row_begin, 0});
        auto& size =
            graph.Constant(("conv_size_" + suffix).c_str(), conv_state_dims);
        auto& row_conv =
            graph.Tensor(("kv_cache_vstep" + suffix + "_c_0").c_str(), f32,
                         conv_state_dims);
        graph.Op(kLiteRtOpCodeTflSlice, {slice_src, &begin, &size},
                 {&row_conv});
        extra_row_state_outputs.push_back(&row_conv);
      }
    }

    auto& out = graph.Tensor("out", f32, {1, options.tokens, kValues});
    auto& state_out = graph.Tensor("kv_cache_r_0_out", f32,
                                   {1, kValueHeads, kKeyDim, kValueDim});
    add_block(mask_tensor, out, state_out);

    graph.Output(out);
    graph.Output(conv_state_out);
    graph.Output(state_out);
    int next_output = 3;
    if (extra_out != nullptr) {
      graph.Output(*extra_out);
      ++next_output;
    }
    if (options.expose_conv_out) {
      graph.Output(conv_out);
      ++next_output;
    }
    if (!extra_row_state_outputs.empty()) {
      first_row_state_output_idx = next_output;
      for (LiteRtTensorT* row_state_out : extra_row_state_outputs) {
        graph.Output(*row_state_out);
      }
    }
  }

  LiteRtTensorT& FloatConstant(const char* name, std::vector<int32_t> dims,
                               const std::vector<float>& values) {
    auto& tensor = graph.Tensor(name, kLiteRtElementTypeFloat32, dims);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(values.data(), values.size() * 4));
    return tensor;
  }
};

class PublishedSession {
 public:
  void Build(PublishedMixerGraph* mixer) {
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &mixer->graph.Get());
    for (const auto& op : subgraph.Ops()) {
      EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
          << "op code " << op.Code();
    }
    auto built = litert::nvidia::BuildTensorRtEngine(subgraph);
    ASSERT_TRUE(built.HasValue()) << built.Error().Message();
    input_names_ = built->input_names;
    output_names_ = built->output_names;
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(built->engine.data(),
                                                  built->engine.size()));
    ASSERT_NE(engine_, nullptr);
    std::unique_ptr<nvinfer1::IEngineInspector> inspector(
        engine_->createEngineInspector());
    layers_ = inspector->getEngineInformation(
        nvinfer1::LayerInformationFormat::kJSON);
    context_.reset(engine_->createExecutionContext());
    ASSERT_NE(context_, nullptr);
    inputs_.assign(input_names_.size(), nullptr);
    outputs_.assign(output_names_.size(), nullptr);
    for (size_t i = 0; i < inputs_.size(); ++i) {
      input_bytes_.push_back(Bytes(input_names_[i]));
      ASSERT_GT(input_bytes_[i], 0u) << input_names_[i];
      ASSERT_EQ(cudaMalloc(&inputs_[i], input_bytes_[i]), cudaSuccess);
      ASSERT_TRUE(
          context_->setTensorAddress(input_names_[i].c_str(), inputs_[i]));
    }
    if (litert::nvidia::InPlaceStateInput(
            output_names_[mixer->conv_state_output_idx]) ==
        mixer->conv_state_input_idx) {
      outputs_[mixer->conv_state_output_idx] =
          inputs_[mixer->conv_state_input_idx];
    }
    if (litert::nvidia::InPlaceStateInput(
            output_names_[mixer->state_output_idx]) == mixer->state_input_idx) {
      outputs_[mixer->state_output_idx] = inputs_[mixer->state_input_idx];
    }
    for (size_t i = 0; i < outputs_.size(); ++i) {
      output_bytes_.push_back(Bytes(output_names_[i]));
      ASSERT_GT(output_bytes_[i], 0u) << output_names_[i];
      if (outputs_[i] == nullptr) {
        ASSERT_EQ(cudaMalloc(&outputs_[i], output_bytes_[i]), cudaSuccess);
        owned_.push_back(outputs_[i]);
      }
      ASSERT_TRUE(
          context_->setTensorAddress(output_names_[i].c_str(), outputs_[i]));
    }
    ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
  }

  ~PublishedSession() {
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
    for (void* pointer : inputs_) cudaFree(pointer);
    for (void* pointer : owned_) cudaFree(pointer);
  }

  template <typename T>
  void SetInput(int index, const std::vector<T>& host) {
    ASSERT_EQ(host.size() * sizeof(T), input_bytes_[index])
        << input_names_[index];
    ASSERT_EQ(cudaMemcpy(inputs_[index], host.data(), input_bytes_[index],
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }
  void Run() {
    ASSERT_TRUE(context_->enqueueV3(stream_));
    ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }
  void CommitOutOfPlaceStates(const PublishedMixerGraph& mixer) {
    if (outputs_[mixer.conv_state_output_idx] !=
        inputs_[mixer.conv_state_input_idx]) {
      ASSERT_EQ(cudaMemcpy(inputs_[mixer.conv_state_input_idx],
                           outputs_[mixer.conv_state_output_idx],
                           output_bytes_[mixer.conv_state_output_idx],
                           cudaMemcpyDeviceToDevice),
                cudaSuccess);
    }
    if (outputs_[mixer.state_output_idx] != inputs_[mixer.state_input_idx]) {
      ASSERT_EQ(cudaMemcpy(inputs_[mixer.state_input_idx],
                           outputs_[mixer.state_output_idx],
                           output_bytes_[mixer.state_output_idx],
                           cudaMemcpyDeviceToDevice),
                cudaSuccess);
    }
  }
  std::vector<uint8_t> OutputBytes(int index) const {
    std::vector<uint8_t> host(output_bytes_[index]);
    EXPECT_EQ(cudaMemcpy(host.data(), outputs_[index], host.size(),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    return host;
  }
  bool LayersMention(const std::string& text) const {
    return layers_.find(text) != std::string::npos;
  }
  const std::vector<std::string>& output_names() const { return output_names_; }

 private:
  size_t Bytes(const std::string& name) const {
    const nvinfer1::DataType type = engine_->getTensorDataType(name.c_str());
    if (type != nvinfer1::DataType::kFLOAT &&
        type != nvinfer1::DataType::kINT32) {
      return 0;
    }
    const nvinfer1::Dims dims = engine_->getTensorShape(name.c_str());
    size_t count = 1;
    for (int d = 0; d < dims.nbDims; ++d) {
      count *= static_cast<size_t>(dims.d[d]);
    }
    return count * 4;
  }

  litert::nvidia::TensorRtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  std::vector<std::string> input_names_, output_names_;
  std::vector<void*> inputs_, outputs_, owned_;
  std::vector<size_t> input_bytes_, output_bytes_;
  std::string layers_;
  cudaStream_t stream_ = nullptr;
};

void CompareFusedVsSeparate(const PublishedMixerOptions& options,
                            const std::vector<int>& valid_steps,
                            const std::vector<float>& init_conv_state,
                            const std::vector<float>& init_state,
                            uint32_t seed) {
  PublishedMixerGraph fused_graph(options);
  PublishedSession fused;
  {
    ScopedEnv env("LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK",
                  std::nullopt);
    ASSERT_NO_FATAL_FAILURE(fused.Build(&fused_graph));
  }
  EXPECT_TRUE(fused.LayersMention("cuda_fused_gated_delta_block_"));
  EXPECT_FALSE(fused.LayersMention("cuda_short_conv_"));
  EXPECT_FALSE(fused.LayersMention("cuda_gated_delta_block_"));
  EXPECT_EQ(litert::nvidia::InPlaceStateInput(
                fused.output_names()[fused_graph.conv_state_output_idx]),
            fused_graph.conv_state_input_idx);
  EXPECT_EQ(litert::nvidia::InPlaceStateInput(
                fused.output_names()[fused_graph.state_output_idx]),
            fused_graph.state_input_idx);
  if (fused_graph.first_row_state_output_idx >= 0) {
    for (size_t o =
             static_cast<size_t>(fused_graph.first_row_state_output_idx);
         o < fused.output_names().size(); ++o) {
      EXPECT_EQ(litert::nvidia::InPlaceStateInput(fused.output_names()[o]), -1)
          << fused.output_names()[o];
    }
  }

  PublishedMixerGraph separate_graph(options);
  PublishedSession separate;
  {
    ScopedEnv env("LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK", "0");
    ScopedEnv sc_env("LITERT_NVIDIA_TENSORRT_FUSE_SHORT_CONV_ROW_STATES", "0");
    ASSERT_NO_FATAL_FAILURE(separate.Build(&separate_graph));
  }
  EXPECT_FALSE(separate.LayersMention("cuda_fused_gated_delta_block_"));
  EXPECT_TRUE(separate.LayersMention("cuda_short_conv"));
  EXPECT_TRUE(separate.LayersMention("cuda_gated_delta_block"));

  fused.SetInput(fused_graph.conv_state_input_idx, init_conv_state);
  fused.SetInput(fused_graph.state_input_idx, init_state);
  separate.SetInput(separate_graph.conv_state_input_idx, init_conv_state);
  separate.SetInput(separate_graph.state_input_idx, init_state);

  for (size_t step = 0; step < valid_steps.size(); ++step) {
    SCOPED_TRACE(::testing::Message()
                 << "tokens=" << options.tokens << " step=" << step
                 << " valid=" << valid_steps[step]);
    Random rng(seed + static_cast<uint32_t>(step));
    const auto x = rng.Values(static_cast<size_t>(options.tokens) * kProjIn);
    fused.SetInput(0, x);
    separate.SetInput(0, x);
    if (options.mask == Mask::kInput) {
      std::vector<float> row_mask(options.tokens, 0.0f);
      std::fill(row_mask.begin(), row_mask.begin() + valid_steps[step], 1.0f);
      fused.SetInput(fused_graph.mask_input_idx, row_mask);
      fused.SetInput(fused_graph.valid_input_idx,
                     std::vector<int32_t>{valid_steps[step]});
      separate.SetInput(separate_graph.mask_input_idx, row_mask);
      separate.SetInput(separate_graph.valid_input_idx,
                        std::vector<int32_t>{valid_steps[step]});
    }
    ASSERT_NO_FATAL_FAILURE(fused.Run());
    ASSERT_NO_FATAL_FAILURE(separate.Run());
    ASSERT_EQ(fused.output_names().size(), separate.output_names().size());
    for (size_t o = 0; o < fused.output_names().size(); ++o) {
      EXPECT_EQ(fused.OutputBytes(static_cast<int>(o)),
                separate.OutputBytes(static_cast<int>(o)))
          << "output " << o << " (" << fused.output_names()[o] << ")";
    }
    ASSERT_NO_FATAL_FAILURE(fused.CommitOutOfPlaceStates(fused_graph));
    ASSERT_NO_FATAL_FAILURE(separate.CommitOutOfPlaceStates(separate_graph));
  }
}

TEST(GatedDeltaBlockGraphTest, FusedPairMatchesSeparatePluginsBitForBit) {
  const State init = RandomState(42);
  // Decode (tokens=1): constant mask of ones (dropped) and no mask, silu and
  // sigmoid gates, multi-step in-place state progression.
  {
    PublishedMixerOptions opts;
    opts.tokens = 1;
    opts.mask = Mask::kConstantOnes;
    ASSERT_NO_FATAL_FAILURE(CompareFusedVsSeparate(
        opts, {1, 1, 1, 1}, init.conv, init.recurrent, 1000));
  }
  {
    PublishedMixerOptions opts;
    opts.tokens = 1;
    opts.mask = Mask::kNone;
    opts.sigmoid_gate = true;
    opts.extra_sibling_fc = true;
    opts.zba_before_conv = true;
    ASSERT_NO_FATAL_FAILURE(CompareFusedVsSeparate(opts, {1, 1, 1}, init.conv,
                                                   init.recurrent, 1100));
  }
  // Batched decode / verify (tokens=4) with input mask and valid_len.
  {
    PublishedMixerOptions opts;
    opts.tokens = 4;
    opts.mask = Mask::kInput;
    opts.extra_sibling_fc = true;
    ASSERT_NO_FATAL_FAILURE(CompareFusedVsSeparate(
        opts, {4, 2, 0, 1}, init.conv, init.recurrent, 1200));
  }
  // Prefill chunk (tokens=128, CUDA GEMM path) with full, partial, zero, and
  // sub-taps valid lengths.
  {
    PublishedMixerOptions opts;
    opts.tokens = 128;
    opts.mask = Mask::kInput;
    ASSERT_NO_FATAL_FAILURE(CompareFusedVsSeparate(
        opts, {128, 53, 0, 2}, init.conv, init.recurrent, 1300));
  }
}

TEST(GatedDeltaBlockGraphTest, FusedPairMatchesTensorRtHalfwayBf16Rounding) {
  // Verify exact FP32->BF16 tie-to-even rounding matches TensorRT's Cast
  // layers at both the conv output boundary and the block output boundary.
  PublishedMixerOptions opts;
  opts.tokens = 1;
  opts.mask = Mask::kNone;
  opts.silu = false;
  std::vector<float> conv_w(static_cast<size_t>(kTaps) * kChannels, 0.0f);
  std::fill(conv_w.begin(), conv_w.begin() + kChannels, 1.0f);
  opts.conv_weight_override = std::move(conv_w);
  std::vector<float> norm_w(kValueDim);
  for (int d = 0; d < kValueDim; ++d) {
    const uint32_t bits = (d % 2 == 0) ? 0x3f808000u : 0x3f818000u;
    std::memcpy(&norm_w[d], &bits, sizeof(bits));
  }
  opts.norm_weight_override = std::move(norm_w);

  State init = RandomState(99);
  constexpr uint32_t kHalfwayPatterns[] = {
      0x3f808000u, 0x3f818000u, 0xbf808000u, 0xbf818000u,
      0x3fc28000u, 0x3fc38000u, 0xbfc28000u, 0xbfc38000u,
      0x2b808000u, 0x2b818000u, 0xab808000u, 0xab818000u,
      0x4e808000u, 0x4e818000u, 0xce808000u, 0xce818000u,
  };
  for (int c = 0; c < kChannels; ++c) {
    const uint32_t bits =
        kHalfwayPatterns[c % (sizeof(kHalfwayPatterns) / sizeof(uint32_t))];
    std::memcpy(&init.conv[c], &bits, sizeof(bits));
  }
  ASSERT_NO_FATAL_FAILURE(
      CompareFusedVsSeparate(opts, {1}, init.conv, init.recurrent, 1400));
}

TEST(GatedDeltaBlockGraphTest, UnmatchedFormsKeepTwoPlugins) {
  const State init = RandomState(77);
  const auto check_unfused = [&](PublishedMixerOptions opts,
                                 bool disable_gemv_groups) {
    ScopedEnv fuse_env("LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK",
                       std::nullopt);
    ScopedEnv gemv_env(
        "LITERT_NVIDIA_TENSORRT_FUSE_GEMV_GROUPS",
        disable_gemv_groups ? std::optional<std::string>("0") : std::nullopt);
    PublishedMixerGraph mixer(opts);
    PublishedSession session;
    ASSERT_NO_FATAL_FAILURE(session.Build(&mixer));
    EXPECT_FALSE(session.LayersMention("cuda_fused_gated_delta_block_"));
    EXPECT_TRUE(session.LayersMention("cuda_short_conv"));
    EXPECT_TRUE(session.LayersMention("cuda_gated_delta_block"));
    Random rng(1500);
    session.SetInput(0, rng.Values(static_cast<size_t>(opts.tokens) * kProjIn));
    if (mixer.zba_x_input_idx >= 0) {
      session.SetInput(mixer.zba_x_input_idx,
                       rng.Values(static_cast<size_t>(opts.tokens) * kProjIn));
    }
    session.SetInput(mixer.conv_state_input_idx, init.conv);
    session.SetInput(mixer.state_input_idx, init.recurrent);
    ASSERT_NO_FATAL_FAILURE(session.Run());
  };

  // conv_out exposed as a graph output -> second reader, must not fuse.
  {
    PublishedMixerOptions opts;
    opts.expose_conv_out = true;
    ASSERT_NO_FATAL_FAILURE(check_unfused(opts, /*disable_gemv_groups=*/false));
  }
  // zba projection reads a different activation -> not in one GEMV group.
  {
    PublishedMixerOptions opts;
    opts.separate_zba_input = true;
    ASSERT_NO_FATAL_FAILURE(check_unfused(opts, /*disable_gemv_groups=*/false));
  }
  // GEMV group fusion disabled -> two separate projections, must not fuse.
  {
    PublishedMixerOptions opts;
    ASSERT_NO_FATAL_FAILURE(check_unfused(opts, /*disable_gemv_groups=*/true));
  }
}

// A state with several readers goes to the plugins too: the op-by-op
// lowering, which updates it out of place.
TEST(GatedDeltaBlockGraphTest, TakesStatesWithSeveralReaders) {
  const MixerGraph like(/*tokens=*/1, Mask::kNone);
  for (const int rows : {2, 3, 4}) {
    RowStatesGraph row_states(like, rows);
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &row_states.graph.Get());
    for (const auto& op : subgraph.Ops()) {
      EXPECT_TRUE(litert::nvidia::IsTensorRtOpSupported(op))
          << "rows " << rows << " op code " << op.Code();
    }
  }
  // Another reader of either state leaves its composites to the CPU, as
  // before: the block and the convolution of the state, not the others.
  for (const bool of_conv : {false, true}) {
    RowStatesGraph row_states(like, 2);
    auto& graph = row_states.graph;
    LiteRtTensorT* state = graph.Get().Inputs()[of_conv ? 2 : 3];
    auto& read = graph.Tensor("read", kLiteRtElementTypeFloat32, {1});
    graph.Op(kLiteRtOpCodeTflRelu, {state}, {&read});
    const litert::compiler::Subgraph subgraph(LrtGetCompilerContext(),
                                              &graph.Get());
    int convolutions = 0, blocks = 0;
    for (const auto& op : subgraph.Ops()) {
      if (op.Code() != kLiteRtOpCodeShloComposite) continue;
      const bool conv = op.Inputs().size() == 4;
      (conv ? convolutions : blocks) += 1;
      EXPECT_EQ(litert::nvidia::IsTensorRtOpSupported(op), conv != of_conv)
          << "of_conv " << of_conv << " conv " << conv;
    }
    EXPECT_EQ(convolutions, 1);
    EXPECT_EQ(blocks, 2);
  }
}

// One pass of `rows` rows through the graph that gives the states after each
// row, with the activations `activations` (LITERT_NVIDIA_TENSORRT_FP16_
// ACTIVATIONS: "0" is FP32), against the engines of the mixer's own graphs.
void CheckRowStates(int rows, const std::string& activations) {
  SCOPED_TRACE(::testing::Message()
               << "rows=" << rows << " activations=" << activations);
  ScopedEnv mode("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", activations);
  MixerGraph whole(rows, Mask::kInput);
  MixerGraph single(/*tokens=*/1, Mask::kNone);
  RowStatesGraph row_states(whole, rows);
  const int row_outputs = 2 * (rows - 1);
  Session session;
  ASSERT_NO_FATAL_FAILURE(session.Build(&row_states.graph, 6u, 4u + row_outputs,
                                        {{kConvState, 2}}));
  EXPECT_TRUE(session.LayersMention("cuda_short_conv"));
  EXPECT_TRUE(session.LayersMention("cuda_gated_delta_block"));
  // Standalone ShortConv folds its window slices into the same in-place plugin
  // launch; the shared recurrent blocks and all per-row snapshot outputs stay
  // out of place.
  for (size_t i = 0; i < session.output_names().size(); ++i) {
    const int expected = static_cast<int>(i) == kConvState ? 2 : -1;
    EXPECT_EQ(litert::nvidia::InPlaceStateInput(session.output_names()[i]),
              expected)
        << session.output_names()[i];
  }

  // States that 16 bits of float do not hold: 24 bits of mantissa, and
  // values past what BF16 has digits for.
  State state = RandomState(40 + rows);
  for (size_t i = 0; i < state.conv.size(); i += 7) {
    state.conv[i] = i % 2 == 0 ? 2047.0f : 1e-3f;
  }
  Random random(900 + rows);
  const auto x = random.Values(static_cast<size_t>(rows) * kChannels);
  const auto zba = random.Values(static_cast<size_t>(rows) * kGates, 4.0f);
  const std::vector<float> every_row(rows, 1.0f);
  session.SetInput(0, x);
  session.SetInput(1, zba);
  session.SetInput(2, state.conv);
  session.SetInput(3, state.recurrent);
  session.SetInput(4, every_row);
  session.SetInput(5, std::vector<int32_t>{rows});
  ASSERT_NO_FATAL_FAILURE(session.Run());

  // The convolution's state after each row is a window of the state it was
  // given, bit for bit, and of the rows as the engine holds them: x in the
  // activation type (a cast that rounds to nearest even, as AsBf16).
  std::vector<float> window = state.conv;
  const std::vector<float> held = activations == "0" ? x : AsBf16(x);
  window.insert(window.end(), held.begin(), held.end());
  const size_t state_size = static_cast<size_t>(kTaps - 1) * kChannels;
  for (int row = 0; row + 1 < rows; ++row) {
    const auto begin =
        window.begin() + static_cast<size_t>(row + 1) * kChannels;
    ASSERT_NO_FATAL_FAILURE(
        ExpectSameBits(session.Output(4 + (rows - 1) + row),
                       std::vector<float>(begin, begin + state_size),
                       "conv state after row " + std::to_string(row)));
  }
  {
    // And the state the plugin leaves is the window after the last row.
    const auto begin = window.begin() + static_cast<size_t>(rows) * kChannels;
    ASSERT_NO_FATAL_FAILURE(
        ExpectSameBits(session.Output(kConvState),
                       std::vector<float>(begin, begin + state_size),
                       "conv state after the pass"));
  }

  // The rows and the states after the pass are those of the graph whose
  // states have one reader.
  Session whole_session;
  ASSERT_NO_FATAL_FAILURE(whole_session.Build(&whole));
  whole_session.SetInput(0, x);
  whole_session.SetInput(1, zba);
  whole_session.SetInput(2, state.conv);
  whole_session.SetInput(3, state.recurrent);
  whole_session.SetInput(
      4, std::vector<float>(static_cast<size_t>(rows) * kDelayChannels, 0.0f));
  whole_session.SetInput(5, state.delay);
  whole_session.SetInput(6, every_row);
  whole_session.SetInput(7, std::vector<int32_t>{rows});
  ASSERT_NO_FATAL_FAILURE(whole_session.Run());
  for (const int output : {kOut, kConvOut, kConvState, kState}) {
    ASSERT_NO_FATAL_FAILURE(ExpectClose(session.Output(output),
                                        whole_session.Output(output), 1e-5f,
                                        "output " + std::to_string(output)));
  }

  // The recurrent state after each row is the state after as many steps of
  // one row.
  Session step_session;
  ASSERT_NO_FATAL_FAILURE(step_session.Build(&single));
  std::vector<float> conv = state.conv, recurrent = state.recurrent;
  for (int row = 0; row < rows; ++row) {
    step_session.SetInput(
        0, std::vector<float>(
               x.begin() + static_cast<size_t>(row) * kChannels,
               x.begin() + static_cast<size_t>(row + 1) * kChannels));
    step_session.SetInput(
        1, std::vector<float>(
               zba.begin() + static_cast<size_t>(row) * kGates,
               zba.begin() + static_cast<size_t>(row + 1) * kGates));
    step_session.SetInput(2, conv);
    step_session.SetInput(3, recurrent);
    step_session.SetInput(4, std::vector<float>(kDelayChannels, 0.0f));
    step_session.SetInput(5, state.delay);
    ASSERT_NO_FATAL_FAILURE(step_session.Run());
    conv = step_session.Output(kConvState);
    recurrent = step_session.Output(kState);
    ASSERT_NO_FATAL_FAILURE(ExpectClose(
        session.Output(row + 1 < rows ? 4 + row : static_cast<int>(kState)),
        recurrent, 1e-5f, "state after row " + std::to_string(row)));
  }
}

TEST(GatedDeltaBlockGraphTest,
     FusedRowStatesMatchSeparatePluginsBitForBitAndUpdateInPlace) {
  State init = RandomState(55);
  // Values BF16 cannot represent so exact-FP32 conv state history is tested.
  for (size_t i = 0; i < init.conv.size(); i += 7) {
    init.conv[i] = i % 2 == 0 ? 2047.0f : 1e-3f;
  }
  for (const int rows : {2, 3, 4}) {
    for (const bool direct_fold :
         rows >= kTaps ? std::vector<bool>{false, true}
                       : std::vector<bool>{false}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " direct_fold=" << direct_fold);
      PublishedMixerOptions opts;
      opts.tokens = rows;
      opts.mask = Mask::kInput;
      opts.extra_sibling_fc = true;
      opts.emit_row_states = true;
      opts.direct_conv_slice_when_folded = direct_fold;
      ASSERT_NO_FATAL_FAILURE(CompareFusedVsSeparate(
          opts, {rows, rows - 1, 0, 1}, init.conv, init.recurrent,
          static_cast<uint32_t>(2100 + rows * 10 + (direct_fold ? 1 : 0))));
    }
  }
}

TEST(GatedDeltaBlockGraphTest, StandaloneShortConvRowStatesUpdateInPlace) {
  constexpr float kResidualScale = 0.70710678f;
  const std::vector<int32_t> state_dims = {1, kTaps - 1, kDelayChannels};
  Random weight_rng(3141);
  const std::vector<float> conv_weight =
      weight_rng.Values(static_cast<size_t>(kTaps) * kDelayChannels);

  auto build_graph = [&](Graph* graph, int rows, bool direct_fold) {
    const auto f32 = kLiteRtElementTypeFloat32;
    auto& x = graph->Input("x", f32, {1, rows, kDelayChannels});
    auto& state = graph->Input("kv_cache_ple_c_0_0", f32, state_dims);
    auto& valid = graph->Input("num_valid", kLiteRtElementTypeInt32, {1});
    auto& w = FloatConstant(*graph, "conv_weight", {1, kTaps, kDelayChannels},
                            conv_weight);
    auto& y = graph->Tensor("y", f32, {1, rows, kDelayChannels});
    auto& state_out = graph->Tensor("kv_cache_ple_c_0_0_out", f32, state_dims);
    graph->Composite(
        "odml.short_conv_step",
        [](flexbuffers::Builder* attributes) {
          attributes->Int("conv_L_cache", kTaps);
          attributes->Bool("is_gated", false);
          attributes->Float("residual_scale", kResidualScale);
        },
        {&x, &state, &w, &valid}, {&y, &state_out});

    auto& window = graph->Tensor("conv_window", f32,
                                 {1, kTaps - 1 + rows, kDelayChannels});
    auto& concat = graph->Op(kLiteRtOpCodeTflConcatenation, {&state, &x},
                             {&window});
    tflite::ConcatenationOptionsT concat_opt;
    concat_opt.axis = 1;
    tflite::BuiltinOptionsUnion concat_union;
    concat_union.Set(std::move(concat_opt));
    litert::internal::SetTflOptions(concat, std::move(concat_union));

    graph->Output(y);
    graph->Output(state_out);
    for (int row = 0; row + 1 < rows; ++row) {
      const std::string suffix = std::to_string(row);
      const bool direct = direct_fold && row + 1 >= kTaps - 1;
      LiteRtTensorT* src = direct ? &x : &window;
      const int32_t row_begin = direct ? (row + 1 - (kTaps - 1)) : (row + 1);
      auto& row_state = graph->Tensor(
          ("kv_cache_vstep" + suffix + "_ple_c_0_0").c_str(), f32, state_dims);
      graph->Op(kLiteRtOpCodeTflSlice,
                {src, &graph->Constant(("b" + suffix).c_str(), {0, row_begin, 0}),
                 &graph->Constant(("s" + suffix).c_str(), state_dims)},
                {&row_state});
      graph->Output(row_state);
    }
  };

  for (const char* activations : {"0", "bf16"}) {
    ScopedEnv mode("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", activations);
    for (const int rows : {2, 3, 4}) {
      for (const bool direct_fold :
           rows >= kTaps ? std::vector<bool>{false, true}
                         : std::vector<bool>{false}) {
        SCOPED_TRACE(::testing::Message()
                     << "activations=" << activations << " rows=" << rows
                     << " direct_fold=" << direct_fold);
        const size_t num_outputs = static_cast<size_t>(2 + (rows - 1));
        Graph fused_graph;
        build_graph(&fused_graph, rows, direct_fold);
        Session fused;
        {
          ScopedEnv env("LITERT_NVIDIA_TENSORRT_FUSE_SHORT_CONV_ROW_STATES",
                        std::nullopt);
          ASSERT_NO_FATAL_FAILURE(
              fused.Build(&fused_graph, 3u, num_outputs, {{1, 1}}));
        }
        EXPECT_TRUE(fused.LayersMention("cuda_short_conv_"));
        EXPECT_EQ(litert::nvidia::InPlaceStateInput(fused.output_names()[1]), 1);
        for (size_t o = 2; o < num_outputs; ++o) {
          EXPECT_EQ(litert::nvidia::InPlaceStateInput(fused.output_names()[o]),
                    -1);
        }

        Graph ref_graph;
        build_graph(&ref_graph, rows, direct_fold);
        Session ref;
        {
          ScopedEnv env("LITERT_NVIDIA_TENSORRT_FUSE_SHORT_CONV_ROW_STATES",
                        "0");
          ASSERT_NO_FATAL_FAILURE(ref.Build(&ref_graph, 3u, num_outputs, {}));
        }
        for (size_t o = 0; o < num_outputs; ++o) {
          EXPECT_EQ(litert::nvidia::InPlaceStateInput(ref.output_names()[o]),
                    -1);
        }

        Random init_rng(4200 + rows);
        std::vector<float> state =
            init_rng.Values(static_cast<size_t>(kTaps - 1) * kDelayChannels);
        for (size_t i = 0; i < state.size(); i += 5) {
          state[i] = i % 2 == 0 ? 2047.0f : 1e-3f;
        }
        fused.SetInput(1, state);
        std::vector<float> ref_state = state;
        const std::vector<int> valid_steps = {rows, rows - 1, 0, 1};
        for (size_t step = 0; step < valid_steps.size(); ++step) {
          Random x_rng(static_cast<uint32_t>(5000 + rows * 10 + step));
          const std::vector<float> x =
              x_rng.Values(static_cast<size_t>(rows) * kDelayChannels);
          fused.SetInput(0, x);
          fused.SetInput(2, std::vector<int32_t>{valid_steps[step]});
          ref.SetInput(0, x);
          ref.SetInput(1, ref_state);
          ref.SetInput(2, std::vector<int32_t>{valid_steps[step]});
          ASSERT_NO_FATAL_FAILURE(fused.Run());
          ASSERT_NO_FATAL_FAILURE(ref.Run());
          for (size_t o = 0; o < num_outputs; ++o) {
            ASSERT_NO_FATAL_FAILURE(ExpectSameBits(
                fused.Output(static_cast<int>(o)),
                ref.Output(static_cast<int>(o)),
                "step=" + std::to_string(step) + " output=" +
                    std::to_string(o)));
          }
          ref_state = ref.Output(1);
        }
      }
    }
  }
}

TEST(GatedDeltaBlockGraphTest, GivesTheStatesAfterEachRow) {
  for (const int rows : {2, 3, 4}) {
    for (const char* activations : {"0", "bf16"}) {
      ASSERT_NO_FATAL_FAILURE(CheckRowStates(rows, activations));
    }
  }
}

}  // namespace
