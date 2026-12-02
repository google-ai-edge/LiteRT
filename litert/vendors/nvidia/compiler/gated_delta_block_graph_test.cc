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
// graph passes, and right-padded prefill chunks.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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
    ASSERT_EQ(input_names_.size(), mixer->mask == Mask::kInput ? 8u : 6u);
    ASSERT_EQ(output_names_.size(), 6u);
    inputs_.assign(input_names_.size(), nullptr);
    outputs_.assign(output_names_.size(), nullptr);
    for (size_t i = 0; i < inputs_.size(); ++i) {
      input_bytes_.push_back(Bytes(input_names_[i]));
      ASSERT_GT(input_bytes_[i], 0u) << input_names_[i];
      ASSERT_EQ(cudaMalloc(&inputs_[i], input_bytes_[i]), cudaSuccess);
      ASSERT_TRUE(
          context_->setTensorAddress(input_names_[i].c_str(), inputs_[i]));
    }
    // LiteRT-LM binds a state's input and output to one buffer.
    outputs_[kConvState] = inputs_[2];
    outputs_[kState] = inputs_[3];
    outputs_[kDelayState] = inputs_[5];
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

}  // namespace
