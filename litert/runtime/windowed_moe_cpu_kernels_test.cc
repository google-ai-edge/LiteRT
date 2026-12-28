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

// The CPU kernels of the two windowed ops, through the CompiledModel API: a
// synthetic model with three routed groups, a `decode` signature that runs
// all of it for one token and a `prefill_4` signature that runs it for four.
// What the model computes is compared, bit for bit, with the references of
// the ops applied in the order of the graph.

#include "litert/runtime/windowed_moe_cpu_kernels.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/core/options.h"
#include "litert/test/matchers.h"
#include "weight_loader/streaming/expert_record_layout.h"
#include "weight_loader/streaming/testing/synthetic_expert_bank.h"
#include "weight_loader/streaming/windowed_moe_reference.h"
#include "weight_loader/streaming/windowed_op_schema.h"
#include "weight_loader/streaming/windowed_router.h"
#include "tflite/schema/schema_generated.h"

namespace litert {
namespace {

using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::Not;
using ::testing::ResultOf;
using ::weight_loader::streaming::DefaultWeightZeroPointOffset;
using ::weight_loader::streaming::ExpertRecordLayout;
using ::weight_loader::streaming::kWindowedMoeOp;
using ::weight_loader::streaming::kWindowedRouterSelectOp;
using ::weight_loader::streaming::SerializeWindowedMoe;
using ::weight_loader::streaming::SerializeWindowedRouterSelect;
using ::weight_loader::streaming::WindowedMoeParams;
using ::weight_loader::streaming::WindowedMoeReference;
using ::weight_loader::streaming::WindowedRouterParams;
using ::weight_loader::streaming::WindowedRouterSelect;
using ::weight_loader::streaming::stream_testing::MakeSyntheticExpertBank;
using ::weight_loader::streaming::stream_testing::SyntheticRandom;

// L: the width of the residual stream of the model.
constexpr int kLatent = 8;

constexpr char kDecode[] = "decode";
constexpr char kPrefill4[] = "prefill_4";
constexpr int kPrefillRows = 4;

constexpr char kStreamedPacking[] = "odml.expert_records.v1";

// ---------------------------------------------------------------------------
// The model.

// A routed group: a router op, an experts op and their bank.
struct Group {
  WindowedRouterParams router;
  WindowedMoeParams moe;
  // Whether the bank is bytes of the model instead of an external buffer in
  // a file.
  bool bank_in_model = false;
  std::vector<uint8_t> bank;
  // The attributes that the ops of the model get, if they are not to be
  // those of `router` and `moe`.
  std::optional<std::vector<uint8_t>> router_attrs;
  std::optional<std::vector<uint8_t>> moe_attrs;

  int experts() const { return router.num_experts; }
  int window() const { return router.window_size; }
};

Group MakeGroup(int experts, int window, int ffw, int weight_bits,
                uint64_t seed) {
  Group group;
  group.router.num_experts = experts;
  group.router.window_size = window;
  group.moe.layout =
      ExpertRecordLayout::Canonical(experts, ffw, kLatent, weight_bits,
                                    DefaultWeightZeroPointOffset(weight_bits));
  group.moe.window_size = window;
  group.bank = MakeSyntheticExpertBank(group.moe.layout, seed);
  return group;
}

// The groups of the model of most tests:
//   0 and 1  two groups of one bank file (the same attributes, other weights):
//            12 experts, a window of 3 that starts as {5, 2, 9}, 2-bit
//            weights;
//   2        another shape and every other attribute at a value that is not
//            the default: 10 experts, a window of 4, 4-bit weights, softmax
//            weights for the best 3 of the window, activations rounded to 8
//            bits, and a bank that is inside the model.
std::vector<Group> DefaultGroups() {
  std::vector<Group> groups;
  for (const uint64_t seed : {11, 12}) {
    Group group = MakeGroup(/*experts=*/12, /*window=*/3, /*ffw=*/16,
                            /*weight_bits=*/2, seed);
    group.router.initial_window_ids = {5, 2, 9};
    group.router.lookahead_distance = 1;
    groups.push_back(std::move(group));
  }
  Group other = MakeGroup(/*experts=*/10, /*window=*/4, /*ffw=*/8,
                          /*weight_bits=*/4, /*seed=*/13);
  other.router.combine = WindowedRouterParams::kSoftmax;
  other.router.max_active_experts = 3;
  other.moe.activation_quant = WindowedMoeParams::kDynamicInt8;
  other.bank_in_model = true;
  groups.push_back(std::move(other));
  return groups;
}

std::string TensorName(const char* base, size_t group) {
  return absl::StrCat(base, "_", group);
}

// The model, for groups 0 .. G-1 and each signature (T rows):
//
//   state_g', trace_g, weights_g = odml.windowed_router_select(
//                                      router_logits_g, window_state_g)
//       for every g: the routers run ahead of the experts
//   z_0 = z
//   z_{g+1} = ADD(z_g, odml.windowed_moe(z_g, trace_g, weights_g, bank_g))
//   z_out = z_G
//
// Signature inputs:  z [T, L], router_logits_g [T, E_g], window_state_g
//                    [1, K_g + 1]
// Signature outputs: z_out [T, L], window_state_g [1, K_g + 1]
//
// The banks that are not in the model are consecutive in the file
// `bank_path`.
std::vector<uint8_t> BuildModel(const std::vector<Group>& groups,
                                const std::string& bank_path) {
  flatbuffers::FlatBufferBuilder builder;

  // Buffers and external buffers, shared by the signatures.
  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};
  std::vector<flatbuffers::Offset<tflite::ExternalBuffer>> external_buffers;
  std::vector<uint32_t> bank_buffer(groups.size(), 0);
  std::vector<uint32_t> bank_external_buffer(groups.size(), 0);
  uint64_t file_offset = 0;
  for (size_t g = 0; g < groups.size(); ++g) {
    const Group& group = groups[g];
    if (group.bank_in_model) {
      bank_buffer[g] = static_cast<uint32_t>(buffers.size());
      // Aligned as a converter aligns constants (and not to 64 bytes).
      builder.ForceVectorAlignment(group.bank.size(), sizeof(uint8_t), 16);
      buffers.push_back(
          tflite::CreateBuffer(builder, builder.CreateVector(group.bank)));
    } else {
      bank_external_buffer[g] =
          static_cast<uint32_t>(external_buffers.size() + 1);
      external_buffers.push_back(tflite::CreateExternalBuffer(
          builder, bank_external_buffer[g], /*group=*/1, file_offset,
          group.bank.size(), builder.CreateString(kStreamedPacking)));
      file_offset += group.bank.size();
    }
  }

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::SignatureDef>> signatures;
  const std::pair<const char*, int> kSignatures[] = {{kDecode, 1},
                                                     {kPrefill4, kPrefillRows}};
  for (const auto& [signature_key, rows] : kSignatures) {
    std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
    const auto add_tensor =
        [&](const std::string& name, tflite::TensorType type,
            const std::vector<int32_t>& shape, uint32_t buffer = 0,
            uint32_t external_buffer = 0) {
          tensors.push_back(tflite::CreateTensor(
              builder, builder.CreateVector(shape), type, buffer,
              builder.CreateString(name), /*quantization=*/0,
              /*is_variable=*/false, /*sparsity=*/0, /*shape_signature=*/0,
              /*has_rank=*/false, /*variant_tensors=*/0, external_buffer));
          return static_cast<int32_t>(tensors.size() - 1);
        };
    std::vector<flatbuffers::Offset<tflite::Operator>> operators;
    std::vector<int32_t> inputs;
    std::vector<int32_t> outputs;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> input_map;
    std::vector<flatbuffers::Offset<tflite::TensorMap>> output_map;
    const auto add_input = [&](const std::string& name, int32_t tensor) {
      inputs.push_back(tensor);
      input_map.push_back(
          tflite::CreateTensorMap(builder, builder.CreateString(name), tensor));
    };
    const auto add_output = [&](const std::string& name, int32_t tensor) {
      outputs.push_back(tensor);
      output_map.push_back(
          tflite::CreateTensorMap(builder, builder.CreateString(name), tensor));
    };

    int32_t z = add_tensor("z", tflite::TensorType_FLOAT32, {rows, kLatent});
    add_input("z", z);

    // The routers.
    std::vector<int32_t> traces;
    std::vector<int32_t> weights;
    std::vector<int32_t> states_out;
    for (size_t g = 0; g < groups.size(); ++g) {
      const Group& group = groups[g];
      const int32_t logits =
          add_tensor(TensorName("router_logits", g), tflite::TensorType_FLOAT32,
                     {rows, group.experts()});
      const int32_t state_in =
          add_tensor(TensorName("window_state", g), tflite::TensorType_INT32,
                     {1, group.window() + 1});
      add_input(TensorName("router_logits", g), logits);
      add_input(TensorName("window_state", g), state_in);
      states_out.push_back(add_tensor(TensorName("window_state_out", g),
                                      tflite::TensorType_INT32,
                                      {1, group.window() + 1}));
      traces.push_back(add_tensor(TensorName("window_trace", g),
                                  tflite::TensorType_INT32,
                                  {rows, group.window() + 1}));
      weights.push_back(add_tensor(TensorName("combine_weights", g),
                                   tflite::TensorType_FLOAT32,
                                   {rows, group.window()}));
      const std::vector<uint8_t> attrs =
          group.router_attrs.has_value()
              ? *group.router_attrs
              : SerializeWindowedRouterSelect(group.router);
      operators.push_back(tflite::CreateOperator(
          builder, /*opcode_index=*/0,
          builder.CreateVector(std::vector<int32_t>{logits, state_in}),
          builder.CreateVector(
              std::vector<int32_t>{states_out[g], traces[g], weights[g]}),
          tflite::BuiltinOptions_NONE, 0, builder.CreateVector(attrs),
          tflite::CustomOptionsFormat_FLEXBUFFERS));
    }

    // The experts, each added to the stream.
    for (size_t g = 0; g < groups.size(); ++g) {
      const Group& group = groups[g];
      const int32_t bank =
          add_tensor(TensorName("expert_bank", g), tflite::TensorType_UINT8,
                     {group.experts(),
                      static_cast<int32_t>(group.moe.layout.record_stride)},
                     bank_buffer[g], bank_external_buffer[g]);
      const int32_t moe_out =
          add_tensor(TensorName("experts_out", g), tflite::TensorType_FLOAT32,
                     {rows, kLatent});
      const std::vector<uint8_t> attrs = group.moe_attrs.has_value()
                                             ? *group.moe_attrs
                                             : SerializeWindowedMoe(group.moe);
      operators.push_back(tflite::CreateOperator(
          builder, /*opcode_index=*/1,
          builder.CreateVector(
              std::vector<int32_t>{z, traces[g], weights[g], bank}),
          builder.CreateVector(std::vector<int32_t>{moe_out}),
          tflite::BuiltinOptions_NONE, 0, builder.CreateVector(attrs),
          tflite::CustomOptionsFormat_FLEXBUFFERS));
      const int32_t z_next = add_tensor(
          TensorName("z", g + 1), tflite::TensorType_FLOAT32, {rows, kLatent});
      operators.push_back(tflite::CreateOperator(
          builder, /*opcode_index=*/2,
          builder.CreateVector(std::vector<int32_t>{z, moe_out}),
          builder.CreateVector(std::vector<int32_t>{z_next}),
          tflite::BuiltinOptions_AddOptions,
          tflite::CreateAddOptions(builder).Union()));
      z = z_next;
    }

    add_output("z_out", z);
    for (size_t g = 0; g < groups.size(); ++g) {
      add_output(TensorName("window_state", g), states_out[g]);
    }
    signatures.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(input_map),
        builder.CreateVector(output_map), builder.CreateString(signature_key),
        static_cast<uint32_t>(subgraphs.size())));
    subgraphs.push_back(tflite::CreateSubGraph(
        builder, builder.CreateVector(tensors), builder.CreateVector(inputs),
        builder.CreateVector(outputs), builder.CreateVector(operators),
        builder.CreateString(signature_key)));
  }

  const std::vector<flatbuffers::Offset<tflite::OperatorCode>> operator_codes =
      {
          tflite::CreateOperatorCode(
              builder,
              /*deprecated_builtin_code=*/tflite::BuiltinOperator_CUSTOM,
              builder.CreateString(kWindowedRouterSelectOp), /*version=*/1,
              tflite::BuiltinOperator_CUSTOM),
          tflite::CreateOperatorCode(
              builder,
              /*deprecated_builtin_code=*/tflite::BuiltinOperator_CUSTOM,
              builder.CreateString(kWindowedMoeOp), /*version=*/1,
              tflite::BuiltinOperator_CUSTOM),
          tflite::CreateOperatorCode(builder, tflite::BuiltinOperator_ADD, 0, 1,
                                     tflite::BuiltinOperator_ADD),
  };
  const std::vector<flatbuffers::Offset<tflite::ExternalBufferGroup>>
      external_groups = {
          tflite::CreateExternalBufferGroupDirect(builder, ""),
          tflite::CreateExternalBufferGroupDirect(builder, bank_path.c_str()),
  };
  const auto model = tflite::CreateModel(
      builder, /*version=*/3, builder.CreateVector(operator_codes),
      builder.CreateVector(subgraphs),
      builder.CreateString("windowed_moe_cpu_kernels_test_model"),
      builder.CreateVector(buffers), /*metadata_buffer=*/0, /*metadata=*/0,
      builder.CreateVector(signatures), builder.CreateVector(external_groups),
      builder.CreateVector(external_buffers));
  tflite::FinishModelBuffer(builder, model);
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

// Writes the banks that are not in the model to `path`, one after the other.
void WriteBankFile(const std::vector<Group>& groups, const std::string& path) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  ASSERT_NE(file, nullptr) << path;
  for (const Group& group : groups) {
    if (!group.bank_in_model) {
      ASSERT_EQ(std::fwrite(group.bank.data(), 1, group.bank.size(), file),
                group.bank.size());
    }
  }
  ASSERT_EQ(std::fclose(file), 0);
}

// ---------------------------------------------------------------------------
// Steps.

// The window of each group: K ids and the step count.
using States = std::vector<std::vector<int32_t>>;

// What a run reads other than the windows: T rows of the stream and of the
// logits of each router.
struct StepInput {
  std::vector<float> z;
  std::vector<std::vector<float>> logits;
};

struct StepOutput {
  std::vector<float> z_out;
  States states;
};

std::vector<uint32_t> Bits(const std::vector<float>& values) {
  std::vector<uint32_t> bits(values.size());
  if (!values.empty()) {
    std::memcpy(bits.data(), values.data(), values.size() * sizeof(float));
  }
  return bits;
}

// Expects that two runs gave the same windows and, bit for bit, the same
// stream.
void ExpectSame(const StepOutput& got, const StepOutput& want,
                const std::string& what) {
  SCOPED_TRACE(what);
  EXPECT_EQ(Bits(got.z_out), Bits(want.z_out));
  EXPECT_EQ(got.z_out.size(), want.z_out.size());
  EXPECT_EQ(got.states, want.states);
}

bool IsNan(float value) { return std::isnan(value); }

// The windows of a new conversation: zeros.
States ZeroStates(const std::vector<Group>& groups) {
  States states;
  for (const Group& group : groups) {
    states.emplace_back(group.window() + 1, 0);
  }
  return states;
}

// The inputs of step `step` of conversation `conversation`: one row.
StepInput MakeInput(const std::vector<Group>& groups, uint64_t conversation,
                    int step) {
  SyntheticRandom random(conversation * 1000003 + static_cast<uint64_t>(step));
  StepInput input;
  input.z.resize(kLatent);
  for (float& value : input.z) {
    value = random.NextFloat(-1.0f, 1.0f);
  }
  for (const Group& group : groups) {
    std::vector<float> logits(group.experts());
    for (float& value : logits) {
      value = random.NextFloat(-4.0f, 4.0f);
    }
    input.logits.push_back(std::move(logits));
  }
  return input;
}

// The rows of `steps`, one after the other, as the input of one run.
StepInput Concatenate(const std::vector<StepInput>& steps) {
  StepInput input;
  input.logits.resize(steps[0].logits.size());
  for (const StepInput& step : steps) {
    input.z.insert(input.z.end(), step.z.begin(), step.z.end());
    for (size_t g = 0; g < step.logits.size(); ++g) {
      input.logits[g].insert(input.logits[g].end(), step.logits[g].begin(),
                             step.logits[g].end());
    }
  }
  return input;
}

// What the model is to compute for `rows` rows: the references of the ops in
// the order of the graph.
StepOutput Reference(const std::vector<Group>& groups, int rows,
                     const StepInput& input, const States& states) {
  StepOutput output;
  std::vector<std::vector<int32_t>> traces;
  std::vector<std::vector<float>> weights;
  for (size_t g = 0; g < groups.size(); ++g) {
    const Group& group = groups[g];
    WindowedRouterParams params = group.router;
    params.rows = rows;
    std::vector<int32_t> state_out(group.window() + 1);
    std::vector<int32_t> trace(rows * (group.window() + 1));
    std::vector<float> weight(rows * group.window());
    WindowedRouterSelect(params, input.logits[g].data(),
                         /*logits_stride=*/group.experts(), states[g].data(),
                         state_out.data(), trace.data(), weight.data());
    output.states.push_back(std::move(state_out));
    traces.push_back(std::move(trace));
    weights.push_back(std::move(weight));
  }
  std::vector<float> z = input.z;
  for (size_t g = 0; g < groups.size(); ++g) {
    const Group& group = groups[g];
    WindowedMoeParams params = group.moe;
    params.rows = rows;
    std::vector<float> experts_out(z.size());
    WindowedMoeReference(
        params,
        [&group](uint32_t expert) {
          return group.bank.data() +
                 size_t{expert} * group.moe.layout.record_stride;
        },
        z.data(), traces[g].data(), weights[g].data(), experts_out.data());
    for (size_t i = 0; i < z.size(); ++i) {
      z[i] = z[i] + experts_out[i];
    }
  }
  output.z_out = std::move(z);
  return output;
}

// ---------------------------------------------------------------------------
// The compiled model.

class WindowedMoeCpuKernelsTest : public ::testing::Test {
 protected:
  // Compiles the model of `groups` for the CPU with the kernels.
  void CreateModel(std::vector<Group> groups) {
    // A model that the test had before goes first: it reads the bytes and the
    // bank file that are replaced below.
    compiled_model_.reset();
    env_.reset();
    groups_ = std::move(groups);
    const std::string bank_path = absl::StrCat(
        ::testing::TempDir(), "/",
        ::testing::UnitTest::GetInstance()->current_test_info()->name(),
        ".bank");
    ASSERT_NO_FATAL_FAILURE(WriteBankFile(groups_, bank_path));
    model_bytes_ = BuildModel(groups_, bank_path);

    LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
    env_.emplace(std::move(env));
    LITERT_ASSERT_OK_AND_ASSIGN(Options options, Options::Create());
    LITERT_ASSERT_OK(options.SetHardwareAccelerators(HwAccelerators::kCpu));
    LITERT_ASSERT_OK(options.AddBuildAction(
        [](internal::RuntimeProxy* /*runtime*/, LiteRtOptions built) {
          return internal::AddWindowedMoeCpuKernels(built);
        }));
    LITERT_ASSERT_OK_AND_ASSIGN(
        CompiledModel compiled_model,
        CompiledModel::Create(
            *env_, BufferRef<uint8_t>(model_bytes_.data(), model_bytes_.size()),
            options));
    compiled_model_.emplace(std::move(compiled_model));
  }

  // Runs `signature` (`rows` rows) on `input` and the windows `states`.
  void RunModel(absl::string_view signature, int rows, const StepInput& input,
                const States& states, StepOutput* output) {
    ASSERT_TRUE(compiled_model_.has_value());
    ASSERT_EQ(input.z.size(), static_cast<size_t>(rows) * kLatent);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto input_names, compiled_model_->GetSignatureInputNames(signature));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto output_names, compiled_model_->GetSignatureOutputNames(signature));
    LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers,
                                compiled_model_->CreateInputBuffers(signature));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto output_buffers, compiled_model_->CreateOutputBuffers(signature));
    ASSERT_EQ(input_names.size(), 1 + 2 * groups_.size());
    ASSERT_EQ(input_buffers.size(), input_names.size());
    ASSERT_EQ(output_names.size(), 1 + groups_.size());
    ASSERT_EQ(output_buffers.size(), output_names.size());

    int written = 0;
    for (size_t i = 0; i < input_names.size(); ++i) {
      const std::string name(input_names[i]);
      if (name == "z") {
        LITERT_ASSERT_OK(
            input_buffers[i].Write<float>(absl::MakeConstSpan(input.z)));
        ++written;
      }
      for (size_t g = 0; g < groups_.size(); ++g) {
        if (name == TensorName("router_logits", g)) {
          ASSERT_EQ(input.logits[g].size(),
                    static_cast<size_t>(rows) * groups_[g].experts());
          LITERT_ASSERT_OK(input_buffers[i].Write<float>(
              absl::MakeConstSpan(input.logits[g])));
          ++written;
        } else if (name == TensorName("window_state", g)) {
          ASSERT_EQ(states[g].size(),
                    static_cast<size_t>(groups_[g].window()) + 1);
          LITERT_ASSERT_OK(
              input_buffers[i].Write<int32_t>(absl::MakeConstSpan(states[g])));
          ++written;
        }
      }
    }
    ASSERT_EQ(written, static_cast<int>(input_names.size()));

    LITERT_ASSERT_OK(
        compiled_model_->Run(signature, input_buffers, output_buffers));

    output->z_out.assign(static_cast<size_t>(rows) * kLatent, 0.0f);
    output->states = ZeroStates(groups_);
    int read = 0;
    for (size_t i = 0; i < output_names.size(); ++i) {
      const std::string name(output_names[i]);
      if (name == "z_out") {
        LITERT_ASSERT_OK(
            output_buffers[i].Read<float>(absl::MakeSpan(output->z_out)));
        ++read;
      }
      for (size_t g = 0; g < groups_.size(); ++g) {
        if (name == TensorName("window_state", g)) {
          LITERT_ASSERT_OK(output_buffers[i].Read<int32_t>(
              absl::MakeSpan(output->states[g])));
          ++read;
        }
      }
    }
    ASSERT_EQ(read, static_cast<int>(output_names.size()));
  }

  // One decode step.
  void Decode(const StepInput& input, const States& states,
              StepOutput* output) {
    RunModel(kDecode, /*rows=*/1, input, states, output);
  }

  // Decodes steps [first, first + count) of `conversation` from `*states`,
  // which become the windows after the last step.
  void DecodeSteps(uint64_t conversation, int first, int count, States* states,
                   std::vector<StepOutput>* outputs) {
    for (int step = first; step < first + count; ++step) {
      StepOutput output;
      ASSERT_NO_FATAL_FAILURE(
          Decode(MakeInput(groups_, conversation, step), *states, &output));
      *states = output.states;
      outputs->push_back(std::move(output));
    }
  }

  std::vector<Group> groups_;
  std::vector<uint8_t> model_bytes_;
  std::optional<Environment> env_;
  std::optional<CompiledModel> compiled_model_;
};

TEST_F(WindowedMoeCpuKernelsTest, MonolithicDecodeMatchesReference) {
  ASSERT_NO_FATAL_FAILURE(CreateModel(DefaultGroups()));
  constexpr int kSteps = 96;
  States states = ZeroStates(groups_);
  int window_changes = 0;
  for (int step = 0; step < kSteps; ++step) {
    const StepInput input = MakeInput(groups_, /*conversation=*/1, step);
    StepOutput got;
    ASSERT_NO_FATAL_FAILURE(Decode(input, states, &got));
    const StepOutput want = Reference(groups_, /*rows=*/1, input, states);
    ASSERT_NO_FATAL_FAILURE(ExpectSame(got, want, absl::StrCat("step ", step)));
    ASSERT_FALSE(::testing::Test::HasFailure()) << "step " << step;
    // The step did something: the stream is finite and it is not the input.
    EXPECT_THAT(
        got.z_out,
        Each(ResultOf([](float value) { return std::isfinite(value); }, true)));
    EXPECT_NE(Bits(got.z_out), Bits(input.z));
    for (size_t g = 0; g < groups_.size(); ++g) {
      EXPECT_EQ(got.states[g].back(), step + 1);
      if (step > 0 && !std::equal(got.states[g].begin(),
                                  got.states[g].end() - 1, states[g].begin())) {
        ++window_changes;
      }
    }
    states = got.states;
  }
  // The windows slid: an expert was replaced in most steps.
  EXPECT_GT(window_changes, kSteps);
}

TEST_F(WindowedMoeCpuKernelsTest, ZeroStateStartsFromInitialWindow) {
  ASSERT_NO_FATAL_FAILURE(CreateModel(DefaultGroups()));
  StepInput input = MakeInput(groups_, /*conversation=*/2, /*step=*/0);
  // Group 0 starts as {5, 2, 9}. Its first step fills slot 0. Expert 2 has
  // the largest logit, but it is in another slot: the best that is free is 7.
  input.logits[0].assign(groups_[0].experts(), -1.0f);
  input.logits[0][2] = 5.0f;
  input.logits[0][7] = 3.0f;
  // Group 1 starts as {5, 2, 9} too, and its best expert is the 5 that slot
  // 0 holds: the slot keeps it.
  input.logits[1].assign(groups_[1].experts(), -1.0f);
  input.logits[1][5] = 4.0f;
  // Group 2 has no initial window of its own: {0, 1, 2, 3}.
  input.logits[2].assign(groups_[2].experts(), -1.0f);
  input.logits[2][8] = 2.0f;

  const States zero = ZeroStates(groups_);
  StepOutput got;
  ASSERT_NO_FATAL_FAILURE(Decode(input, zero, &got));
  EXPECT_THAT(got.states[0], ElementsAre(7, 2, 9, 1));
  EXPECT_THAT(got.states[1], ElementsAre(5, 2, 9, 1));
  EXPECT_THAT(got.states[2], ElementsAre(8, 1, 2, 3, 1));
  ExpectSame(got, Reference(groups_, /*rows=*/1, input, zero), "zero state");

  // A step count of zero is what starts a conversation: ids that come with
  // it are not looked at.
  const States stale = {{11, 11, 11, 0}, {3, 4, 6, 0}, {9, 9, 9, 9, 0}};
  StepOutput from_stale;
  ASSERT_NO_FATAL_FAILURE(Decode(input, stale, &from_stale));
  ExpectSame(from_stale, got, "stale ids with a zero step count");

  // With a step count that is not zero, the same ids are the window.
  const States resumed = {{11, 10, 8, 3}, {3, 4, 6, 3}, {9, 7, 6, 5, 4}};
  StepOutput from_resumed;
  ASSERT_NO_FATAL_FAILURE(Decode(input, resumed, &from_resumed));
  EXPECT_THAT(from_resumed.states[0], ElementsAre(2, 10, 8, 4));
  EXPECT_THAT(from_resumed.states[1], ElementsAre(5, 4, 6, 4));
  EXPECT_THAT(from_resumed.states[2], ElementsAre(8, 7, 6, 5, 5));
  ExpectSame(from_resumed, Reference(groups_, /*rows=*/1, input, resumed),
             "resumed state");
}

TEST_F(WindowedMoeCpuKernelsTest, TwoConversationsInterleaved) {
  ASSERT_NO_FATAL_FAILURE(CreateModel(DefaultGroups()));
  constexpr int kSteps = 24;
  constexpr uint64_t kFirst = 31;
  constexpr uint64_t kSecond = 32;

  // Each conversation on its own.
  std::vector<StepOutput> first_alone;
  std::vector<StepOutput> second_alone;
  States states = ZeroStates(groups_);
  ASSERT_NO_FATAL_FAILURE(
      DecodeSteps(kFirst, 0, kSteps, &states, &first_alone));
  states = ZeroStates(groups_);
  ASSERT_NO_FATAL_FAILURE(
      DecodeSteps(kSecond, 0, kSteps, &states, &second_alone));
  // They are different conversations.
  ASSERT_NE(first_alone.back().states, second_alone.back().states);

  // The two in turns on the same model, each with its own windows.
  States first_states = ZeroStates(groups_);
  States second_states = ZeroStates(groups_);
  for (int step = 0; step < kSteps; ++step) {
    std::vector<StepOutput> first;
    std::vector<StepOutput> second;
    ASSERT_NO_FATAL_FAILURE(
        DecodeSteps(kFirst, step, 1, &first_states, &first));
    ASSERT_NO_FATAL_FAILURE(
        DecodeSteps(kSecond, step, 1, &second_states, &second));
    ExpectSame(first[0], first_alone[step],
               absl::StrCat("first conversation, step ", step));
    ExpectSame(second[0], second_alone[step],
               absl::StrCat("second conversation, step ", step));
  }
}

TEST_F(WindowedMoeCpuKernelsTest, RollbackReplaysIdentically) {
  ASSERT_NO_FATAL_FAILURE(CreateModel(DefaultGroups()));
  constexpr uint64_t kConversation = 41;
  constexpr int kSnapshotStep = 10;
  constexpr int kReplayed = 7;

  States states = ZeroStates(groups_);
  std::vector<StepOutput> ignored;
  ASSERT_NO_FATAL_FAILURE(
      DecodeSteps(kConversation, 0, kSnapshotStep, &states, &ignored));
  const States snapshot = states;

  std::vector<StepOutput> first_time;
  ASSERT_NO_FATAL_FAILURE(DecodeSteps(kConversation, kSnapshotStep, kReplayed,
                                      &states, &first_time));
  ASSERT_NE(states, snapshot);

  // Steps of another continuation in between do not matter either.
  States abandoned = snapshot;
  ASSERT_NO_FATAL_FAILURE(
      DecodeSteps(/*conversation=*/42, kSnapshotStep, 3, &abandoned, &ignored));

  // Back to the snapshot: the same steps give the same stream and windows.
  states = snapshot;
  std::vector<StepOutput> second_time;
  ASSERT_NO_FATAL_FAILURE(DecodeSteps(kConversation, kSnapshotStep, kReplayed,
                                      &states, &second_time));
  ASSERT_EQ(second_time.size(), first_time.size());
  for (int i = 0; i < kReplayed; ++i) {
    ExpectSame(second_time[i], first_time[i],
               absl::StrCat("replayed step ", kSnapshotStep + i));
  }
}

TEST_F(WindowedMoeCpuKernelsTest, MultiRowVerifyEqualsSingleSteps) {
  ASSERT_NO_FATAL_FAILURE(CreateModel(DefaultGroups()));
  constexpr uint64_t kConversation = 51;
  // From a new conversation (the first row starts the windows) and from the
  // windows of a conversation that is under way.
  for (const int first_step : {0, 9}) {
    SCOPED_TRACE(absl::StrCat("rows from step ", first_step));
    States states = ZeroStates(groups_);
    std::vector<StepOutput> ignored;
    ASSERT_NO_FATAL_FAILURE(
        DecodeSteps(kConversation, 0, first_step, &states, &ignored));
    const States before = states;

    // Four single steps.
    std::vector<StepOutput> singles;
    ASSERT_NO_FATAL_FAILURE(DecodeSteps(kConversation, first_step, kPrefillRows,
                                        &states, &singles));
    StepOutput want;
    for (const StepOutput& single : singles) {
      want.z_out.insert(want.z_out.end(), single.z_out.begin(),
                        single.z_out.end());
    }
    want.states = states;

    // The same four rows in one run.
    std::vector<StepInput> rows;
    for (int step = first_step; step < first_step + kPrefillRows; ++step) {
      rows.push_back(MakeInput(groups_, kConversation, step));
    }
    const StepInput input = Concatenate(rows);
    StepOutput got;
    ASSERT_NO_FATAL_FAILURE(
        RunModel(kPrefill4, kPrefillRows, input, before, &got));
    ExpectSame(got, want, "four rows");
    ExpectSame(got, Reference(groups_, kPrefillRows, input, before),
               "reference of four rows");
  }
}

// Nodes whose operands have the same shapes and whose attributes differ
// cannot be told apart: their runs fail, which shows as a stream of NaN.
TEST_F(WindowedMoeCpuKernelsTest, NodesThatCannotBeToldApartFailTheRun) {
  {
    // Two routers of the same shapes that combine differently.
    std::vector<Group> groups = {MakeGroup(12, 3, 16, 2, /*seed=*/61),
                                 MakeGroup(12, 3, 16, 2, /*seed=*/62)};
    groups[1].router.combine = WindowedRouterParams::kSigmoid;
    ASSERT_NO_FATAL_FAILURE(CreateModel(std::move(groups)));
    const States states = {{4, 5, 6, 7}, {1, 2, 3, 9}};
    StepOutput got;
    ASSERT_NO_FATAL_FAILURE(Decode(MakeInput(groups_, 6, 0), states, &got));
    EXPECT_THAT(got.z_out, Each(ResultOf(IsNan, true)));
    // The windows are as they were.
    EXPECT_EQ(got.states, states);
  }
  {
    // Two expert ops of the same shapes that round differently. The routers
    // are the same, and they run.
    std::vector<Group> groups = {MakeGroup(12, 3, 16, 2, /*seed=*/63),
                                 MakeGroup(12, 3, 16, 2, /*seed=*/64)};
    groups[1].moe.activation_quant = WindowedMoeParams::kDynamicInt8;
    ASSERT_NO_FATAL_FAILURE(CreateModel(std::move(groups)));
    const States states = ZeroStates(groups_);
    const StepInput input = MakeInput(groups_, 6, 1);
    StepOutput got;
    ASSERT_NO_FATAL_FAILURE(Decode(input, states, &got));
    EXPECT_THAT(got.z_out, Each(ResultOf(IsNan, true)));
    EXPECT_EQ(got.states, Reference(groups_, /*rows=*/1, input, states).states);
  }
}

// An op whose attributes do not parse fails its runs.
TEST_F(WindowedMoeCpuKernelsTest, AttributesThatDoNotParseFailTheRun) {
  std::vector<Group> groups = {MakeGroup(12, 3, 16, 2, /*seed=*/71)};
  WindowedMoeParams bad = groups[0].moe;
  bad.layout.weight_bits = 3;
  groups[0].moe_attrs = SerializeWindowedMoe(bad);
  ASSERT_NO_FATAL_FAILURE(CreateModel(std::move(groups)));
  const States states = ZeroStates(groups_);
  const StepInput input = MakeInput(groups_, 7, 0);
  StepOutput got;
  ASSERT_NO_FATAL_FAILURE(Decode(input, states, &got));
  EXPECT_THAT(got.z_out, Each(ResultOf(IsNan, true)));
  // The router is fine.
  EXPECT_EQ(got.states, Reference(groups_, /*rows=*/1, input, states).states);
}

// Without a failure, no output is NaN (the check above is not vacuous).
TEST_F(WindowedMoeCpuKernelsTest, GroupsOfTheSameShapesAndAttributesRun) {
  ASSERT_NO_FATAL_FAILURE(CreateModel({MakeGroup(12, 3, 16, 2, /*seed=*/81),
                                       MakeGroup(12, 3, 16, 2, /*seed=*/82)}));
  const States states = ZeroStates(groups_);
  const StepInput input = MakeInput(groups_, 8, 0);
  StepOutput got;
  ASSERT_NO_FATAL_FAILURE(Decode(input, states, &got));
  EXPECT_THAT(got.z_out, Each(Not(ResultOf(IsNan, true))));
  ExpectSame(got, Reference(groups_, /*rows=*/1, input, states), "step");
}

// ---------------------------------------------------------------------------
// Registration.

std::vector<std::string> CustomOpNames(LiteRtOptions options) {
  std::vector<std::string> names;
  for (const auto& custom_op : options->custom_op_options) {
    names.push_back(custom_op.op_name);
  }
  return names;
}

TEST(WindowedMoeCpuKernelsOptionsTest, AddsTheTwoKernelsOnce) {
  EXPECT_EQ(internal::AddWindowedMoeCpuKernels(nullptr),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtOptions options = nullptr;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(internal::AddWindowedMoeCpuKernels(options), kLiteRtStatusOk);
  EXPECT_THAT(CustomOpNames(options),
              ElementsAre(kWindowedRouterSelectOp, kWindowedMoeOp));
  for (const auto& custom_op : options->custom_op_options) {
    EXPECT_EQ(custom_op.op_version, 1);
  }

  // The options have a node that keeps the kernels alive. It hashes to a
  // constant: its payload is not a string.
  LiteRtOpaqueOptions opaque = nullptr;
  ASSERT_EQ(LiteRtGetOpaqueOptions(options, &opaque), kLiteRtStatusOk);
  ASSERT_NE(opaque, nullptr);
  void* payload = nullptr;
  ASSERT_EQ(LiteRtFindOpaqueOptionsData(
                opaque, internal::kWindowedMoeCpuKernelsOptionsId, &payload),
            kLiteRtStatusOk);
  EXPECT_NE(payload, nullptr);
  uint64_t hash = 0;
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(opaque, &hash), kLiteRtStatusOk);
  uint64_t hash_again = 0;
  ASSERT_EQ(LiteRtGetOpaqueOptionsHash(opaque, &hash_again), kLiteRtStatusOk);
  EXPECT_EQ(hash, hash_again);

  // A second call adds nothing.
  ASSERT_EQ(internal::AddWindowedMoeCpuKernels(options), kLiteRtStatusOk);
  EXPECT_THAT(CustomOpNames(options),
              ElementsAre(kWindowedRouterSelectOp, kWindowedMoeOp));

  // Options that no model was created with release the kernels (a leak
  // would fail the sanitizer runs of this test).
  LiteRtDestroyOptions(options);
}

// The kernels belong to the options and to the models created with them:
// either may go first.
TEST(WindowedMoeCpuKernelsOptionsTest, KernelsOutliveTheOptions) {
  const std::vector<Group> groups = {MakeGroup(12, 3, 16, 2, /*seed=*/91)};
  const std::string bank_path =
      absl::StrCat(::testing::TempDir(), "/kernels_outlive_the_options.bank");
  ASSERT_NO_FATAL_FAILURE(WriteBankFile(groups, bank_path));
  const std::vector<uint8_t> model_bytes = BuildModel(groups, bank_path);

  LiteRtEnvironment env = nullptr;
  ASSERT_EQ(LiteRtCreateEnvironment(0, nullptr, &env), kLiteRtStatusOk);
  LiteRtModel model = nullptr;
  ASSERT_EQ(LiteRtCreateModelFromBuffer(env, model_bytes.data(),
                                        model_bytes.size(), &model),
            kLiteRtStatusOk);
  LiteRtOptions options = nullptr;
  ASSERT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
  ASSERT_EQ(
      LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu),
      kLiteRtStatusOk);
  ASSERT_EQ(internal::AddWindowedMoeCpuKernels(options), kLiteRtStatusOk);

  // Two models with the same options.
  LiteRtCompiledModel first = nullptr;
  LiteRtCompiledModel second = nullptr;
  ASSERT_EQ(LiteRtCreateCompiledModel(env, model, options, &first),
            kLiteRtStatusOk);
  ASSERT_EQ(LiteRtCreateCompiledModel(env, model, options, &second),
            kLiteRtStatusOk);

  LiteRtDestroyCompiledModel(first);
  LiteRtDestroyOptions(options);
  LiteRtDestroyCompiledModel(second);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env);
}

}  // namespace
}  // namespace litert
