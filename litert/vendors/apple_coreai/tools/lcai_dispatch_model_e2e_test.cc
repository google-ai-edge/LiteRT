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

// Runs dispatch models built by `BuildDispatchModelFromLcai` through
// `LiteRtCompiledModel` and the statically linked Apple CoreAI dispatch API,
// with the fake CoreAI runtime standing in for the CoreAI framework.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/options/litert_apple_coreai_options.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"
#include "litert/vendors/apple_coreai/dispatch/coreai_tensor_buffer.h"
#include "litert/vendors/apple_coreai/dispatch/testing/fake_coreai_runtime.h"
#include "litert/vendors/apple_coreai/schema/lcai_manifest_generated.h"
#include "litert/vendors/apple_coreai/tools/lcai_dispatch_model.h"
#include "litert/vendors/apple_coreai/tools/lcai_test_util.h"
#include "litert/vendors/apple_coreai/utils/lcai_extraction_util.h"

namespace litert::apple_coreai {
namespace {

using ::litert::apple_coreai::fake_runtime::ResetRuntimeState;
using ::litert::apple_coreai::fake_runtime::RuntimeState;
using ::litert::apple_coreai::lcai_testing::BuildLcaiContainer;
using ::litert::apple_coreai::lcai_testing::Float32Port;
using ::litert::apple_coreai::lcai_testing::LcaiTestFile;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::EndsWith;

litert::Environment& DefaultEnvironment() {
  static auto* env = []() {
    auto created = litert::Environment::Create(litert::EnvironmentOptions({}));
    return new litert::Environment(std::move(*created));
  }();
  return *env;
}

// Owns the C objects of one compiled dispatch model.
class CompiledDispatchModel {
 public:
  ~CompiledDispatchModel() {
    if (compiled_model_ != nullptr) LiteRtDestroyCompiledModel(compiled_model_);
    if (options_ != nullptr) LiteRtDestroyOptions(options_);
    if (model_ != nullptr) LiteRtDestroyModel(model_);
  }

  // Loads `serialized` (which must outlive this object) and compiles it for
  // the NPU, with `coreai_options` if given.
  void Compile(BufferRef<uint8_t> serialized,
               const AppleCoreAiOptions* coreai_options = nullptr) {
    LiteRtEnvironment env = DefaultEnvironment().Get();
    ASSERT_EQ(LiteRtCreateModelFromBuffer(env, serialized.Data(),
                                          serialized.Size(), &model_),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtCreateOptions(&options_), kLiteRtStatusOk);
    ASSERT_EQ(
        LiteRtSetOptionsHardwareAccelerators(options_, kLiteRtHwAcceleratorNpu),
        kLiteRtStatusOk);
    if (coreai_options != nullptr) {
      const char* identifier = nullptr;
      void* payload = nullptr;
      void (*payload_deleter)(void*) = nullptr;
      ASSERT_EQ(coreai_options->GetOpaqueOptionsData(&identifier, &payload,
                                                     &payload_deleter),
                kLiteRtStatusOk);
      LiteRtOpaqueOptions opaque_options = nullptr;
      ASSERT_EQ(LiteRtCreateOpaqueOptions(identifier, payload, payload_deleter,
                                          &opaque_options),
                kLiteRtStatusOk);
      ASSERT_EQ(LiteRtAddOpaqueOptions(options_, opaque_options),
                kLiteRtStatusOk);
    }
    ASSERT_EQ(
        LiteRtCreateCompiledModel(env, model_, options_, &compiled_model_),
        kLiteRtStatusOk);
  }

  // Runs signature `signature_index` on float32 `inputs` and returns the
  // float32 outputs. The signature's subgraph has the same index.
  void Run(size_t signature_index,
           const std::vector<std::vector<float>>& inputs,
           std::vector<std::vector<float>>* outputs) {
    LiteRtEnvironment env = DefaultEnvironment().Get();
    LiteRtSubgraph subgraph = nullptr;
    ASSERT_EQ(LiteRtGetModelSubgraph(model_, signature_index, &subgraph),
              kLiteRtStatusOk);
    LiteRtParamIndex num_inputs = 0;
    LiteRtParamIndex num_outputs = 0;
    ASSERT_EQ(LiteRtGetNumSubgraphInputs(subgraph, &num_inputs),
              kLiteRtStatusOk);
    ASSERT_EQ(LiteRtGetNumSubgraphOutputs(subgraph, &num_outputs),
              kLiteRtStatusOk);
    ASSERT_EQ(num_inputs, inputs.size());

    std::vector<LiteRtTensorBuffer> input_buffers;
    std::vector<LiteRtTensorBuffer> output_buffers;
    buffer_types_.clear();
    auto make_buffer = [&](bool is_input, size_t index,
                           LiteRtTensorBuffer* buffer) {
      LiteRtTensor tensor = nullptr;
      LiteRtTensorBufferRequirements requirements = nullptr;
      if (is_input) {
        ASSERT_EQ(LiteRtGetSubgraphInput(subgraph, index, &tensor),
                  kLiteRtStatusOk);
        ASSERT_EQ(LiteRtGetCompiledModelInputBufferRequirements(
                      compiled_model_, signature_index, index, &requirements),
                  kLiteRtStatusOk);
      } else {
        ASSERT_EQ(LiteRtGetSubgraphOutput(subgraph, index, &tensor),
                  kLiteRtStatusOk);
        ASSERT_EQ(LiteRtGetCompiledModelOutputBufferRequirements(
                      compiled_model_, signature_index, index, &requirements),
                  kLiteRtStatusOk);
      }
      LiteRtRankedTensorType tensor_type;
      ASSERT_EQ(LiteRtGetRankedTensorType(tensor, &tensor_type),
                kLiteRtStatusOk);
      LiteRtTensorBufferType buffer_type = kLiteRtTensorBufferTypeUnknown;
      ASSERT_EQ(LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(
                    requirements, 0, &buffer_type),
                kLiteRtStatusOk);
      buffer_types_.push_back(buffer_type);
      size_t buffer_size = 0;
      ASSERT_EQ(LiteRtGetTensorBufferRequirementsBufferSize(requirements,
                                                            &buffer_size),
                kLiteRtStatusOk);
      ASSERT_EQ(LiteRtCreateManagedTensorBuffer(env, buffer_type, &tensor_type,
                                                buffer_size, buffer),
                kLiteRtStatusOk);
    };

    for (size_t i = 0; i < num_inputs; ++i) {
      LiteRtTensorBuffer buffer = nullptr;
      make_buffer(/*is_input=*/true, i, &buffer);
      ASSERT_NE(buffer, nullptr);
      input_buffers.push_back(buffer);
      void* host = nullptr;
      ASSERT_EQ(LiteRtLockTensorBuffer(buffer, &host,
                                       kLiteRtTensorBufferLockModeWrite),
                kLiteRtStatusOk);
      std::memcpy(host, inputs[i].data(), inputs[i].size() * sizeof(float));
      ASSERT_EQ(LiteRtUnlockTensorBuffer(buffer), kLiteRtStatusOk);
    }
    std::vector<size_t> output_sizes;
    for (size_t i = 0; i < num_outputs; ++i) {
      LiteRtTensorBuffer buffer = nullptr;
      make_buffer(/*is_input=*/false, i, &buffer);
      ASSERT_NE(buffer, nullptr);
      output_buffers.push_back(buffer);
      size_t size = 0;
      ASSERT_EQ(LiteRtGetTensorBufferPackedSize(buffer, &size),
                kLiteRtStatusOk);
      output_sizes.push_back(size);
    }

    ASSERT_EQ(
        LiteRtRunCompiledModel(compiled_model_, signature_index,
                               input_buffers.size(), input_buffers.data(),
                               output_buffers.size(), output_buffers.data()),
        kLiteRtStatusOk);

    outputs->clear();
    for (size_t i = 0; i < num_outputs; ++i) {
      void* host = nullptr;
      ASSERT_EQ(LiteRtLockTensorBuffer(output_buffers[i], &host,
                                       kLiteRtTensorBufferLockModeRead),
                kLiteRtStatusOk);
      const auto* data = static_cast<const float*>(host);
      outputs->emplace_back(data, data + output_sizes[i] / sizeof(float));
      ASSERT_EQ(LiteRtUnlockTensorBuffer(output_buffers[i]), kLiteRtStatusOk);
    }
    for (LiteRtTensorBuffer buffer : input_buffers) {
      LiteRtDestroyTensorBuffer(buffer);
    }
    for (LiteRtTensorBuffer buffer : output_buffers) {
      LiteRtDestroyTensorBuffer(buffer);
    }
  }

  // Buffer types of the inputs, then the outputs, used by the last `Run`.
  const std::vector<LiteRtTensorBufferType>& buffer_types() const {
    return buffer_types_;
  }

 private:
  std::vector<LiteRtTensorBufferType> buffer_types_;
  LiteRtModel model_ = nullptr;
  LiteRtOptions options_ = nullptr;
  LiteRtCompiledModel compiled_model_ = nullptr;
};

std::vector<std::string> LastInputNames() {
  auto& state = RuntimeState();
  absl::MutexLock lock(state.mu);
  return state.last_input_names;
}

std::vector<std::string> LastOutputNames() {
  auto& state = RuntimeState();
  absl::MutexLock lock(state.mu);
  return state.last_output_names;
}

TEST(LcaiDispatchModelEndToEndTest, RunsEverySignatureThroughTheDispatchApi) {
  ResetRuntimeState();
  // The fake runtime loads a bundle only if it contains `main.mlirb`. It
  // implements "main" (y = x + x) and "aux_mul" (prod = lhs * rhs).
  const std::vector<LcaiTestFile> files = {
      {"main.mlirb", "MLIR bytecode"},
      {"weights/w.bin", "abc"},
  };
  const std::vector<LcaiFunctionSpec> functions = {
      LcaiFunctionSpec{
          "main", {Float32Port("x", {2, 2})}, {Float32Port("y", {2, 2})}},
      LcaiFunctionSpec{"aux_mul",
                       {Float32Port("lhs", {3}), Float32Port("rhs", {3})},
                       {Float32Port("prod", {3})}},
  };
  const std::vector<uint8_t> lcai = BuildLcaiContainer(files, functions);
  LITERT_ASSERT_OK_AND_ASSIGN(OwningBufferRef<uint8_t> serialized,
                              BuildDispatchModelFromLcai(lcai));

  CompiledDispatchModel compiled;
  ASSERT_NO_FATAL_FAILURE(compiled.Compile(serialized));

  std::vector<std::vector<float>> outputs;
  ASSERT_NO_FATAL_FAILURE(compiled.Run(/*signature_index=*/0,
                                       {{1.5f, -2.0f, 3.25f, 0.0f}}, &outputs));
  ASSERT_EQ(outputs.size(), 1);
  EXPECT_THAT(outputs[0], ElementsAreArray({3.0f, -4.0f, 6.5f, 0.0f}));
  EXPECT_THAT(LastInputNames(), ElementsAre("x"));
  EXPECT_THAT(LastOutputNames(), ElementsAre("y"));

  ASSERT_NO_FATAL_FAILURE(compiled.Run(
      /*signature_index=*/1, {{1.0f, 2.0f, 3.0f}, {4.0f, -5.0f, 0.5f}},
      &outputs));
  ASSERT_EQ(outputs.size(), 1);
  EXPECT_THAT(outputs[0], ElementsAreArray({4.0f, -10.0f, 1.5f}));
  EXPECT_THAT(LastInputNames(), ElementsAre("lhs", "rhs"));
  EXPECT_THAT(LastOutputNames(), ElementsAre("prod"));

  // The first signature still runs after the second one did.
  ASSERT_NO_FATAL_FAILURE(compiled.Run(
      /*signature_index=*/0, {{0.5f, 0.25f, -1.0f, 8.0f}}, &outputs));
  EXPECT_THAT(outputs[0], ElementsAreArray({1.0f, 0.5f, -2.0f, 16.0f}));

  auto& state = RuntimeState();
  absl::MutexLock lock(state.mu);
  EXPECT_GE(state.model_load_count, 1);
}

TEST(LcaiDispatchModelEndToEndTest, RunsOnRuntimeOwnedBuffers) {
  ResetRuntimeState();
  LITERT_ASSERT_OK_AND_ASSIGN(AppleCoreAiOptions coreai_options,
                              AppleCoreAiOptions::Create());
  LITERT_ASSERT_OK(coreai_options.SetUseRuntimeOwnedBuffers(true));
  const std::vector<uint8_t> lcai = BuildLcaiContainer(
      {{"main.mlirb", "MLIR"}},
      std::vector{LcaiFunctionSpec{
          "main", {Float32Port("x", {3})}, {Float32Port("y", {3})}}});
  LITERT_ASSERT_OK_AND_ASSIGN(OwningBufferRef<uint8_t> serialized,
                              BuildDispatchModelFromLcai(lcai));

  CompiledDispatchModel compiled;
  ASSERT_NO_FATAL_FAILURE(compiled.Compile(serialized, &coreai_options));
  std::vector<std::vector<float>> outputs;
  ASSERT_NO_FATAL_FAILURE(
      compiled.Run(/*signature_index=*/0, {{1.0f, -2.0f, 4.5f}}, &outputs));
  ASSERT_EQ(outputs.size(), 1);
  EXPECT_THAT(outputs[0], ElementsAreArray({2.0f, -4.0f, 9.0f}));
  EXPECT_THAT(compiled.buffer_types(),
              Each(kLiteRtTensorBufferTypeAppleCoreAiTensorBuffer));
}

// `dispatch_element_types.txt` is the documented table of the element types
// the dispatch runtime binds; `aimodel_manifest_test` pins the Python manifest
// to the same file.
TEST(LcaiDispatchModelEndToEndTest, ElementTypeTableMatchesTheRuntime) {
  std::ifstream table(::litert::testing::GetLiteRtPath(
      "vendors/apple_coreai/tools/dispatch_element_types.txt"));
  ASSERT_TRUE(table.is_open());
  std::set<std::string> listed;
  for (std::string line; std::getline(table, line);) {
    if (!line.empty() && line[0] != '#') {
      listed.insert(line);
    }
  }

  std::set<std::string> supported;
  for (const schema::LcaiElementType type :
       schema::EnumValuesLcaiElementType()) {
    auto element_type = MapLcaiElementType(type);
    ASSERT_TRUE(element_type.HasValue())
        << schema::EnumNameLcaiElementType(type);
    const int32_t dims[] = {2};
    const LiteRtRankedTensorType tensor_type = {*element_type,
                                                ::litert::BuildLayout(dims)};
    const bool bindable =
        std::string(MapElementType(*element_type)) != "unknown";
    EXPECT_EQ(bindable, DenseBufferSize(tensor_type).HasValue())
        << schema::EnumNameLcaiElementType(type);
    if (bindable) {
      supported.insert(schema::EnumNameLcaiElementType(type));
    }
  }
  EXPECT_EQ(listed, supported);
}

TEST(LcaiDispatchModelEndToEndTest, PortOrderFollowsTheManifest) {
  ResetRuntimeState();
  // The fake runtime's "sub_ports" descriptor lists its inputs as
  // {"z_rhs", "a_lhs"}; the model binds them in manifest order instead.
  const std::vector<uint8_t> lcai = BuildLcaiContainer(
      {{"main.mlirb", "MLIR"}},
      std::vector{LcaiFunctionSpec{
          "sub_ports",
          {Float32Port("a_lhs", {2}), Float32Port("z_rhs", {2})},
          {Float32Port("diff", {2})}}});
  LITERT_ASSERT_OK_AND_ASSIGN(OwningBufferRef<uint8_t> serialized,
                              BuildDispatchModelFromLcai(lcai));

  CompiledDispatchModel compiled;
  ASSERT_NO_FATAL_FAILURE(compiled.Compile(serialized));
  std::vector<std::vector<float>> outputs;
  ASSERT_NO_FATAL_FAILURE(compiled.Run(
      /*signature_index=*/0, {{10.0f, 20.0f}, {3.0f, 5.0f}}, &outputs));
  ASSERT_EQ(outputs.size(), 1);
  EXPECT_THAT(outputs[0], ElementsAreArray({7.0f, 15.0f}));
  EXPECT_THAT(LastInputNames(), ElementsAre("a_lhs", "z_rhs"));
}

TEST(LcaiDispatchModelEndToEndTest, RunsCompiledBundleAsAimodelc) {
  ResetRuntimeState();
  // A `coreai-build compile` bundle for one SoC has `main-<soc>.mlirb` and no
  // `main.mlirb`; Core AI (and the fake runtime) only load it from a
  // `*.aimodelc` directory.
  const std::vector<uint8_t> lcai = BuildLcaiContainer(
      {{"main.hash", "hash"},
       {"main-h18p.mlirb", "h18p code"},
       {"main-h18p-delegates/MPSGraph/resources.bin", "w"}},
      std::vector{LcaiFunctionSpec{
          "main", {Float32Port("x", {3})}, {Float32Port("y", {3})}}});
  LITERT_ASSERT_OK_AND_ASSIGN(OwningBufferRef<uint8_t> serialized,
                              BuildDispatchModelFromLcai(lcai));

  CompiledDispatchModel compiled;
  ASSERT_NO_FATAL_FAILURE(compiled.Compile(serialized));
  std::vector<std::vector<float>> outputs;
  ASSERT_NO_FATAL_FAILURE(
      compiled.Run(/*signature_index=*/0, {{1.0f, -2.0f, 4.5f}}, &outputs));
  ASSERT_EQ(outputs.size(), 1);
  EXPECT_THAT(outputs[0], ElementsAreArray({2.0f, -4.0f, 9.0f}));
  auto& state = RuntimeState();
  absl::MutexLock lock(state.mu);
  EXPECT_THAT(state.last_loaded_path, EndsWith("/main.aimodelc"));
}

}  // namespace
}  // namespace litert::apple_coreai
