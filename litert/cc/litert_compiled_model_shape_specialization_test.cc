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

// Tests of "Add" mode shape specializations (see
// CompilerOptions::AddShapeSpecialization) through CompiledModel.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <ios>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_element_type.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_layout.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/litert_ranked_tensor_type.h"
#include "litert/cc/litert_tensor_buffer.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"

namespace litert {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

// model_magic_test.tflite has the signatures "prefill" and "decode". Their
// shapes use magic numbers for the context length and the prefill length.
constexpr absl::string_view kMagicModel = "model_magic_test.tflite";
constexpr int64_t kContextMagicNumber = 8209;
constexpr int64_t kPrefillMagicNumber = 4099;
// Small lengths keep the memory of the test low: with a context of 8192 and a
// prefill of 4096 it peaked at about 6 GB.
constexpr int64_t kContextLength = 1280;
constexpr int64_t kPrefillLength = 256;
constexpr int64_t kShortPrefillLength = 128;

// magic_number_composite.tflite has the signature "serving_default" with input
// "x" of shape 1 x 131 x 8. The magic number 131 is also used inside the
// decomposition of a composite op.
constexpr absl::string_view kCompositeModel = "magic_number_composite.tflite";
constexpr int64_t kCompositeMagicNumber = 131;

// simple_add_dynamic_shape_signature.tflite has the signature "serving_default"
// whose inputs have a dynamic batch size.
constexpr absl::string_view kDynamicModel =
    "simple_add_dynamic_shape_signature.tflite";

// simple_add_op_qc_v75_precompiled.tflite was compiled for NPU ahead of time.
constexpr absl::string_view kPrecompiledModel =
    "simple_add_op_qc_v75_precompiled.tflite";

// An environment whose magic numbers are replaced as given by `configs`.
class MagicNumberEnvironment {
 public:
  explicit MagicNumberEnvironment(
      const std::vector<LiteRtMagicNumberConfig>& configs)
      : configs_(static_cast<LiteRtMagicNumberConfigs*>(calloc(
                     1, sizeof(LiteRtMagicNumberConfigs) +
                            sizeof(LiteRtMagicNumberConfig) * configs.size())),
                 &free) {
    configs_->num_configs = configs.size();
    for (size_t i = 0; i < configs.size(); ++i) {
      configs_->configs[i] = configs[i];
    }
    const std::array options = {
        EnvironmentOptions::Option{EnvironmentOptions::Tag::kMagicNumberConfigs,
                                   static_cast<const void*>(configs_.get())}};
    env_ = Environment::Create(EnvironmentOptions(options));
  }

  Expected<Environment>& env() { return env_; }

 private:
  std::unique_ptr<LiteRtMagicNumberConfigs, void (*)(void*)> configs_;
  Expected<Environment> env_ = Unexpected(kLiteRtStatusErrorNotFound);
};

std::vector<LiteRtMagicNumberConfig> MagicModelConfigs(int64_t prefill_length) {
  return {{kContextMagicNumber, kContextLength, nullptr},
          {kPrefillMagicNumber, prefill_length, "prefill"}};
}

// Reads a test model into memory. Replacing magic numbers writes to the model,
// which a model loaded from a file does not allow.
std::string ReadModel(absl::string_view name) {
  std::ifstream file(testing::GetTestFilePath(name), std::ios::binary);
  EXPECT_TRUE(file.is_open()) << name;
  return std::string((std::istreambuf_iterator<char>(file)),
                     std::istreambuf_iterator<char>());
}

BufferRef<uint8_t> AsBuffer(const std::string& model) {
  return BufferRef<uint8_t>(model.data(), model.size());
}

Expected<Options> CpuOptions() {
  LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
  LITERT_RETURN_IF_ERROR(options.SetHardwareAccelerators(HwAccelerators::kCpu));
  return options;
}

// Returns the names and the current dims of the inputs of `signature_key`.
Expected<std::vector<std::pair<std::string, std::vector<int32_t>>>> InputShapes(
    const CompiledModel& compiled_model, absl::string_view signature_key) {
  LITERT_ASSIGN_OR_RETURN(size_t signature_index,
                          compiled_model.GetSignatureIndex(signature_key));
  LITERT_ASSIGN_OR_RETURN(
      auto names, compiled_model.GetSignatureInputNames(signature_index));
  std::vector<std::pair<std::string, std::vector<int32_t>>> shapes;
  for (size_t i = 0; i < names.size(); ++i) {
    LITERT_ASSIGN_OR_RETURN(
        Layout layout, compiled_model.GetInputTensorLayout(signature_index, i));
    const auto dims = layout.Dimensions();
    shapes.emplace_back(std::string(names[i]),
                        std::vector<int32_t>(dims.begin(), dims.end()));
  }
  return shapes;
}

using Shapes = std::vector<std::pair<std::string, std::vector<int32_t>>>;

// Returns the names and the dims of the inputs (or the outputs) of
// `signature_key` as its signature reports them.
Expected<Shapes> SignatureShapes(const CompiledModel& compiled_model,
                                 absl::string_view signature_key, bool inputs) {
  LITERT_ASSIGN_OR_RETURN(auto signatures, compiled_model.GetSignatures());
  for (const auto& signature : signatures) {
    if (signature.Key() != signature_key) {
      continue;
    }
    Shapes shapes;
    auto add_shape = [&shapes](absl::string_view name,
                               const RankedTensorType& type) {
      const auto dims = type.Layout().Dimensions();
      shapes.emplace_back(std::string(name),
                          std::vector<int32_t>(dims.begin(), dims.end()));
    };
    // No conditional expression of Expected values: MSVC fails to compile one
    // as the argument of LITERT_ASSIGN_OR_RETURN.
    if (inputs) {
      for (const auto name : signature.InputNames()) {
        LITERT_ASSIGN_OR_RETURN(RankedTensorType type,
                                signature.InputTensorType(name));
        add_shape(name, type);
      }
    } else {
      for (const auto name : signature.OutputNames()) {
        LITERT_ASSIGN_OR_RETURN(RankedTensorType type,
                                signature.OutputTensorType(name));
        add_shape(name, type);
      }
    }
    return shapes;
  }
  return Unexpected(kLiteRtStatusErrorNotFound, "No such signature");
}

// Writes the same deterministic contents for buffers of the same type.
Expected<void> Fill(TensorBuffer& buffer) {
  LITERT_ASSIGN_OR_RETURN(RankedTensorType type, buffer.TensorType());
  LITERT_ASSIGN_OR_RETURN(size_t size, buffer.PackedSize());
  LITERT_ASSIGN_OR_RETURN(auto locked,
                          TensorBufferScopedLock::Create<uint8_t>(
                              buffer, TensorBuffer::LockMode::kWrite));
  // Zero is valid for any input, including token ids.
  memset(locked.second, 0, size);
  if (type.ElementType() == ElementType::Float32) {
    for (size_t i = 0; i < size / sizeof(float); ++i) {
      const float value = static_cast<float>(i % 7) * 0.25f - 0.5f;
      memcpy(locked.second + i * sizeof(float), &value, sizeof(float));
    }
  }
  return {};
}

// Runs `signature_key` on filled inputs and returns the bytes of the outputs.
Expected<std::vector<std::vector<uint8_t>>> RunSignature(
    CompiledModel& compiled_model, absl::string_view signature_key) {
  LITERT_ASSIGN_OR_RETURN(auto inputs,
                          compiled_model.CreateInputBuffers(signature_key));
  LITERT_ASSIGN_OR_RETURN(auto outputs,
                          compiled_model.CreateOutputBuffers(signature_key));
  for (auto& input : inputs) {
    LITERT_RETURN_IF_ERROR(Fill(input));
  }
  LITERT_RETURN_IF_ERROR(compiled_model.Run(signature_key, inputs, outputs));
  std::vector<std::vector<uint8_t>> results;
  for (auto& output : outputs) {
    LITERT_ASSIGN_OR_RETURN(size_t size, output.PackedSize());
    LITERT_ASSIGN_OR_RETURN(auto locked,
                            TensorBufferScopedLock::Create<const uint8_t>(
                                output, TensorBuffer::LockMode::kRead));
    results.emplace_back(locked.second, locked.second + size);
  }
  return results;
}

TEST(CompiledModelShapeSpecializationTest, AddsStaticSignature) {
  // Each compiled model replaces the magic numbers of its own copy.
  const std::string reference_model = ReadModel(kMagicModel);
  const std::string model = ReadModel(kMagicModel);

  // Reference: "prefill" with the short prefill length replaced in place.
  MagicNumberEnvironment short_env(MagicModelConfigs(kShortPrefillLength));
  LITERT_ASSERT_OK(short_env.env());
  LITERT_ASSERT_OK_AND_ASSIGN(Options short_options, CpuOptions());
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel reference,
      CompiledModel::Create(*short_env.env(), AsBuffer(reference_model),
                            short_options));
  LITERT_ASSERT_OK_AND_ASSIGN(auto short_shapes,
                              InputShapes(reference, "prefill"));

  // "prefill" keeps the configured prefill length and "prefill_short" is added
  // for the short one.
  MagicNumberEnvironment env(MagicModelConfigs(kPrefillLength));
  LITERT_ASSERT_OK(env.env());
  LITERT_ASSERT_OK_AND_ASSIGN(Options options, CpuOptions());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& compiler_options,
                              options.GetCompilerOptions());
  LITERT_ASSERT_OK(compiler_options.AddShapeSpecialization(
      "prefill", "prefill_short", short_shapes));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel compiled_model,
      CompiledModel::Create(*env.env(), AsBuffer(model), options));

  // The new signature comes after those of the model.
  ASSERT_EQ(compiled_model.GetNumSignatures(),
            reference.GetNumSignatures() + 1);
  LITERT_ASSERT_OK_AND_ASSIGN(
      size_t added_index, compiled_model.GetSignatureIndex("prefill_short"));
  EXPECT_EQ(added_index, reference.GetNumSignatures());
  LITERT_ASSERT_OK_AND_ASSIGN(auto reference_names,
                              reference.GetSignatureInputNames("prefill"));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto added_names, compiled_model.GetSignatureInputNames("prefill_short"));
  EXPECT_THAT(added_names, ElementsAreArray(reference_names));

  // It has the requested shapes, and its source keeps its own.
  LITERT_ASSERT_OK_AND_ASSIGN(auto added_shapes,
                              InputShapes(compiled_model, "prefill_short"));
  EXPECT_EQ(added_shapes, short_shapes);
  LITERT_ASSERT_OK_AND_ASSIGN(auto source_shapes,
                              InputShapes(compiled_model, "prefill"));
  EXPECT_NE(source_shapes, short_shapes);

  // Their signatures report the same.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto added_signature_shapes,
      SignatureShapes(compiled_model, "prefill_short", /*inputs=*/true));
  EXPECT_EQ(added_signature_shapes, short_shapes);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto source_signature_shapes,
      SignatureShapes(compiled_model, "prefill", /*inputs=*/true));
  EXPECT_EQ(source_signature_shapes, source_shapes);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto added_output_shapes,
      SignatureShapes(compiled_model, "prefill_short", /*inputs=*/false));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto reference_output_shapes,
      SignatureShapes(reference, "prefill", /*inputs=*/false));
  EXPECT_EQ(added_output_shapes, reference_output_shapes);

  // It computes what the reference computes.
  LITERT_ASSERT_OK_AND_ASSIGN(auto expected_outputs,
                              RunSignature(reference, "prefill"));
  LITERT_ASSERT_OK_AND_ASSIGN(auto outputs,
                              RunSignature(compiled_model, "prefill_short"));
  ASSERT_FALSE(outputs.empty());
  EXPECT_EQ(outputs, expected_outputs);

  // The source still runs, with larger outputs.
  LITERT_ASSERT_OK_AND_ASSIGN(auto source_outputs,
                              RunSignature(compiled_model, "prefill"));
  EXPECT_NE(source_outputs, expected_outputs);
}

TEST(CompiledModelShapeSpecializationTest, AddsStaticSignatureOfDynamicOne) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(Options options, CpuOptions());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& compiler_options,
                              options.GetCompilerOptions());
  // "serving_default" adds "arg0" and "arg1", both ? x 128 x 4.
  const std::vector<std::pair<std::string, std::vector<int32_t>>> shapes = {
      {"arg0", {2, 128, 4}}, {"arg1", {2, 128, 4}}};
  LITERT_ASSERT_OK(compiler_options.AddShapeSpecialization("serving_default",
                                                           "batch_2", shapes));
  LITERT_ASSERT_OK_AND_ASSIGN(
      CompiledModel compiled_model,
      CompiledModel::Create(env, testing::GetTestFilePath(kDynamicModel),
                            options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto added_shapes,
                              InputShapes(compiled_model, "batch_2"));
  EXPECT_EQ(added_shapes, shapes);

  // Its signature reports the static shapes, while its source stays dynamic.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto signature_shapes,
      SignatureShapes(compiled_model, "batch_2", /*inputs=*/true));
  EXPECT_EQ(signature_shapes, shapes);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto output_shapes,
      SignatureShapes(compiled_model, "batch_2", /*inputs=*/false));
  ASSERT_EQ(output_shapes.size(), 1);
  EXPECT_THAT(output_shapes[0].second, ElementsAre(2, 128, 4));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto source_shapes,
      SignatureShapes(compiled_model, "serving_default", /*inputs=*/true));
  ASSERT_EQ(source_shapes.size(), 2);
  EXPECT_THAT(source_shapes[0].second, ElementsAre(-1, 128, 4));

  // Both inputs are filled alike, so the output is twice the input.
  LITERT_ASSERT_OK_AND_ASSIGN(auto inputs,
                              compiled_model.CreateInputBuffers("batch_2"));
  LITERT_ASSERT_OK_AND_ASSIGN(auto outputs,
                              compiled_model.CreateOutputBuffers("batch_2"));
  ASSERT_EQ(inputs.size(), 2);
  ASSERT_EQ(outputs.size(), 1);
  LITERT_ASSERT_OK(Fill(inputs[0]));
  LITERT_ASSERT_OK(Fill(inputs[1]));
  LITERT_ASSERT_OK(compiled_model.Run("batch_2", inputs, outputs));
  constexpr size_t kNumElements = 2 * 128 * 4;
  LITERT_ASSERT_OK_AND_ASSIGN(size_t output_size, outputs[0].PackedSize());
  ASSERT_EQ(output_size, kNumElements * sizeof(float));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input,
                              TensorBufferScopedLock::Create<const float>(
                                  inputs[0], TensorBuffer::LockMode::kRead));
  LITERT_ASSERT_OK_AND_ASSIGN(auto output,
                              TensorBufferScopedLock::Create<const float>(
                                  outputs[0], TensorBuffer::LockMode::kRead));
  for (size_t i = 0; i < kNumElements; ++i) {
    ASSERT_FLOAT_EQ(output.second[i], 2 * input.second[i]) << i;
  }
}

TEST(CompiledModelShapeSpecializationTest, NewSignatureMustBeSelected) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  const std::vector<std::pair<std::string, std::vector<int32_t>>> shapes = {
      {"arg0", {2, 128, 4}}, {"arg1", {2, 128, 4}}};

  // Selecting only the source leaves the new signature without any use.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(Options options, CpuOptions());
    LITERT_ASSERT_OK_AND_ASSIGN(auto& compiler_options,
                                options.GetCompilerOptions());
    LITERT_ASSERT_OK(compiler_options.AddShapeSpecialization(
        "serving_default", "batch_2", shapes));
    LITERT_ASSERT_OK_AND_ASSIGN(auto& runtime_options,
                                options.GetRuntimeOptions());
    const std::vector<absl::string_view> selected = {"serving_default"};
    LITERT_ASSERT_OK(runtime_options.SetSelectedSignatures(selected));
    auto compiled_model = CompiledModel::Create(
        env, testing::GetTestFilePath(kDynamicModel), options);
    ASSERT_FALSE(compiled_model);
    EXPECT_EQ(compiled_model.Error().Status(),
              kLiteRtStatusErrorInvalidArgument);
  }

  // The new signature can be selected by its key, even without its source.
  {
    LITERT_ASSERT_OK_AND_ASSIGN(Options options, CpuOptions());
    LITERT_ASSERT_OK_AND_ASSIGN(auto& compiler_options,
                                options.GetCompilerOptions());
    LITERT_ASSERT_OK(compiler_options.AddShapeSpecialization(
        "serving_default", "batch_2", shapes));
    LITERT_ASSERT_OK_AND_ASSIGN(auto& runtime_options,
                                options.GetRuntimeOptions());
    const std::vector<absl::string_view> selected = {"batch_2"};
    LITERT_ASSERT_OK(runtime_options.SetSelectedSignatures(selected));
    LITERT_ASSERT_OK_AND_ASSIGN(
        CompiledModel compiled_model,
        CompiledModel::Create(env, testing::GetTestFilePath(kDynamicModel),
                              options));
    LITERT_ASSERT_OK_AND_ASSIGN(auto added_shapes,
                                InputShapes(compiled_model, "batch_2"));
    EXPECT_EQ(added_shapes, shapes);
    LITERT_ASSERT_OK_AND_ASSIGN(auto outputs,
                                RunSignature(compiled_model, "batch_2"));
    EXPECT_EQ(outputs.size(), 1);
  }
}

// The dispatch ops of a model compiled for NPU only fit the shapes it was
// compiled for.
TEST(CompiledModelShapeSpecializationTest, RejectsModelCompiledForNpu) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(Options options, CpuOptions());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& compiler_options,
                              options.GetCompilerOptions());
  LITERT_ASSERT_OK(compiler_options.AddShapeSpecialization(
      "", "other", {{"arg0", {1}}}));
  auto compiled_model = CompiledModel::Create(
      env, testing::GetTestFilePath(kPrecompiledModel), options);
  ASSERT_FALSE(compiled_model);
  EXPECT_EQ(compiled_model.Error().Status(), kLiteRtStatusErrorUnsupported);
}

TEST(CompiledModelShapeSpecializationTest, InvalidSpecializationFailsCreate) {
  MagicNumberEnvironment env(MagicModelConfigs(kPrefillLength));
  LITERT_ASSERT_OK(env.env());
  LITERT_ASSERT_OK_AND_ASSIGN(Options options, CpuOptions());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& compiler_options,
                              options.GetCompilerOptions());
  LITERT_ASSERT_OK(compiler_options.AddShapeSpecialization(
      "no_such_signature", "prefill_short", {{"tokens", {1, 128}}}));
  const std::string model = ReadModel(kMagicModel);
  auto compiled_model =
      CompiledModel::Create(*env.env(), AsBuffer(model), options);
  ASSERT_FALSE(compiled_model);
  EXPECT_EQ(compiled_model.Error().Status(), kLiteRtStatusErrorInvalidArgument);
}

// A decomposition is shared by all instances of a subgraph, so a new signature
// that would need a different one must not execute it. On CPU it would.
TEST(CompiledModelShapeSpecializationTest,
     DecompositionWithMagicNumberNeedsFullDelegation) {
  MagicNumberEnvironment env({{kCompositeMagicNumber, 128, nullptr}});
  LITERT_ASSERT_OK(env.env());
  LITERT_ASSERT_OK_AND_ASSIGN(Options options, CpuOptions());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& compiler_options,
                              options.GetCompilerOptions());
  LITERT_ASSERT_OK(compiler_options.AddShapeSpecialization(
      "serving_default", "serving_64", {{"x", {1, 64, 8}}}));
  const std::string model = ReadModel(kCompositeModel);
  auto compiled_model =
      CompiledModel::Create(*env.env(), AsBuffer(model), options);
  ASSERT_FALSE(compiled_model);
  EXPECT_EQ(compiled_model.Error().Status(), kLiteRtStatusErrorUnsupported);
}

}  // namespace
}  // namespace litert
