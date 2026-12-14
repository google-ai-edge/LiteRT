// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Runs a model with a custom operator on the GPU. The GPU implementation of
// the operator is in this sample (custom_scale_op.h) and is handed to LiteRT
// through an environment option. No LiteRT source is changed.
//
// Takes the path of models/custom_scale.tflite as its only argument. Exits
// with 0 if the GPU output matches the values computed on the CPU.

#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_options.h"
#include "litert/samples/gpu_custom_op/custom_scale_op.h"
#include "ml_drift_delegate/delegate/ml_drift_custom_op_registry.h"

namespace {

constexpr int kHeight = 2;
constexpr int kWidth = 3;
constexpr int kChannels = 5;
constexpr float kAlpha = 2.5f;

// The model in models/custom_scale.tflite has a single `litert_custom_scale`
// node. Its custom options are a FlexBuffer map holding `alpha` = 2.5. Input
// and output are float32 [1, kHeight, kWidth, kChannels].
bool Run(const std::string& model_path) {
  // 1. Register the operator under the name the model uses for it. Finish
  //    registering before the environment is created. The registry has to
  //    outlive the environment.
  litert::ml_drift::MlDriftCustomOpRegistry registry;
  if (const auto status = registry.Register<litert::samples::CustomScaleOp>(
          litert::samples::kCustomScaleName,
          {.read_attrs = litert::samples::ReadCustomScaleAttrs});
      !status.ok()) {
    std::cerr << "Failed to register the operator: " << status.message()
              << "\n";
    return false;
  }

  // 2. Pass the registry to LiteRT in the environment options. The
  //    environment has to outlive the compiled model.
  const std::vector<litert::EnvironmentOptions::Option> env_options = {
      {litert::EnvironmentOptions::Tag::kMlDriftCustomOpRegistry,
       static_cast<const void*>(&registry)},
  };
  auto env =
      litert::Environment::Create(litert::EnvironmentOptions(env_options));
  if (!env) {
    std::cerr << "Failed to create the environment.\n";
    return false;
  }

  // 3. Compile the model for the GPU. No GPU option is needed for the custom
  //    operator.
  auto options = litert::Options::Create();
  if (!options) {
    std::cerr << "Failed to create the options.\n";
    return false;
  }
  options->SetHardwareAccelerators(litert::HwAccelerators::kGpu);

  auto compiled_model =
      litert::CompiledModel::Create(*env, model_path, *options);
  if (!compiled_model) {
    std::cerr << "Failed to compile " << model_path << " for the GPU.\n";
    return false;
  }

  // 4. Run it.
  auto input_buffers = compiled_model->CreateInputBuffers();
  auto output_buffers = compiled_model->CreateOutputBuffers();
  if (!input_buffers || !output_buffers || input_buffers->size() != 1 ||
      output_buffers->size() != 1) {
    std::cerr << "Failed to create the input and output buffers.\n";
    return false;
  }

  std::vector<float> input(kHeight * kWidth * kChannels);
  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = 0.1f * static_cast<float>(i) - 1.0f;
  }
  if (!(*input_buffers)[0].Write<float>(absl::MakeConstSpan(input))) {
    std::cerr << "Failed to write the input.\n";
    return false;
  }
  if (!compiled_model->Run(*input_buffers, *output_buffers)) {
    std::cerr << "Failed to run the model.\n";
    return false;
  }
  std::vector<float> output(input.size());
  if (!(*output_buffers)[0].Read<float>(absl::MakeSpan(output))) {
    std::cerr << "Failed to read the output.\n";
    return false;
  }

  // 5. Compare with the values computed on the CPU. The tolerance allows for
  //    half-float precision on the GPU.
  bool matches = true;
  for (size_t i = 0; i < input.size(); ++i) {
    const float expected = kAlpha * input[i];
    // Written so that a NaN output counts as a mismatch.
    if (!(std::abs(output[i] - expected) <= 2e-3f)) {
      std::cerr << "Mismatch at " << i << ": got " << output[i] << ", expected "
                << expected << "\n";
      matches = false;
    }
  }
  if (matches) {
    std::cout << "The custom operator ran on the GPU: " << input.size()
              << " values match alpha * input (alpha = " << kAlpha << ").\n";
  }
  return matches;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <path to custom_scale.tflite>\n";
    return 1;
  }
  return Run(argv[1]) ? 0 : 1;
}
