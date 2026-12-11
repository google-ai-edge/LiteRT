/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_BACKENDS_ML_DRIFT_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_BACKENDS_ML_DRIFT_H_

// ML Drift backend adapter for the Qwen3.5 tests; see test_backends.h for the
// XNNPACK one. Runs over OpenCL, or over Metal on Apple platforms. Needs a GPU
// at run time (`requires-gpu-sm90` test targets on Linux, `*_mac` targets on
// macOS).

#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "ml_drift/common/precision.h"  // from @ml_drift
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"  // IWYU pragma: keep
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/qwen3_5/qwen3_5_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/qwen3_5/test_backends.h"
#if defined(__APPLE__)
#include "tensor/runners/ml_drift/compiled_ml_drift_metal_model_runner.h"
#else
#include "tensor/runners/ml_drift/compiled_ml_drift_model_runner.h"
#include "tensor/runners/ml_drift/ml_drift_cl_model_runner.h"
#endif  // defined(__APPLE__)
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3_5 {

#if defined(__APPLE__)
using MlDriftTestRunner = CompiledMlDriftMetalModelRunner;
#else
using MlDriftTestRunner = CompiledMlDriftModelRunner<MlDriftClBackend>;
#endif  // defined(__APPLE__)

struct MlDriftBackend {
  using Tag = MlDriftMixinTag;
  static constexpr char kName[] = "MlDrift";

  // Compiles the graph ending in `outputs` for the GPU in FP32, feeds `inputs`
  // and returns one float vector per output, in order. Placeholders and
  // outputs must be named: the runner binds by name.
  static absl::StatusOr<std::vector<std::vector<float>>> RunAll(
      const std::vector<FedInput>& inputs,
      const std::vector<TensorHandle>& outputs) {
    std::vector<TensorHandle> flat_inputs;
    flat_inputs.reserve(inputs.size());
    for (const FedInput& input : inputs) {
      flat_inputs.push_back(input.placeholder);
    }
    MlDriftTestRunner runner(flat_inputs, outputs,
                             ml_drift::CalculationsPrecision::kF32);
    LRT_TENSOR_RETURN_IF_ERROR(runner.BuildModel());

    for (const FedInput& input : inputs) {
      const std::string name(input.placeholder.GetName());
      TensorHandle fed(TensorInit{
          .name = name,
          .type = Type::kFP32,
          .shape = input.placeholder.GetShape(),
          .buffer = std::vector<float>(input.data.begin(), input.data.end())});
      LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(name, fed));
    }
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());

    // Layout-aware readback: the raw device buffer is in ML Drift's padded
    // storage layout, not logical BHWC order.
    std::vector<std::vector<float>> results;
    results.reserve(outputs.size());
    for (const TensorHandle& output : outputs) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          std::vector<float> values,
          runner.GetFloatOutput(std::string(output.GetName())));
      results.push_back(std::move(values));
    }
    return results;
  }

  static absl::StatusOr<std::vector<float>> Run(
      const std::vector<FedInput>& inputs, TensorHandle output) {
    LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<std::vector<float>> results,
                                RunAll(inputs, {output}));
    return results[0];
  }
};

}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_BACKENDS_ML_DRIFT_H_
