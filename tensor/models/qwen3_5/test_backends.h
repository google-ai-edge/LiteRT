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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_BACKENDS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_BACKENDS_H_

// Backend adapters for the Qwen3.5 tests. The targeted runners are the direct
// XNNPACK runner (CPU, this header) and the ML Drift runner (GPU,
// test_backends_ml_drift.h); both expose the same `Run()` / `RunAll()` so a
// test is written once and instantiated per backend.

#include <string>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/xnnpack/arithmetic.h"  // IWYU pragma: keep
#include "tensor/buffer.h"
#include "tensor/examples/ops/transformer/transformer_ops_xnnpack.h"  // IWYU pragma: keep
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3_5 {

// A graph input placeholder paired with the host data to feed it.
struct FedInput {
  TensorHandle placeholder;
  absl::Span<const float> data;
};

struct XnnpackBackend {
  using Tag = XnnpackMixinTag;
  static constexpr char kName[] = "Xnnpack";

  // Runs the graph ending in `outputs`, feeding `inputs`; returns one float
  // vector per output, in order.
  static absl::StatusOr<std::vector<std::vector<float>>> RunAll(
      const std::vector<FedInput>& inputs,
      const std::vector<TensorHandle>& outputs) {
    LRT_TENSOR_ASSIGN_OR_RETURN(XnnpackRunner runner,
                                XnnpackRunner::Create(outputs));
    for (const FedInput& input : inputs) {
      LRT_TENSOR_RETURN_IF_ERROR(
          runner.SetInput(input.placeholder, input.data));
    }
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
    std::vector<std::vector<float>> results;
    results.reserve(outputs.size());
    for (const TensorHandle& output : outputs) {
      LRT_TENSOR_ASSIGN_OR_RETURN(LockedBufferSpan<const float> values,
                                  runner.ReadOutputAs<float>(output));
      results.emplace_back(values.begin(), values.end());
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

// Gives typed tests readable names ("…/Xnnpack", "…/MlDrift").
struct TestBackendNames {
  template <class Backend>
  static std::string GetName(int /*index*/) {
    return Backend::kName;
  }
};

}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_TEST_BACKENDS_H_
