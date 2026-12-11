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

// GPU instantiation of the Qwen3.5 graph test suite (ML Drift runner over
// OpenCL, FP32).

#include <gtest/gtest.h>
#include "tensor/models/qwen3_5/qwen3_5_graph_test_suite.h"
#include "tensor/models/qwen3_5/test_backends.h"
#include "tensor/models/qwen3_5/test_backends_ml_drift.h"

namespace litert::tensor::models::qwen3_5::graph_test_internal {

INSTANTIATE_TYPED_TEST_SUITE_P(MlDrift, Qwen3_5GraphTest,
                               ::testing::Types<MlDriftBackend>,
                               TestBackendNames);

}  // namespace litert::tensor::models::qwen3_5::graph_test_internal
