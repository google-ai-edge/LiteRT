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

#include "tensor/models/common/ml_drift_runtime_backend.h"

#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/tensor_api_decoder.h"

namespace litert::tensor::models::common {
namespace {

struct StubConfig {
  int hidden_size = 16;
};

struct StubModelTraits {
  using Config = StubConfig;
  static DecoderLayout Layout(const Config&) { return {}; }
  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config&, examples::TensorMapping&, int, int) {
    return absl::UnimplementedError("stub");
  }
};

TEST(ToMlDriftGpuApiTest, MapsEveryDecoderGpuApi) {
  EXPECT_EQ(ToMlDriftGpuApi(DecoderGpuApi::kAuto),
            MlDriftBackendOptions::GpuApi::kAuto);
  EXPECT_EQ(ToMlDriftGpuApi(DecoderGpuApi::kNative),
            MlDriftBackendOptions::GpuApi::kNative);
  EXPECT_EQ(ToMlDriftGpuApi(DecoderGpuApi::kWebGpu),
            MlDriftBackendOptions::GpuApi::kWebGpu);
}

TEST(MlDriftRuntimeBackendTest, ReportsNativeSubblockCapabilities) {
  MlDriftRuntimeBackend<StubModelTraits> backend;
  EXPECT_TRUE(backend.SupportsNativeSubblockQuantization());
  EXPECT_FALSE(backend.SupportsNativeSubblockStackedExperts());
}

}  // namespace
}  // namespace litert::tensor::models::common
