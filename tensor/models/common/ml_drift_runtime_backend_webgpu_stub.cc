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

// `ml_drift_runtime_backend.h` WebGPU entry points on platforms where the
// Tensor API does not build Dawn (Android, Apple, ...): WebGPU is reported as
// unavailable and nothing compiles.

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/backends/ml_drift/arithmetic_ml_drift.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common {

struct MlDriftWebGpuDeviceState {};

namespace internal {
namespace {

absl::Status NotCompiledIn() {
  return absl::UnimplementedError(
      "The ml_drift WebGPU backend is not compiled into this binary (only "
      "Windows and Linux builds include Dawn); use the native GPU API.");
}

}  // namespace

bool MlDriftWebGpuCompiledIn() { return false; }

bool UseMlDriftWebGpu(const MlDriftBackendOptions& options) {
  switch (options.gpu_api) {
    case MlDriftBackendOptions::GpuApi::kWebGpu:
      return true;
    case MlDriftBackendOptions::GpuApi::kNative:
      return false;
    case MlDriftBackendOptions::GpuApi::kAuto: {
      const char* env = std::getenv("LRT_GPU_API");
      return env != nullptr && absl::EqualsIgnoreCase(env, "webgpu");
    }
  }
  return false;
}

std::shared_ptr<MlDriftWebGpuDeviceState> CreateMlDriftWebGpuDeviceState(
    const MlDriftBackendOptions& options) {
  return std::make_shared<MlDriftWebGpuDeviceState>();
}

void SetMlDriftWebGpuPerformanceReporting(MlDriftWebGpuDeviceState&, bool) {}

absl::Status CheckMlDriftWebGpuAvailable() { return NotCompiledIn(); }

absl::Status ResetMlDriftWebGpuDeviceState(const DecoderLayout& layout,
                                           int max_seq_len,
                                           MlDriftWebGpuDeviceState* state) {
  return NotCompiledIn();
}

absl::Status PrepareMlDriftWebGpuDeviceStateForCompile(
    const DecoderLayout& layout, int cache_len,
    MlDriftWebGpuDeviceState* state) {
  return NotCompiledIn();
}

bool UseMlDriftWebGpuKvCacheWrites(const DecoderLayout& layout, int seq_len,
                                   int cache_len,
                                   const MlDriftWebGpuDeviceState* state) {
  return false;
}

absl::StatusOr<std::unique_ptr<ForwardPass>> CompileMlDriftWebGpuLayoutPass(
    const DecoderLayout& layout, ForwardGraph<MlDriftMixinTag> graph,
    std::shared_ptr<MlDriftWebGpuDeviceState> state) {
  return NotCompiledIn();
}

void AbortMlDriftWebGpuWeightCache(MlDriftWebGpuDeviceState* state) {}

void BeginMlDriftWebGpuCompileBatch(MlDriftWebGpuDeviceState* state) {}

void EndMlDriftWebGpuCompileBatch(MlDriftWebGpuDeviceState* state) {}

size_t MlDriftWebGpuWeightsCacheHits(const MlDriftWebGpuDeviceState* state) {
  return 0;
}

size_t MlDriftWebGpuWeightsCacheInserts(
    const MlDriftWebGpuDeviceState* state) {
  return 0;
}

void MlDriftWebGpuPreloadWeightCache(MlDriftWebGpuDeviceState* state) {}

bool MlDriftWebGpuHasPreloadedWeight(const MlDriftWebGpuDeviceState* state,
                                     absl::string_view name) {
  return false;
}

bool MlDriftWebGpuNeedsWeightCacheModelToken(
    const MlDriftWebGpuDeviceState* state) {
  return false;
}

void EnsureMlDriftWebGpuWeightCacheModelToken(
    const DecoderLayout& layout, absl::Span<const TensorHandle> output_handles,
    MlDriftWebGpuDeviceState* state) {}

class MlDriftWebGpuCompileWeightSession::Impl
    : public ::litert::tensor::examples::TensorMapping {
 public:
  explicit Impl(::litert::tensor::examples::TensorMapping* weights)
      : weights_(weights) {}

  absl::StatusOr<TensorHandle> Get(absl::string_view model_name) override {
    return weights_->Get(model_name);
  }
  absl::Status Set(absl::string_view model_name, TensorHandle tensor) override {
    return weights_->Set(model_name, std::move(tensor));
  }

 private:
  ::litert::tensor::examples::TensorMapping* weights_;
};

MlDriftWebGpuCompileWeightSession::MlDriftWebGpuCompileWeightSession(
    MlDriftWebGpuDeviceState* state,
    ::litert::tensor::examples::TensorMapping* weights, bool kv_only_prefix)
    : impl_(std::make_unique<Impl>(weights)) {}

MlDriftWebGpuCompileWeightSession::~MlDriftWebGpuCompileWeightSession() =
    default;

::litert::tensor::examples::TensorMapping&
MlDriftWebGpuCompileWeightSession::mapping() {
  return *impl_;
}

void MlDriftWebGpuCompileWeightSession::Commit() {}

}  // namespace internal
}  // namespace litert::tensor::models::common
