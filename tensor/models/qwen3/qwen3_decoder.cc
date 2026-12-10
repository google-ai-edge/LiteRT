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

// Registers the dense Qwen3 decoder with the Tensor API `DecoderRegistry`
// under `model_type` "qwen3": XNNPACK on CPU, ML Drift with the shared fused
// transformer kernels on GPU.
//
// Note: LiteRT-LM's standard agent runner (`third_party/odml/litert/agent/runner`)
// already provides native runner support for Qwen 3 and Qwen 3.5. This Tensor
// API decoder is intended for direct Hugging Face `.safetensors` / `.gguf`
// checkpoint loading, custom C++ Tensor API pipelines, and XNNPACK/ML Drift
// backend experimentation.

#include <memory>
#include <utility>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/traits_based_decoder.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3/qwen3_forward_pass.h"
#include "tensor/models/qwen3/qwen3_runtime.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3 {
namespace {

absl::StatusOr<std::unique_ptr<common::TensorApiDecoder>> CreateQwen3Decoder(
    const common::DecoderOptions& decoder_options) {
  const common::DecoderOptions options =
      common::WithDefaultPrefillBuckets(decoder_options);
  std::unique_ptr<RuntimeBackend> backend;
  switch (options.hardware) {
    case common::DecoderHardware::kCpu:
      backend =
          std::make_unique<common::XnnpackRuntimeBackend<Qwen3ModelTraits>>(
              common::XnnpackBackendOptions{
                  .num_threads = options.num_threads,
                  .decode_num_threads = options.decode_num_threads});
      break;
    case common::DecoderHardware::kGpu: {
      const common::MlDriftBackendOptions ml_drift_options{
          .gpu_api = common::ToMlDriftGpuApi(options.gpu_api),
          .use_fp16 = options.use_fp16,
      };
      LRT_TENSOR_RETURN_IF_ERROR(
          common::MlDriftRuntimeBackend<Qwen3ModelTraits>::CheckAvailable(
              ml_drift_options));
      backend =
          std::make_unique<common::MlDriftRuntimeBackend<Qwen3ModelTraits>>(
              ml_drift_options);
      break;
    }
  }
  return common::CreateTraitsBasedDecoder<Qwen3RuntimeTraits>(
      "qwen3", options, std::move(backend));
}

}  // namespace

LITERT_TENSOR_REGISTER_DECODER("qwen3", CreateQwen3Decoder);

}  // namespace litert::tensor::models::qwen3
