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

// Registers the Gemma 4 family (`E2B`, `E4B`, `26B-A4B`, `31B`) with the Tensor
// API `DecoderRegistry` under `model_type` `"gemma4"` and `"gemma4_text"`:
// XNNPACK on CPU, ML Drift on GPU.
//
// Note: LiteRT-LM's standard agent runner also supports dense Gemma 4 models,
// whereas this Tensor API decoder additionally supports `Gemma4-26B-A4B` MoE
// (`SparseMoeGatedMlp`), direct Hugging Face `.safetensors` and `.gguf`
// checkpoint loading, and XNNPACK/ML Drift backend execution.

#include <memory>
#include <utility>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/traits_based_decoder.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_runtime.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::gemma4 {
namespace {

// Hugging Face `config.json` `"model_type"` values for multimodal (`"gemma4"`)
// and text-only (`"gemma4_text"`) Gemma 4 checkpoints.
constexpr absl::string_view kGemma4ModelType = "gemma4";
constexpr absl::string_view kGemma4TextModelType = "gemma4_text";

absl::StatusOr<std::unique_ptr<common::TensorApiDecoder>>
CreateGemma4DecoderImpl(absl::string_view model_type,
                        const common::DecoderOptions& decoder_options) {
  const common::DecoderOptions options =
      common::WithDefaultPrefillBuckets(decoder_options);
  std::unique_ptr<RuntimeBackend> backend;
  switch (options.hardware) {
    case common::DecoderHardware::kCpu:
      if (options.use_ynnpack) {
        backend =
            std::make_unique<common::YnnpackRuntimeBackend<Gemma4ModelTraits>>(
                common::YnnpackBackendOptions{
                    .num_threads = options.num_threads,
                    .decode_num_threads = options.decode_num_threads});
      } else {
        backend =
            std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
                common::XnnpackBackendOptions{
                    .num_threads = options.num_threads,
                    .decode_num_threads = options.decode_num_threads,
                    .weight_cache_path = options.weight_cache_path,
                    .weight_cache_model_token =
                        options.weight_cache_model_token});
      }
      break;
    case common::DecoderHardware::kGpu: {
      const common::MlDriftBackendOptions ml_drift_options{
          .gpu_api = common::ToMlDriftGpuApi(options.gpu_api),
          .use_fp16 = options.use_fp16,
          .allow_8bit_convs = true,
          .program_cache_path = options.program_cache_path,
          .convert_weights_on_gpu = options.convert_weights_on_gpu,
          .weight_cache_path = options.weight_cache_path,
          .weight_cache_model_token = options.weight_cache_model_token,
      };
      LRT_TENSOR_RETURN_IF_ERROR(
          common::MlDriftRuntimeBackend<Gemma4ModelTraits>::CheckAvailable(
              ml_drift_options));
      backend =
          std::make_unique<common::MlDriftRuntimeBackend<Gemma4ModelTraits>>(
              ml_drift_options);
      break;
    }
  }
  return common::CreateTraitsBasedDecoder<Gemma4RuntimeTraits>(
      model_type, options, std::move(backend));
}

absl::StatusOr<std::unique_ptr<common::TensorApiDecoder>> CreateGemma4Decoder(
    const common::DecoderOptions& decoder_options) {
  return CreateGemma4DecoderImpl(kGemma4ModelType, decoder_options);
}

absl::StatusOr<std::unique_ptr<common::TensorApiDecoder>>
CreateGemma4TextDecoder(const common::DecoderOptions& decoder_options) {
  return CreateGemma4DecoderImpl(kGemma4TextModelType, decoder_options);
}

}  // namespace

LITERT_TENSOR_REGISTER_DECODER(kGemma4ModelType, CreateGemma4Decoder);
LITERT_TENSOR_REGISTER_DECODER(kGemma4TextModelType, CreateGemma4TextDecoder);

}  // namespace litert::tensor::models::gemma4
