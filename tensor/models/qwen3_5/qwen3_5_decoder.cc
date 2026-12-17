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

// Registers Qwen 3.5 with the Tensor API `DecoderRegistry` under the
// `model_type`s of its multimodal ("qwen3_5") and text-only ("qwen3_5_text")
// checkpoints: XNNPACK on CPU, ML Drift with the fused Qwen 3.5 kernels on GPU.

#include <memory>
#include <utility>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/tensor_api_decoder.h"
#include "tensor/models/common/traits_based_decoder.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_graph.h"
#include "tensor/models/qwen3_5/qwen3_5_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/qwen3_5/qwen3_5_runtime.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3_5 {
namespace {

// Hugging Face `config.json` `"model_type"` values for Qwen 3.5 checkpoints:
// multimodal checkpoints use `"qwen3_5"` at the root and `"qwen3_5_text"` in
// `text_config`, while text-only checkpoints use `"qwen3_5_text"`. Both report
// `kQwen3_5ModelType` as the canonical `DecoderInfo::model_type`.
constexpr absl::string_view kQwen3_5ModelType = "qwen3_5";
constexpr absl::string_view kQwen3_5TextModelType = "qwen3_5_text";

// `Append()` decomposes arbitrary-length prompts into a small set of static
// power-of-4 prefill buckets (plus single-token decode steps for any
// remainder) rather than compiling a graph for every dynamic prompt length:
// both XNNPACK and ML Drift bake static tensor shapes, workgroup grids, and
// kernel specializations at compilation time, so pre-compiling fixed bucket
// passes during `Warmup()` avoids multi-hundred-millisecond recompilation
// latency and per-length intermediate buffer allocations on new prompt lengths.
// Gated DeltaNet passes run up to `kMaxRecurrentPrefillTokens` tokens on
// XNNPACK; the ML Drift kernels also run chunks of 128 to 1024 tokens, and a
// single 1024-token pass prefills long prompts much faster than 256-token ones.
constexpr int kCpuPrefillBuckets[] = {kMaxRecurrentPrefillTokens, 16};
constexpr int kGpuPrefillBuckets[] = {1024, 256, 64, 16};

absl::StatusOr<std::unique_ptr<common::TensorApiDecoder>> CreateQwen3_5Decoder(
    const common::DecoderOptions& decoder_options) {
  const common::DecoderOptions options = common::WithDefaultPrefillBuckets(
      decoder_options, decoder_options.hardware == common::DecoderHardware::kGpu
                           ? absl::MakeConstSpan(kGpuPrefillBuckets)
                           : absl::MakeConstSpan(kCpuPrefillBuckets));
  std::unique_ptr<RuntimeBackend> backend;
  switch (options.hardware) {
    case common::DecoderHardware::kCpu:
      backend =
          std::make_unique<common::XnnpackRuntimeBackend<Qwen3_5ModelTraits>>(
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
          common::MlDriftRuntimeBackend<Qwen3_5ModelTraits>::CheckAvailable(
              ml_drift_options));
      backend =
          std::make_unique<common::MlDriftRuntimeBackend<Qwen3_5ModelTraits>>(
              ml_drift_options);
      break;
    }
  }
  return common::CreateTraitsBasedDecoder<Qwen3_5RuntimeTraits>(
      kQwen3_5ModelType, options, std::move(backend));
}

}  // namespace

LITERT_TENSOR_REGISTER_DECODER(kQwen3_5ModelType, CreateQwen3_5Decoder);
LITERT_TENSOR_REGISTER_DECODER(kQwen3_5TextModelType, CreateQwen3_5Decoder);

}  // namespace litert::tensor::models::qwen3_5
