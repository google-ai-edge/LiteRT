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

// Text-in / text-out CLI for LFM2 / LFM2.5 on the Tensor API.
//
//   lfm2_main --model_dir=/path/to/LFM2.5-1.2B-Instruct \
//       --prompt="What is the capital of France?" --backend=xnnpack
//
// All flags come from the shared CLI (models/common/text_decoder_cli.cc).

#include <memory>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/utils/initialization.h"
#include "tensor/models/common/text_decoder_cli.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/lfm2/lfm2_config.h"
#include "tensor/models/lfm2/lfm2_forward_pass.h"
#include "tensor/models/lfm2/lfm2_runtime.h"
#include "tensor/utils/macros.h"

// The CMake build has only the XNNPACK backend.
#if !defined(LITERT_TENSOR_XNNPACK_ONLY)
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/models/lfm2/lfm2_ops_ml_drift.h"
#endif  // !defined(LITERT_TENSOR_XNNPACK_ONLY)

namespace litert::tensor::models::lfm2 {
namespace {

absl::StatusOr<Config> MakeSyntheticConfig(absl::string_view preset) {
  if (preset == "tiny") {
    Config c;
    c.vocab_size = 64;
    c.hidden_size = 32;
    c.intermediate_size = 96;  // FfnDim() = 256-rounded(64) -> set multiple_of
    c.block_multiple_of = 32;
    c.num_hidden_layers = 2;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.layer_types = {LayerType::kConv, LayerType::kFullAttention};
    return c;
  }
  if (preset == "real_2layer") {
    Config c = Config::Lfm2_5_1_2B();
    c.vocab_size = 256;
    c.num_hidden_layers = 2;
    c.layer_types = {LayerType::kConv, LayerType::kFullAttention};
    return c;
  }
  if (preset == "1_2b") return Config::Lfm2_5_1_2B();
  return absl::InvalidArgumentError(absl::StrCat(
      "unknown --synthetic=", preset, "; use tiny, real_2layer, or 1_2b"));
}

absl::StatusOr<std::unique_ptr<RuntimeBackend>> MakeBackend(
    const common::TextDecoderCliFlags& flags) {
  if (flags.backend == "xnnpack") {
    return std::make_unique<common::XnnpackRuntimeBackend<Lfm2ModelTraits>>(
        common::XnnpackBackendOptions{
            .num_threads = flags.num_threads,
            .weight_cache_path = flags.weight_cache_path,
            .low_memory = flags.low_memory});
  }
#if !defined(LITERT_TENSOR_XNNPACK_ONLY)
  if (flags.backend == "ynnpack") {
    return std::make_unique<common::YnnpackRuntimeBackend<Lfm2ModelTraits>>(
        common::YnnpackBackendOptions{.num_threads = flags.num_threads});
  }
  if (flags.backend == "ml_drift" || flags.backend == "ml_drift_fp16") {
    LRT_TENSOR_RETURN_IF_ERROR(
        common::MlDriftRuntimeBackend<Lfm2ModelTraits>::CheckAvailable());
    const bool use_fp16 = flags.backend == "ml_drift_fp16" ? true : flags.fp16;
    return std::make_unique<common::MlDriftRuntimeBackend<Lfm2ModelTraits>>(
        common::MlDriftBackendOptions{
            .use_fp16 = use_fp16,
            .weight_cache_path = flags.weight_cache_path});
  }
  return absl::InvalidArgumentError(
      absl::StrCat("unknown --backend ", flags.backend,
                   "; use xnnpack, ynnpack, ml_drift, or ml_drift_fp16"));
#else
  return absl::InvalidArgumentError(absl::StrCat(
      "--backend ", flags.backend, " is not in this build; use xnnpack"));
#endif  // !defined(LITERT_TENSOR_XNNPACK_ONLY)
}

}  // namespace
}  // namespace litert::tensor::models::lfm2

int main(int argc, char** argv) {
  litert::tensor::Initialize(argv[0], argc, argv, /*remove_flags=*/true);
  using litert::tensor::models::lfm2::Lfm2Runtime;
  return litert::tensor::models::common::TextDecoderCliMain<Lfm2Runtime>(
      litert::tensor::models::lfm2::MakeBackend,
      litert::tensor::models::lfm2::MakeSyntheticConfig);
}
