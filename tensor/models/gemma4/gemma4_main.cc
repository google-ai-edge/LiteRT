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

// Text-in / text-out CLI for the Gemma 4 family (`E2B`, `E4B`, `26B-A4B`,
// `31B`) on the Tensor API.
//
//   gemma4_main --model_dir=/path/to/gemma-4-E2B-it \
//       --prompt="What is the capital of France?" --backend=xnnpack
//
// All flags come from the shared CLI (models/common/text_decoder_cli.cc).

#include <memory>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/utils/initialization.h"
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/text_decoder_cli.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_runtime.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::gemma4 {
namespace {

absl::StatusOr<Config> MakeSyntheticConfig(absl::string_view preset) {
  if (preset == "tiny") {
    Config c;
    c.vocab_size = 64;
    c.hidden_size = 32;
    c.intermediate_size = 64;
    c.num_hidden_layers = 4;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.num_global_key_value_heads = 1;
    c.head_dim = 16;
    c.global_head_dim = 32;
    c.sliding_window = 16;
    c.num_kv_shared_layers = 2;
    c.vocab_size_per_layer_input = 64;
    c.hidden_size_per_layer_input = 16;
    c.use_double_wide_mlp = true;
    c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention,
                     LayerType::kLocalAttention, LayerType::kFullAttention};
    return c;
  }
  if (preset == "e2b_2layer") {
    Config c = Config::Gemma4_E2B();
    c.vocab_size = 256;
    c.vocab_size_per_layer_input = 256;
    c.num_hidden_layers = 2;
    c.num_kv_shared_layers = 0;
    c.layer_types = {LayerType::kLocalAttention, LayerType::kFullAttention};
    return c;
  }
  if (preset == "e2b") return Config::Gemma4_E2B();
  if (preset == "e4b") return Config::Gemma4_E4B();
  if (preset == "26b_a4b") return Config::Gemma4_26B_A4B();
  if (preset == "31b") return Config::Gemma4_31B();
  return absl::InvalidArgumentError(
      absl::StrCat("unknown --synthetic=", preset,
                   "; use tiny, e2b_2layer, e2b, e4b, 26b_a4b, or 31b"));
}

absl::StatusOr<std::unique_ptr<RuntimeBackend>> MakeBackend(
    const common::TextDecoderCliFlags& flags) {
  if (flags.backend == "xnnpack") {
    return std::make_unique<common::XnnpackRuntimeBackend<Gemma4ModelTraits>>(
        common::XnnpackBackendOptions{
            .num_threads = flags.num_threads,
            .weight_cache_path = flags.weight_cache_path});
  }
  if (flags.backend == "ynnpack") {
    return std::make_unique<common::YnnpackRuntimeBackend<Gemma4ModelTraits>>(
        common::YnnpackBackendOptions{.num_threads = flags.num_threads});
  }
  if (flags.backend == "ml_drift" || flags.backend == "ml_drift_fp16") {
    LRT_TENSOR_RETURN_IF_ERROR(
        common::MlDriftRuntimeBackend<Gemma4ModelTraits>::CheckAvailable());
    const bool use_fp16 = flags.backend == "ml_drift_fp16" ? true : flags.fp16;
    return std::make_unique<common::MlDriftRuntimeBackend<Gemma4ModelTraits>>(
        common::MlDriftBackendOptions{
            .use_fp16 = use_fp16,
            .weight_cache_path = flags.weight_cache_path});
  }
  return absl::InvalidArgumentError(
      absl::StrCat("unknown --backend ", flags.backend,
                   "; use xnnpack, ynnpack, ml_drift, or ml_drift_fp16"));
}

}  // namespace
}  // namespace litert::tensor::models::gemma4

int main(int argc, char** argv) {
  litert::tensor::Initialize(argv[0], argc, argv, /*remove_flags=*/true);
  using litert::tensor::models::gemma4::Gemma4Runtime;
  return litert::tensor::models::common::TextDecoderCliMain<Gemma4Runtime>(
      litert::tensor::models::gemma4::MakeBackend,
      litert::tensor::models::gemma4::MakeSyntheticConfig);
}
