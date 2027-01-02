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
// --mobile_tasks scores the held-out E2B slice. Other flags use the shared CLI.

#include <fstream>
#include <ios>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/examples/utils/initialization.h"
#include "tensor/models/common/text_decoder_cli.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/xnnpack_runtime_backend.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_forward_pass.h"
#include "tensor/models/gemma4/gemma4_runtime.h"
#include "tensor/models/gemma4/mobile_quality.h"
#include "tensor/utils/macros.h"

// The CMake build has only the XNNPACK backend.
#if !defined(LITERT_TENSOR_XNNPACK_ONLY)
#include "tensor/models/common/ml_drift_runtime_backend.h"
#include "tensor/models/common/transformer_ops_ml_drift.h"  // IWYU pragma: keep
#include "tensor/models/common/ynnpack_runtime_backend.h"
#endif  // !defined(LITERT_TENSOR_XNNPACK_ONLY)

ABSL_FLAG(std::string, mobile_tasks, "",
          "Evaluate the 24-row TSV from prepare_mobile_tasks instead of "
          "generation. Requires a real E2B GGUF and matching tokenizer.");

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
#if !defined(LITERT_TENSOR_XNNPACK_ONLY)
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
#else
  return absl::InvalidArgumentError(absl::StrCat(
      "--backend ", flags.backend, " is not in this build; use xnnpack"));
#endif  // !defined(LITERT_TENSOR_XNNPACK_ONLY)
}

absl::Status RunMobileTasks(const std::string& path) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const common::TextDecoderCliFlags flags,
                              common::ReadTextDecoderCliFlags());
  if (flags.weight_quantization != common::WeightQuantization::kNone ||
      flags.int8_head || flags.low_memory ||
      !flags.benchmark_json_output.empty()) {
    return absl::InvalidArgumentError(
        "--mobile_tasks requires unmodified GGUF weights, standard memory "
        "mode and no benchmark output");
  }
  if (flags.benchmark || flags.raw || !flags.token_ids.empty() ||
      !flags.sampling.IsPureGreedy() ||
      flags.prefill_tokens != 0 || flags.warmup || !flags.synthetic.empty() ||
      flags.model_dir.empty() || flags.gguf_path.empty() ||
      !flags.performance_report.empty() || !flags.weight_cache_path.empty() ||
      flags.prefill_chunk_size != 0) {
    return absl::InvalidArgumentError(
        "Use --model_dir and --gguf_path only "
        "with a backend and --mobile_tasks");
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) return absl::InvalidArgumentError("Cannot read task file");
  RuntimeOptions options = flags.ToRuntimeOptions();
  options.enable_performance_reporting = true;
  LRT_TENSOR_ASSIGN_OR_RETURN(std::unique_ptr<RuntimeBackend> backend,
                              MakeBackend(flags));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::unique_ptr<Gemma4Runtime> runtime,
      Gemma4Runtime::Create(options, std::move(backend)));
  const Config& config = runtime->config();
  if (config.num_hidden_layers != 35 || config.hidden_size != 1536 ||
      config.vocab_size != 262144) {
    return absl::InvalidArgumentError("Expected a Gemma 4 E2B checkpoint");
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const std::string scores,
      ScoreMobileTasks(input, [&](absl::string_view prompt) {
        return PredictMobileAnswer(*runtime, prompt);
      }));
  std::string json = absl::StrCat("{\"correct\":\"", scores, "\",\"passes\":[");
  bool first = true;
  for (const auto& pass : runtime->PerformancePasses()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const std::string report, pass.ToJson());
    absl::StrAppend(&json, first ? "" : ",", report);
    first = false;
  }
  std::cout << json << "]}\n";
  return absl::OkStatus();
}

}  // namespace
}  // namespace litert::tensor::models::gemma4

int main(int argc, char** argv) {
  litert::tensor::Initialize(argv[0], argc, argv, /*remove_flags=*/true);
  const std::string tasks = absl::GetFlag(FLAGS_mobile_tasks);
  if (!tasks.empty()) {
    const absl::Status status =
        litert::tensor::models::gemma4::RunMobileTasks(tasks);
    if (!status.ok()) std::cerr << status << "\n";
    return status.ok() ? 0 : 1;
  }
  using litert::tensor::models::gemma4::Gemma4Runtime;
  return litert::tensor::models::common::TextDecoderCliMain<Gemma4Runtime>(
      litert::tensor::models::gemma4::MakeBackend,
      litert::tensor::models::gemma4::MakeSyntheticConfig);
}
