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

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "xnnpack.h"  // from @XNNPACK
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "tensor/backends/xnnpack/arithmetic.h"
#include "tensor/examples/gemma3/util.h"
#include "tensor/examples/gemma4/gemma4_config.h"
#include "tensor/examples/gemma4/gemma4_runtime.h"
#include "tensor/examples/gemma4/xnnpack_weight_cache.h"
#include "tensor/examples/ops/transformer/transformer_ops_xnnpack.h"
#include "tensor/examples/utils/initialization.h"
#include "tensor/examples/utils/perfetto_session.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/runners/xnnpack/runner.h"
#include "tensor/utils/macros.h"
#include "perfetto/tracing/track_event.h"  // from @perfetto
#include "tflite/delegates/xnnpack/weight_cache.h"

ABSL_FLAG(std::string, weights, "",
          "Path to safetensor weights file or directory.");
ABSL_FLAG(std::optional<litert::tensor::examples::gemma4::ModelVariant>,
          variant, std::nullopt,
          "Model variant (e2b, e4b or 31b) whose preset config to use. By "
          "default, the config.json next to the weights is used, or the "
          "variant is deduced from the weights.");
ABSL_FLAG(std::string, tokenizer, "",
          "Path to the tokenizer: a SentencePiece tokenizer.model, a Hugging "
          "Face tokenizer.json or a directory holding one of them. Defaults to "
          "the tokenizer next to --weights.");
ABSL_FLAG(std::string, prompt, "Write a short poem about coding.",
          "Prompt to run.");
ABSL_FLAG(int, max_tokens, 100, "Maximum number of tokens to generate.");
ABSL_FLAG(bool, ignore_eos, false,
          "Keeps generating after stop tokens so that exactly --max_tokens "
          "tokens are generated (fixed-length benchmarks).");
ABSL_FLAG(int, num_threads, 4, "Number of threads for XNNPack.");
ABSL_FLAG(bool, verbose, false, "Verbose logging.");
ABSL_FLAG(float, temperature, 0.0f,
          "Sampling temperature. 0 picks the most likely token (greedy).");
ABSL_FLAG(int, top_k, 0,
          "Samples among the top_k most likely tokens (0: all of them).");
ABSL_FLAG(float, top_p, 1.0f,
          "Samples among the most likely tokens whose cumulative probability "
          "reaches top_p (1: all of them).");
ABSL_FLAG(float, min_p, 0.0f,
          "Samples tokens at least min_p times as likely as the most likely "
          "one (0: all of them).");
ABSL_FLAG(uint64_t, seed, 0, "Sampling seed (0: a fixed default seed).");
ABSL_FLAG(litert::tensor::examples::TokenPrinter::Kind, print,
          litert::tensor::examples::TokenPrinter::Kind::kTokens,
          "Output mode (tokens or progress).");
ABSL_FLAG(std::string, weight_cache,
          std::string(litert::tensor::examples::gemma4::kAutoWeightCache),
          "Path to XNNPack weight cache file, ':auto', ':memory' or empty to "
          "disable.");
ABSL_FLAG(std::string, perfetto_output, "",
          "Path to output Perfetto trace file.");
ABSL_FLAG(bool, instruction_tuned, true,
          "Wraps the prompt with turn instruction markers. This is only useful "
          "for instruction tuned models.");

namespace litert::tensor::examples::gemma4 {
namespace {

// Creates and prepares the prefill and decode runners.
//
// - `weight_cache`: if not null, the runners use it and it is built if needed.
absl::StatusOr<CompiledRunners<XnnpackRunner>> CompileRunners(
    BuiltGraphs& graphs, int num_threads,
    tflite::xnnpack::MMapWeightCacheProvider* weight_cache) {
  TRACE_EVENT(kTensorApiCategory, "CompileRunners");
  LRT_TENSOR_ASSIGN_OR_RETURN(
      XnnpackRunner runner,
      XnnpackRunner::Create(graphs.prefill_outputs.GetAllHandles()));
  LRT_TENSOR_RETURN_IF_ERROR(runner.SetNumThreads(num_threads));

  LRT_TENSOR_ASSIGN_OR_RETURN(
      XnnpackRunner decode_runner,
      XnnpackRunner::Create(graphs.decode_outputs.GetAllHandles()));
  LRT_TENSOR_RETURN_IF_ERROR(decode_runner.SetNumThreads(num_threads));

  bool building_cache = false;
  if (weight_cache != nullptr) {
    runner.SetWeightsCache(&weight_cache->GetCacheProvider());
    decode_runner.SetWeightsCache(&weight_cache->GetCacheProvider());

    if (weight_cache->CanStartBuildStep()) {
      ABSL_LOG(INFO) << "Building cache.";
      if (!weight_cache->StartBuildStep()) {
        return absl::InternalError(
            "Failed to start build step for XNNPack weight cache.");
      }
      building_cache = true;
    }
  }

  // Always prepare runtimes before returning so weight packing happens during
  // initialization rather than during the first prefill or decode call.
  const absl::Time start = absl::Now();
  LRT_TENSOR_RETURN_IF_ERROR(runner.PrepareRuntime());
  const absl::Time prefill_done = absl::Now();
  LRT_TENSOR_RETURN_IF_ERROR(decode_runner.PrepareRuntime());
  const absl::Time decode_done = absl::Now();
  ABSL_LOG(INFO) << "Prepared XNNPACK runtimes: prefill="
                 << (prefill_done - start)
                 << " decode=" << (decode_done - prefill_done);

  if (building_cache) {
    if (!weight_cache->StopBuildStep()) {
      return absl::InternalError(
          "Failed to stop build step for XNNPack weight cache.");
    }
    weight_cache->StopBuild();
  }

  return CompiledRunners<XnnpackRunner>{std::move(runner),
                                        std::move(decode_runner)};
}

absl::Status Run() {
  const std::string& perfetto_out = absl::GetFlag(FLAGS_perfetto_output);
  std::unique_ptr<PerfettoSession> perfetto_session;
  if (!perfetto_out.empty()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(perfetto_session,
                                PerfettoSession::Create(perfetto_out));
  }

  if (xnn_initialize(/*allocator=*/nullptr) != xnn_status_success) {
    return absl::InternalError("Failed to initialize XNNPACK");
  }

  const GenerateOptions options = {
      .weights_path = absl::GetFlag(FLAGS_weights),
      .variant = absl::GetFlag(FLAGS_variant),
      .tokenizer_path = absl::GetFlag(FLAGS_tokenizer),
      .prompt = absl::GetFlag(FLAGS_prompt),
      .max_tokens = absl::GetFlag(FLAGS_max_tokens),
      .ignore_eos = absl::GetFlag(FLAGS_ignore_eos),
      .instruction_tuned = absl::GetFlag(FLAGS_instruction_tuned),
      .sampling =
          {
              .temperature = absl::GetFlag(FLAGS_temperature),
              .top_k = absl::GetFlag(FLAGS_top_k),
              .top_p = absl::GetFlag(FLAGS_top_p),
              .min_p = absl::GetFlag(FLAGS_min_p),
              .seed = absl::GetFlag(FLAGS_seed),
          },
      .verbose = absl::GetFlag(FLAGS_verbose),
      .print = absl::GetFlag(FLAGS_print),
  };

  const std::string weight_cache_flag = absl::GetFlag(FLAGS_weight_cache);
  tflite::xnnpack::MMapWeightCacheProvider weight_cache_provider;
  // Keeps a failure before `CompileRunners` finishes the cache from leaving an
  // empty cache file that the next runs would load.
  const WeightCacheBuildGuard weight_cache_build_guard(weight_cache_provider);
  tflite::xnnpack::MMapWeightCacheProvider* weight_cache = nullptr;
  uint64_t checkpoint_fingerprint = 0;
  if (!weight_cache_flag.empty()) {
    TRACE_EVENT(kTensorApiCategory, "MapWeightCache");
    // Fingerprint the checkpoint before opening the cache so a missing
    // `--weights` path fails without creating an empty `.cache` file.
    LRT_TENSOR_ASSIGN_OR_RETURN(checkpoint_fingerprint,
                                CheckpointFingerprint(options.weights_path));
    LRT_TENSOR_RETURN_IF_ERROR(OpenWeightCache(
        weight_cache_flag, options.weights_path, weight_cache_provider));
    weight_cache = &weight_cache_provider;
  }

  const int num_threads = absl::GetFlag(FLAGS_num_threads);
  return Generate<XnnpackMixinTag, XnnpackRunner>(
      options,
      [&](LazyTensorMapping& weights) {
        weights.Register<XnnpackWeightCacheHooks>(weight_cache,
                                                  checkpoint_fingerprint);
      },
      [&](BuiltGraphs& graphs) {
        return CompileRunners(graphs, num_threads, weight_cache);
      });
}

}  // namespace
}  // namespace litert::tensor::examples::gemma4

int main(int argc, char** argv) {
  litert::tensor::Initialize("gemma4", argc, argv, true);

  absl::Status status = litert::tensor::examples::gemma4::Run();

  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Failed to run Gemma4 model: " << status;
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
