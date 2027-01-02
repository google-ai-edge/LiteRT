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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TEXT_DECODER_CLI_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TEXT_DECODER_CLI_H_

// Shared text-in / text-out CLI for a `TextDecoderRuntime<ModelTraits>`. With
// `--token_ids`, it takes and prints token IDs and loads no tokenizer.
//
// Owns the flags every model CLI needs (checkpoint location, prompt, decode
// length, quantization, benchmark protocol and the aliases of the shared
// LiteRT benchmark / audit harness) and the two flows:
//   * `--benchmark`: structured protocol, prints `[GENERATED TEXT]` (or the
//     generated token IDs), the summary, the JSONL `RunRecord` and the harness report;
//   * default: greedy/sampled generation with separate prefill / decode
//     timings.
//
// A model's `<model>_main.cc` supplies the backend factory (from the
// `--backend` flag value) and the optional `--synthetic` presets:
//
//   int main(int argc, char** argv) {
//     InitGoogle(argv[0], &argc, &argv, true);
//     return common::TextDecoderCliMain<Lfm2Runtime>(
//         MakeBackend, MakeSyntheticConfig);
//   }

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/sampler.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common {

// Flag values of the shared CLI, resolved (aliases applied) by
// `ReadTextDecoderCliFlags`.
struct TextDecoderCliFlags {
  std::string model_dir;
  std::string gguf_path;
  std::string synthetic;
  std::string prompt;
  bool raw = false;
  // Prompt as token IDs; when non-empty, replaces `prompt` and no tokenizer is
  // loaded.
  std::vector<int> token_ids;
  std::string backend;
  int num_threads = 8;
  std::string weight_cache_path;
  int prefill_tokens = 0;
  int prefill_chunk_size = 0;
  int max_new_tokens = 64;
  int max_seq_len = 256;
  bool ignore_eos = false;
  bool warmup = false;
  bool benchmark = false;
  int benchmark_runs = 1;
  bool benchmark_pair_sample = false;
  bool benchmark_pair_worker = false;
  std::string benchmark_json_output;
  std::string performance_report;
  bool benchmark_natural_prompt = false;
  bool low_memory = false;
  WeightQuantization weight_quantization = WeightQuantization::kNone;
  bool int8_head = false;
  bool fp16 = true;
  SamplingOptions sampling;

  RuntimeOptions ToRuntimeOptions() const {
    return RuntimeOptions{
        .model_dir = model_dir,
        .gguf_path = gguf_path,
        .max_seq_len = max_seq_len,
        .prefill_chunk_size = prefill_chunk_size,
        .release_prefill_pass_after_run = low_memory,
        .weight_quantization = weight_quantization,
        .quantize_tied_head = int8_head,
        .load_tokenizer = token_ids.empty(),
        .enable_performance_reporting = !performance_report.empty()};
  }
};

// Reads the ABSL flags declared in text_decoder_cli.cc, applying the harness
// aliases (`--benchmark_prefill_tokens`, `--max_tokens`, `--num_iterations`)
// and parsing `--weights`.
absl::StatusOr<TextDecoderCliFlags> ReadTextDecoderCliFlags();

// Type-erased view of a `TextDecoderRuntime<ModelTraits>` so the `--benchmark`
// and interactive CLI flows live in `text_decoder_cli.cc` rather than being
// instantiated in every model binary.
struct ErasedTextDecoderRuntime {
  int max_seq_len = 0;
  int vocab_size = 0;
  absl::FunctionRef<std::string(absl::string_view)> format_user_turn;
  absl::FunctionRef<bool(int)> is_end_of_turn;
  absl::FunctionRef<int()> position;
  absl::FunctionRef<absl::StatusOr<std::vector<int>>(absl::string_view)>
      tokenize;
  absl::FunctionRef<absl::StatusOr<std::string>(absl::Span<const int>)>
      detokenize;
  absl::FunctionRef<absl::StatusOr<std::vector<float>>(absl::Span<const int>)>
      prefill_last_logits;
  absl::FunctionRef<absl::StatusOr<int>(absl::Span<const int>)>
      prefill_next_token;
  absl::FunctionRef<absl::StatusOr<std::vector<float>>(int)> decode;
  absl::FunctionRef<absl::StatusOr<int>(int)> decode_next_token;
  absl::FunctionRef<absl::StatusOr<BenchmarkMetrics>(const BenchmarkOptions&)>
      benchmark;
  struct CompileTimes {
    double prefill_ms = 0;
    double decode_ms = 0;
  };
  absl::string_view backend_name;
  double initialization_ms;
  absl::FunctionRef<CompileTimes()> compile_times;
  absl::FunctionRef<std::vector<PassPerformanceReport>()> performance_passes;
  std::optional<absl::FunctionRef<HostRowIoStats()>> host_row_io;
  std::optional<absl::FunctionRef<void()>> reset_host_row_io;
};

absl::Status RunTextDecoderCliErased(const TextDecoderCliFlags& flags,
                                     const ErasedTextDecoderRuntime& runtime);

template <class Runtime>
using BackendFactory = absl::AnyInvocable<absl::StatusOr<
    std::unique_ptr<typename Runtime::Backend>>(const TextDecoderCliFlags&)>;
template <class Runtime>
using SyntheticConfigFactory =
    absl::AnyInvocable<absl::StatusOr<typename Runtime::Config>(
        absl::string_view preset)>;

// Runs the CLI flows. `make_backend` builds the backend for
// `flags.backend`; `make_synthetic_config` maps a `--synthetic` preset to a
// config (may be null when the model has no presets).
template <class Runtime>
absl::Status RunTextDecoderCli(
    BackendFactory<Runtime> make_backend,
    SyntheticConfigFactory<Runtime> make_synthetic_config) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const TextDecoderCliFlags flags,
                              ReadTextDecoderCliFlags());
  const bool reporting = !flags.performance_report.empty();
  const absl::Time start = reporting ? absl::Now() : absl::Time();
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::unique_ptr<typename Runtime::Backend> backend, make_backend(flags));
  const RuntimeOptions runtime_options = flags.ToRuntimeOptions();

  std::unique_ptr<Runtime> runtime;
  if (!flags.synthetic.empty()) {
    if (make_synthetic_config == nullptr) {
      return absl::InvalidArgumentError(
          "this model has no --synthetic presets");
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(typename Runtime::Config config,
                                make_synthetic_config(flags.synthetic));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        runtime,
        Runtime::CreateSynthetic(config, runtime_options, std::move(backend)));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        runtime, Runtime::Create(runtime_options, std::move(backend)));
  }

  auto format_user_turn = [](absl::string_view msg) {
    return Runtime::FormatUserTurn(msg);
  };
  auto is_end_of_turn = [](int tok) { return Runtime::IsEndOfTurn(tok); };
  auto position = [&]() { return runtime->position(); };
  auto tokenize = [&](absl::string_view text) {
    return runtime->Tokenize(text);
  };
  auto detokenize = [&](absl::Span<const int> tokens) {
    return runtime->Detokenize(tokens);
  };
  auto prefill_last_logits = [&](absl::Span<const int> tokens) {
    return runtime->Prefill(tokens, /*last_token_logits_only=*/true);
  };
  auto prefill_next_token = [&](absl::Span<const int> tokens) {
    return runtime->PrefillNextToken(tokens);
  };
  auto decode = [&](int tok) { return runtime->Decode(tok); };
  auto decode_next_token = [&](int tok) {
    return runtime->DecodeNextToken(tok);
  };
  auto benchmark = [&](const BenchmarkOptions& opts) {
    return runtime->Benchmark(opts);
  };

  auto compile_times = [&] {
    return ErasedTextDecoderRuntime::CompileTimes{
        absl::ToDoubleMilliseconds(runtime->last_prefill_compile_duration()),
        absl::ToDoubleMilliseconds(runtime->last_decode_compile_duration())};
  };
  auto performance_passes = [&] { return runtime->PerformancePasses(); };
  auto host_row_io = [&] { return runtime->host_row_io(); };
  auto reset_host_row_io = [&] { runtime->ResetHostRowIo(); };

  const ErasedTextDecoderRuntime erased{
      .max_seq_len = runtime->max_seq_len(),
      .vocab_size = runtime->layout().vocab_size,
      .format_user_turn = format_user_turn,
      .is_end_of_turn = is_end_of_turn,
      .position = position,
      .tokenize = tokenize,
      .detokenize = detokenize,
      .prefill_last_logits = prefill_last_logits,
      .prefill_next_token = prefill_next_token,
      .decode = decode,
      .decode_next_token = decode_next_token,
      .benchmark = benchmark,
      .backend_name = runtime->backend_name(),
      .initialization_ms =
          reporting ? absl::ToDoubleMilliseconds(absl::Now() - start) : 0,
      .compile_times = compile_times,
      .performance_passes = performance_passes,
      .host_row_io = host_row_io,
      .reset_host_row_io = reset_host_row_io,
  };
  return RunTextDecoderCliErased(flags, erased);
}

// `RunTextDecoderCli` as a process exit code (logs the error).
template <class Runtime>
int TextDecoderCliMain(BackendFactory<Runtime> make_backend,
                       SyntheticConfigFactory<Runtime> make_synthetic_config) {
  const absl::Status status = RunTextDecoderCli<Runtime>(
      std::move(make_backend), std::move(make_synthetic_config));
  if (!status.ok()) {
    ABSL_LOG(ERROR) << status;
    return 1;
  }
  return 0;
}

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TEXT_DECODER_CLI_H_
