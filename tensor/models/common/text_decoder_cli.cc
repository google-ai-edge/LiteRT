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

#include "tensor/models/common/text_decoder_cli.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <ios>
#include <iostream>
#include <string>
#include <system_error>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/sampler.h"
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/utils/macros.h"

ABSL_FLAG(std::string, model_dir, "",
          "Directory with config.json, tokenizer.json and the safetensors (or "
          "a .gguf checkpoint).");
ABSL_FLAG(std::string, gguf_path, "",
          "Optional path to a .gguf checkpoint file (config.json and "
          "tokenizer.json are still loaded from --model_dir).");
ABSL_FLAG(std::string, synthetic, "",
          "If non-empty, run with deterministic synthetic weights for the "
          "named preset instead of loading --model_dir (presets are "
          "model-specific, e.g. 'tiny', 'real_2layer').");
ABSL_FLAG(std::string, prompt, "What is the capital of France?",
          "User message; wrapped in the chat template unless --raw.");
ABSL_FLAG(bool, raw, false, "Feed --prompt as-is, without the chat template.");
ABSL_FLAG(std::vector<std::string>, token_ids, {},
          "Comma-separated prompt token IDs, used instead of --prompt and "
          "without the chat template. Loads no tokenizer, so it also works in "
          "builds without one; the output is token IDs only. --benchmark "
          "repeats or truncates the IDs to --prefill_tokens unless "
          "--benchmark_natural_prompt is set. An empty value means unset.");
ABSL_FLAG(std::string, backend, "xnnpack",
          "Execution backend (model-specific set, e.g. xnnpack, ynnpack, "
          "ml_drift).");
ABSL_FLAG(int, num_threads, 8, "CPU backend threads (XNNPACK / YNNPACK).");
ABSL_FLAG(std::string, weight_cache_path, "",
          "Optional file path to load/save packed XNNPACK / ML Drift weights "
          "across runs.");
ABSL_FLAG(int, prefill_tokens, 0,
          "If > 0, pad/repeat the tokenized prompt to this exact length for "
          "benchmarking and run all --max_new_tokens decode steps.");
ABSL_FLAG(int, prefill_chunk_size, 0,
          "If > 0, prefill prompts in fixed static-shape chunks of this length "
          "(0 = single-pass prefill at exact prompt length).");
ABSL_FLAG(int, max_new_tokens, 64, "Maximum number of generated tokens.");
ABSL_FLAG(int, max_seq_len, 256, "KV cache capacity (prompt + generation).");
ABSL_FLAG(bool, ignore_eos, false,
          "Continue decoding up to --max_new_tokens even after an EOS token.");
ABSL_FLAG(float, temperature, 0.0f,
          "Sampling temperature (<= 0.0f = deterministic greedy argmax).");
ABSL_FLAG(int, top_k, 0,
          "Top-K sampling candidate count (<= 0 = disabled, 1 = greedy).");
ABSL_FLAG(float, top_p, 1.0f,
          "Nucleus (Top-P) cumulative probability threshold "
          "(1.0f = disabled).");
ABSL_FLAG(float, min_p, 0.0f,
          "Min-P relative probability threshold (0.0f = disabled).");
ABSL_FLAG(float, repetition_penalty, 1.0f,
          "Multiplicative repetition penalty over prior tokens (1.0f = "
          "disabled).");
ABSL_FLAG(uint64_t, seed, 0,
          "Deterministic PRNG seed for non-greedy sampling (0 = default).");
ABSL_FLAG(bool, warmup, false,
          "Compile and run a warmup prefill + decode step before timing so "
          "that reported prefill/decode speeds exclude graph compilation.");
ABSL_FLAG(bool, benchmark, false,
          "Run the structured performance benchmark protocol (defaults to "
          "prefill_tokens=64, decode_steps=--max_new_tokens) and emit a "
          "summary plus a JSONL RunRecord and the harness report.");
ABSL_FLAG(int, benchmark_runs, 1,
          "Number of timed benchmark runs when --benchmark is set.");
ABSL_FLAG(bool, benchmark_pair_sample, false,
          "For the paired harness only: replace normal benchmark stdout with "
          "prompt and generated token IDs. Pipe privately; do not log.");
ABSL_FLAG(bool, benchmark_pair_worker, false,
          "For the paired harness only: compile and warm up once, write "
          "--performance_report, print {\"ready\":true}, then run one timed "
          "benchmark per 'run' line on stdin until 'quit' or EOF.");
ABSL_FLAG(std::string, benchmark_json_output, "",
          "Optional file path to append the JSONL RunRecord when --benchmark "
          "is set.");
ABSL_FLAG(
    std::string, performance_report, "",
    "Optional new file for one JSON performance report (must not exist). "
    "Works with generation and --benchmark; excludes text and token IDs.");
// Aliases used by the shared LiteRT benchmark / audit harness
// (third_party/odml/litert/agent/scripts); when > 0 they override
// --prefill_tokens, --max_new_tokens and --benchmark_runs respectively.
ABSL_FLAG(int, benchmark_prefill_tokens, 0,
          "Harness alias of --prefill_tokens for --benchmark runs.");
ABSL_FLAG(int, max_tokens, 0, "Harness alias of --max_new_tokens.");
ABSL_FLAG(int, num_iterations, 0, "Harness alias of --benchmark_runs.");
ABSL_FLAG(bool, benchmark_natural_prompt, false,
          "In --benchmark mode, prefill the tokenized --prompt at its natural "
          "length instead of padding / repeating it to --prefill_tokens (used "
          "by the harness quality stage).");
ABSL_FLAG(bool, low_memory, false,
          "Free the prefill graph after the prefill so that only one compiled "
          "graph holds packed weights at a time (for devices).");
ABSL_FLAG(std::string, weights, "none",
          "Load-time weight quantization of Linear projections: none (or fp32, "
          "keep checkpoint precision), int8 (or int8_channel, per-channel INT8 "
          "+ INT8 head), q4_0 (block-32 INT4 + INT8 head), int4 (or "
          "int4_channel/qc4, per-channel INT4), mixed_q2_q4 (or q2_q4, mixed "
          "block-32/per-channel INT2/INT4/INT8), or mixed_q2_channel_q4 (or "
          "q2c_q4). Passing a quantized scheme on an already-quantized "
          "checkpoint (such as GGUF) may perform lossy load-time RTN "
          "re-quantization.");
ABSL_FLAG(bool, int8_head, false,
          "Serve the tied lm_head from a per-row INT8 copy of the embedding "
          "table (implied when --weights=int8 or q4_0).");
ABSL_FLAG(bool, fp16, true,
          "When --backend=ml_drift, use FP16 activations and state tensors "
          "with FP32 accumulation (CalculationsPrecision::kF32F16).");

namespace litert::tensor::models::common {

absl::StatusOr<TextDecoderCliFlags> ReadTextDecoderCliFlags() {
  TextDecoderCliFlags f;
  f.model_dir = absl::GetFlag(FLAGS_model_dir);
  f.gguf_path = absl::GetFlag(FLAGS_gguf_path);
  f.synthetic = absl::GetFlag(FLAGS_synthetic);
  f.prompt = absl::GetFlag(FLAGS_prompt);
  f.raw = absl::GetFlag(FLAGS_raw);
  for (const std::string& piece : absl::GetFlag(FLAGS_token_ids)) {
    int token = 0;
    if (!absl::SimpleAtoi(piece, &token) || token < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "--token_ids: '", piece, "' is not a non-negative integer"));
    }
    f.token_ids.push_back(token);
  }
  f.backend = absl::GetFlag(FLAGS_backend);
  f.num_threads = absl::GetFlag(FLAGS_num_threads);
  f.weight_cache_path = absl::GetFlag(FLAGS_weight_cache_path);
  f.prefill_tokens = absl::GetFlag(FLAGS_benchmark_prefill_tokens) > 0
                         ? absl::GetFlag(FLAGS_benchmark_prefill_tokens)
                         : absl::GetFlag(FLAGS_prefill_tokens);
  f.prefill_chunk_size = absl::GetFlag(FLAGS_prefill_chunk_size);
  f.max_new_tokens = absl::GetFlag(FLAGS_max_tokens) > 0
                         ? absl::GetFlag(FLAGS_max_tokens)
                         : absl::GetFlag(FLAGS_max_new_tokens);
  f.max_seq_len = absl::GetFlag(FLAGS_max_seq_len);
  f.ignore_eos = absl::GetFlag(FLAGS_ignore_eos);
  f.sampling.temperature = absl::GetFlag(FLAGS_temperature);
  f.sampling.top_k = absl::GetFlag(FLAGS_top_k);
  f.sampling.top_p = absl::GetFlag(FLAGS_top_p);
  f.sampling.min_p = absl::GetFlag(FLAGS_min_p);
  f.sampling.repetition_penalty = absl::GetFlag(FLAGS_repetition_penalty);
  f.sampling.seed = absl::GetFlag(FLAGS_seed);
  LRT_TENSOR_RETURN_IF_ERROR(f.sampling.Validate());
  f.warmup = absl::GetFlag(FLAGS_warmup);
  f.benchmark = absl::GetFlag(FLAGS_benchmark);
  f.benchmark_runs = absl::GetFlag(FLAGS_num_iterations) > 0
                         ? absl::GetFlag(FLAGS_num_iterations)
                         : absl::GetFlag(FLAGS_benchmark_runs);
  f.benchmark_json_output = absl::GetFlag(FLAGS_benchmark_json_output);
  f.performance_report = absl::GetFlag(FLAGS_performance_report);
  f.benchmark_pair_sample = absl::GetFlag(FLAGS_benchmark_pair_sample);
  f.benchmark_pair_worker = absl::GetFlag(FLAGS_benchmark_pair_worker);
  if (f.benchmark_pair_sample &&
      (!f.benchmark || f.benchmark_runs != 1 || f.performance_report.empty() ||
       !f.benchmark_json_output.empty())) {
    return absl::InvalidArgumentError(
        "--benchmark_pair_sample requires --benchmark, one timed run, "
        "--performance_report and no --benchmark_json_output");
  }
  f.low_memory = absl::GetFlag(FLAGS_low_memory);
  if (f.benchmark_pair_worker && (!f.benchmark_pair_sample || f.low_memory)) {
    return absl::InvalidArgumentError(
        "--benchmark_pair_worker requires --benchmark_pair_sample and no "
        "--low_memory");
  }
  if (!f.performance_report.empty() &&
      (absl::StrContains(f.performance_report, '\0') ||
       f.performance_report == f.benchmark_json_output ||
       f.performance_report == f.weight_cache_path ||
       f.performance_report == f.gguf_path ||
       f.performance_report == f.model_dir)) {
    return absl::InvalidArgumentError(
        "--performance_report needs a distinct output path");
  }
  if (!f.performance_report.empty()) {
    std::error_code ec;
    const auto status =
        std::filesystem::symlink_status(f.performance_report, ec);
    if (!ec && status.type() != std::filesystem::file_type::not_found) {
      return absl::AlreadyExistsError(
          "--performance_report path already exists");
    }
  }
  f.benchmark_natural_prompt = absl::GetFlag(FLAGS_benchmark_natural_prompt);
  f.int8_head = absl::GetFlag(FLAGS_int8_head);
  f.fp16 = absl::GetFlag(FLAGS_fp16);
  const std::string scheme = absl::GetFlag(FLAGS_weights);
  if (scheme == "none" || scheme == "fp32") {
    f.weight_quantization = WeightQuantization::kNone;
  } else if (scheme == "int8" || scheme == "int8_channel") {
    f.weight_quantization = WeightQuantization::kInt8Channel;
  } else if (scheme == "q4_0") {
    f.weight_quantization = WeightQuantization::kQ4_0;
  } else if (scheme == "int4" || scheme == "int4_channel" || scheme == "qc4") {
    f.weight_quantization = WeightQuantization::kInt4Channel;
  } else if (scheme == "mixed_q2_q4" || scheme == "q2_q4") {
    f.weight_quantization = WeightQuantization::kMixedQ2Q4Channel;
  } else if (scheme == "mixed_q2_channel_q4" || scheme == "q2c_q4" ||
             scheme == "mixed_q2c_q4") {
    f.weight_quantization = WeightQuantization::kMixedQ2ChannelQ4;
  } else {
    return absl::InvalidArgumentError(absl::StrCat(
        "unknown --weights ", scheme,
        "; use none (or fp32), int8 (or int8_channel), q4_0, int4 (or "
        "int4_channel/qc4), mixed_q2_q4 (or q2_q4), or mixed_q2_channel_q4 "
        "(or q2c_q4)"));
  }
  return f;
}

namespace {

struct RunTimings {
  bool warmup;
  int num_runs;
  int prefill_tokens;
  int decode_steps;
  ErasedTextDecoderRuntime::CompileTimes compile;
  double prefill_ms;
  double decode_ms_per_token;
  int64_t peak_rss_bytes;
};

// A standalone, content-free report. Never splice user-provided flags, the
// generated tokens, or the legacy harness record into the document.
absl::Status WritePerformanceReport(const TextDecoderCliFlags& flags,
                                    const ErasedTextDecoderRuntime& runtime,
                                    const RunTimings& t) {
  const auto number = [](double v) -> std::string {
    return v > 0 && std::isfinite(v) ? absl::StrCat(v) : "null";
  };
  const absl::string_view backend = runtime.backend_name;
  const bool known = backend == "xnnpack" || backend == "ynnpack" ||
                     backend == "ml_drift" || backend == "ml_drift_webgpu";
  std::string json = absl::StrCat(
      R"({"schema_version":1,"backend":)",
      known ? absl::StrCat("\"", backend, "\"") : "null", ",\"mode\":\"",
      flags.benchmark ? "benchmark" : "generation", "\",\"warmup\":",
      t.warmup ? "true" : "false", ",\"timing_scope\":\"",
      flags.benchmark ? "execution_median" : "wall_time_decode_mean",
      "\",\"num_runs\":", t.num_runs, R"(,"max_seq_len":)", runtime.max_seq_len,
      R"(,"prefill_tokens":)", t.prefill_tokens, R"(,"decode_steps":)",
      t.decode_steps, R"(,"initialization_ms":)",
      number(runtime.initialization_ms), R"(,"prefill_compile_ms":)",
      number(t.compile.prefill_ms), R"(,"decode_compile_ms":)",
      number(t.compile.decode_ms), R"(,"prefill_ms":)", number(t.prefill_ms),
      R"(,"ttft_ms":)", number(t.prefill_ms), R"(,"prefill_tok_per_s":)",
      number(t.prefill_ms > 0 ? 1000.0 * t.prefill_tokens / t.prefill_ms : 0),
      R"(,"decode_ms_per_token":)", number(t.decode_ms_per_token),
      R"(,"decode_tok_per_s":)",
      number(t.decode_ms_per_token > 0 ? 1000.0 / t.decode_ms_per_token : 0),
      R"(,"peak_rss_bytes":)",
      t.peak_rss_bytes > 0 ? absl::StrCat(t.peak_rss_bytes) : "null",
      R"(,"host_row_io":)",
      runtime.host_row_io.has_value() ? (*runtime.host_row_io)().ToJson()
                                      : "null",
      R"(,"passes":[)");
  bool first = true;
  for (const auto& pass : runtime.performance_passes()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const std::string snapshot, pass.ToJson());
    absl::StrAppend(&json, first ? "" : ",", snapshot);
    first = false;
  }
  absl::StrAppend(&json, "]}\n");
  // Exclusive creation also protects checkpoint and cache files when the
  // caller refers to them through an alias rather than the original path.
  std::FILE* out = std::fopen(flags.performance_report.c_str(), "wbx");
  if (out == nullptr) {
    return absl::ErrnoToStatus(errno, "Failed to create --performance_report");
  }
  const auto written = std::fwrite(json.data(), 1, json.size(), out);
  int err = written != json.size() ? errno : 0;
  if (std::fclose(out) != 0 && err == 0) err = errno;
  if (written != json.size() || err != 0) {
    std::remove(flags.performance_report.c_str());
    return err != 0
               ? absl::ErrnoToStatus(err, "Failed to write --performance_report")
               : absl::DataLossError("Failed to write --performance_report");
  }
  return absl::OkStatus();
}

absl::Status RunBenchmarkPairWorker(const TextDecoderCliFlags& flags,
                                    const ErasedTextDecoderRuntime& runtime,
                                    BenchmarkOptions options) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const std::vector<int> prompt,
      runtime_internal::ValidateAndBuildBenchmarkPrompt(
          options, runtime.max_seq_len, runtime.vocab_size));
  options.prompt_tokens = prompt;
  BenchmarkOptions init_opts = options;
  init_opts.warmup = true;
  init_opts.num_runs = 1;
  LRT_TENSOR_ASSIGN_OR_RETURN(BenchmarkMetrics init_metrics,
                              runtime.benchmark(init_opts));
  LRT_TENSOR_RETURN_IF_ERROR(WritePerformanceReport(
      flags, runtime,
      {.warmup = true,
       .num_runs = init_metrics.num_runs,
       .prefill_tokens = init_metrics.prefill_tokens,
       .decode_steps = init_metrics.decode_steps,
       .compile = {init_metrics.prefill_compile_ms,
                   init_metrics.decode_compile_ms},
       .prefill_ms = init_metrics.prefill_median_ms,
       .decode_ms_per_token = init_metrics.decode_median_ms_per_tok,
       .peak_rss_bytes = init_metrics.peak_rss_bytes}));
  std::cout << R"({"ready":true})" << '\n' << std::flush;
  const auto number = [](double v) -> std::string {
    return v > 0 && std::isfinite(v) ? absl::StrCat(v) : "null";
  };
  BenchmarkOptions run_opts = options;
  run_opts.warmup = false;
  run_opts.num_runs = 1;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "quit" || line.empty()) break;
    if (line != "run") {
      return absl::InvalidArgumentError(
          "unknown --benchmark_pair_worker command; expected run or quit");
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(BenchmarkMetrics m,
                                runtime.benchmark(run_opts));
    std::cout << R"({"vocab_size":)" << runtime.vocab_size
              << R"(,"weights_mode":")" << m.weights_mode << "\""
              << R"(,"prefill_compiled_decode":)"
              << (init_metrics.prefill_compiled_decode ? "true" : "false")
              << R"(,"prefill_tok_per_s":)"
              << number(m.prefill_median_ms > 0
                            ? 1000.0 * m.prefill_tokens / m.prefill_median_ms
                            : 0)
              << R"(,"decode_tok_per_s":)"
              << number(m.decode_median_ms_per_tok > 0
                            ? 1000.0 / m.decode_median_ms_per_tok
                            : 0)
              << R"(,"peak_rss_bytes":)"
              << (m.peak_rss_bytes > 0 ? absl::StrCat(m.peak_rss_bytes)
                                       : "null")
              << R"(,"input":[)" << absl::StrJoin(prompt, ",")
              << R"(],"output":[)" << absl::StrJoin(m.generated_tokens, ",")
              << "]}\n"
              << std::flush;
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status RunTextDecoderCliErased(const TextDecoderCliFlags& flags,
                                     const ErasedTextDecoderRuntime& runtime) {
  const bool reporting = !flags.performance_report.empty();
  auto prompt_text = [&] {
    return flags.raw ? flags.prompt : runtime.format_user_turn(flags.prompt);
  };
  const bool use_token_ids = !flags.token_ids.empty();
  for (int token : flags.token_ids) {
    if (token < 0 || token >= runtime.vocab_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("--token_ids: ", token, " is outside the vocabulary of ",
                       runtime.vocab_size, " tokens"));
    }
  }

  if (flags.benchmark) {
    std::vector<int> prompt_tokens = flags.token_ids;
    if (!use_token_ids && flags.synthetic.empty()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(prompt_tokens,
                                  runtime.tokenize(prompt_text()));
    }
    const int prefill_tokens =
        flags.prefill_tokens > 0 ? flags.prefill_tokens : 64;
    const int effective_prefill =
        (flags.benchmark_natural_prompt && !prompt_tokens.empty())
            ? static_cast<int>(prompt_tokens.size())
            : prefill_tokens;
    BenchmarkOptions options{.prefill_tokens = effective_prefill,
                             .decode_steps = flags.max_new_tokens,
                             .num_runs = flags.benchmark_runs,
                             .warmup = flags.warmup || !flags.low_memory,
                             .prompt_tokens = std::move(prompt_tokens)};
    if (flags.benchmark_pair_worker) {
      return RunBenchmarkPairWorker(flags, runtime, std::move(options));
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(BenchmarkMetrics metrics,
                                runtime.benchmark(options));
    std::vector<int> pair_prompt;
    if (flags.benchmark_pair_sample) {
      // Reconstruct the exact padded prompt outside the timed region. IDs
      // travel only over the harness pipe, never in either metrics format.
      LRT_TENSOR_ASSIGN_OR_RETURN(
          pair_prompt, runtime_internal::ValidateAndBuildBenchmarkPrompt(
                           options, runtime.max_seq_len, runtime.vocab_size));
    }
    if (reporting) {
      LRT_TENSOR_RETURN_IF_ERROR(WritePerformanceReport(
          flags, runtime,
          {.warmup = flags.warmup || !flags.low_memory,
           .num_runs = metrics.num_runs,
           .prefill_tokens = metrics.prefill_tokens,
           .decode_steps = metrics.decode_steps,
           .compile = {metrics.prefill_compile_ms, metrics.decode_compile_ms},
           .prefill_ms = metrics.prefill_median_ms,
           .decode_ms_per_token = metrics.decode_median_ms_per_tok,
           .peak_rss_bytes = metrics.peak_rss_bytes}));
    }
    if (flags.benchmark_pair_sample) {
      std::cout << R"({"vocab_size":)" << runtime.vocab_size
                << R"(,"weights_mode":")" << metrics.weights_mode << "\""
                << R"(,"prefill_compiled_decode":)"
                << (metrics.prefill_compiled_decode ? "true" : "false")
                << R"(,"input":[)" << absl::StrJoin(pair_prompt, ",")
                << R"(],"output":[)"
                << absl::StrJoin(metrics.generated_tokens, ",") << "]}\n";
    } else if (use_token_ids) {
      std::cout << "Generated (" << metrics.generated_tokens.size()
                << " tokens): " << absl::StrJoin(metrics.generated_tokens, " ")
                << "\n";
    } else if (!metrics.generated_tokens.empty()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const std::string generated,
                                  runtime.detokenize(metrics.generated_tokens));
      std::cout << "[GENERATED TEXT]\n" << generated << "\n";
    }
    if (!flags.benchmark_pair_sample) {
      std::cout << metrics.ToSummaryString() << "\n"
                << "BENCHMARK_JSONL: " << metrics.ToJsonLine() << "\n"
                << metrics.ToHarnessReport() << "\n";
      ABSL_LOG(INFO) << "BENCHMARK_JSONL: " << metrics.ToJsonLine();
    }
    if (!flags.benchmark_json_output.empty()) {
      std::ofstream out(flags.benchmark_json_output, std::ios::app);
      if (!out) {
        return absl::PermissionDeniedError(
            absl::StrCat("Failed to open --benchmark_json_output=",
                         flags.benchmark_json_output));
      }
      out << metrics.ToJsonLine() << "\n";
    }
    return absl::OkStatus();
  }

  const std::string text = use_token_ids ? "(--token_ids)" : prompt_text();
  std::vector<int> prompt = flags.token_ids;
  if (!use_token_ids) {
    LRT_TENSOR_ASSIGN_OR_RETURN(prompt, runtime.tokenize(text));
  }
  if (flags.prefill_tokens > 0) {
    if (prompt.empty()) prompt.push_back(1);
    std::vector<int> padded(flags.prefill_tokens);
    for (int i = 0; i < flags.prefill_tokens; ++i) {
      padded[i] = prompt[i % prompt.size()];
    }
    prompt = std::move(padded);
  }
  std::cout << "Prompt (" << prompt.size() << " tokens): " << text << "\n"
            << "Token ids: " << absl::StrJoin(prompt, " ") << "\n";

  ErasedTextDecoderRuntime::CompileTimes compile;
  const bool warmup = flags.warmup && !flags.low_memory;
  if (warmup) {
    const absl::Time warmup_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(int warmup_tok,
                                runtime.prefill_next_token(prompt));
    if (reporting) compile = runtime.compile_times();
    if (runtime.position() < runtime.max_seq_len) {
      LRT_TENSOR_ASSIGN_OR_RETURN(warmup_tok,
                                  runtime.decode_next_token(warmup_tok));
      (void)warmup_tok;
      if (reporting && compile.decode_ms == 0) {
        compile.decode_ms = runtime.compile_times().decode_ms;
      }
    }
    std::cout << "Warmup (compile + 1 prefill + 1 decode): "
              << absl::Now() - warmup_start << "\n";
  }

  LRT_TENSOR_RETURN_IF_ERROR(flags.sampling.Validate());
  Sampler sampler(flags.sampling);
  std::vector<int> history(prompt.begin(), prompt.end());

  if (reporting && runtime.reset_host_row_io.has_value()) {
    (*runtime.reset_host_row_io)();
  }
  const absl::Time prefill_start = absl::Now();
  int token = 0;
  if (flags.sampling.IsPureGreedy()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(token, runtime.prefill_next_token(prompt));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> prefill_logits,
                                runtime.prefill_last_logits(prompt));
    token = sampler.Sample(
        absl::MakeConstSpan(prefill_logits).last(runtime.vocab_size), history);
  }
  const absl::Duration prefill_time = absl::Now() - prefill_start;
  if (reporting && !warmup) compile = runtime.compile_times();

  std::vector<int> generated;
  absl::Duration decode_time;
  absl::Duration step0_time;
  const bool ignore_eos = flags.ignore_eos || flags.prefill_tokens > 0;
  int step = 0;
  while (true) {
    generated.push_back(token);
    history.push_back(token);
    if ((!ignore_eos && runtime.is_end_of_turn(token)) ||
        static_cast<int>(generated.size()) >= flags.max_new_tokens ||
        runtime.position() >= runtime.max_seq_len) {
      break;
    }
    const absl::Time step_start = absl::Now();
    if (flags.sampling.IsPureGreedy()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(token, runtime.decode_next_token(token));
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> decode_logits,
                                  runtime.decode(token));
      token = sampler.Sample(decode_logits, history);
    }
    const absl::Duration step_dur = absl::Now() - step_start;
    decode_time += step_dur;
    if (step == 0) {
      step0_time = step_dur;
      if (reporting && compile.decode_ms == 0) {
        compile.decode_ms = runtime.compile_times().decode_ms;
      }
    }
    ++step;
  }
  std::string answer;
  if (!use_token_ids) {
    LRT_TENSOR_ASSIGN_OR_RETURN(answer, runtime.detokenize(generated));
  }

  const double prefill_s = absl::ToDoubleSeconds(prefill_time);
  const double prefill_tps = prefill_s > 0.0 ? prompt.size() / prefill_s : 0.0;
  std::cout << "Generated (" << generated.size()
            << " tokens): " << absl::StrJoin(generated, " ") << "\n";
  if (!use_token_ids) {
    std::cout << "---\n" << answer << "\n---\n";
  }
  std::cout << "Prefill: " << prompt.size() << " tokens in " << prefill_time
            << " (" << prefill_tps << " tok/s, "
            << absl::ToDoubleMilliseconds(prefill_time) / prompt.size()
            << " ms/token" << (warmup ? ", warm" : ", includes first compile")
            << ")\n";
  if (generated.size() > 1) {
    const int steps = static_cast<int>(generated.size()) - 1;
    const double decode_s = absl::ToDoubleSeconds(decode_time);
    const double decode_tps = decode_s > 0.0 ? steps / decode_s : 0.0;
    std::cout << "Decode (total): " << steps << " steps in " << decode_time
              << " (" << decode_tps << " tok/s, "
              << absl::ToDoubleMilliseconds(decode_time) / steps
              << " ms/token)\n";
    if (!warmup && steps > 1) {
      const absl::Duration steady_time = decode_time - step0_time;
      const int steady_steps = steps - 1;
      const double steady_s = absl::ToDoubleSeconds(steady_time);
      const double steady_tps = steady_s > 0.0 ? steady_steps / steady_s : 0.0;
      std::cout << "Decode (step 0 incl. compile): " << step0_time << "\n"
                << "Decode (steady): " << steady_steps << " steps in "
                << steady_time << " (" << steady_tps << " tok/s, "
                << absl::ToDoubleMilliseconds(steady_time) / steady_steps
                << " ms/token)\n";
    }
  }
  if (reporting) {
    return WritePerformanceReport(
        flags, runtime,
        {.warmup = warmup,
         .num_runs = 1,
         .prefill_tokens = static_cast<int>(prompt.size()),
         .decode_steps = step,
         .compile = compile,
         .prefill_ms = absl::ToDoubleMilliseconds(prefill_time),
         .decode_ms_per_token =
             step > 0 ? absl::ToDoubleMilliseconds(decode_time) / step : 0,
         .peak_rss_bytes = runtime_internal::GetPeakRssBytes()});
  }
  return absl::OkStatus();
}

}  // namespace litert::tensor::models::common
