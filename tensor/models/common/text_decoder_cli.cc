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

#include <cstdint>
#include <fstream>
#include <ios>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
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
ABSL_FLAG(std::string, benchmark_json_output, "",
          "Optional file path to append the JSONL RunRecord when --benchmark "
          "is set.");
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
          "Load-time weight quantization of BF16/FP32 Linear projections: "
          "none (keep checkpoint precision), int8 (LiteRT-LM dynamic_wi8_afp32 "
          "per-channel INT8 + INT8 head), or q4_0 (GGML Q4_0 block-32 INT4 + "
          "INT8 head).");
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
  f.benchmark_natural_prompt = absl::GetFlag(FLAGS_benchmark_natural_prompt);
  f.low_memory = absl::GetFlag(FLAGS_low_memory);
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

absl::Status RunTextDecoderCliErased(const TextDecoderCliFlags& flags,
                                     const ErasedTextDecoderRuntime& runtime) {
  auto prompt_text = [&] {
    return flags.raw ? flags.prompt : runtime.format_user_turn(flags.prompt);
  };

  if (flags.benchmark) {
    std::vector<int> prompt_tokens;
    if (flags.synthetic.empty()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(prompt_tokens,
                                  runtime.tokenize(prompt_text()));
    }
    const int prefill_tokens =
        flags.prefill_tokens > 0 ? flags.prefill_tokens : 64;
    const int effective_prefill =
        (flags.benchmark_natural_prompt && !prompt_tokens.empty())
            ? static_cast<int>(prompt_tokens.size())
            : prefill_tokens;
    LRT_TENSOR_ASSIGN_OR_RETURN(
        BenchmarkMetrics metrics,
        runtime.benchmark(
            BenchmarkOptions{.prefill_tokens = effective_prefill,
                             .decode_steps = flags.max_new_tokens,
                             .num_runs = flags.benchmark_runs,
                             .warmup = flags.warmup || !flags.low_memory,
                             .prompt_tokens = std::move(prompt_tokens)}));
    if (!metrics.generated_tokens.empty()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const std::string generated,
                                  runtime.detokenize(metrics.generated_tokens));
      std::cout << "[GENERATED TEXT]\n" << generated << "\n";
    }
    std::cout << metrics.ToSummaryString() << "\n"
              << "BENCHMARK_JSONL: " << metrics.ToJsonLine() << "\n"
              << metrics.ToHarnessReport() << "\n";
    ABSL_LOG(INFO) << "BENCHMARK_JSONL: " << metrics.ToJsonLine();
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

  const std::string text = prompt_text();
  LRT_TENSOR_ASSIGN_OR_RETURN(std::vector<int> prompt, runtime.tokenize(text));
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

  const bool warmup = flags.warmup && !flags.low_memory;
  if (warmup) {
    const absl::Time warmup_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(int warmup_tok,
                                runtime.prefill_next_token(prompt));
    if (runtime.position() < runtime.max_seq_len) {
      LRT_TENSOR_ASSIGN_OR_RETURN(warmup_tok,
                                  runtime.decode_next_token(warmup_tok));
      (void)warmup_tok;
    }
    std::cout << "Warmup (compile + 1 prefill + 1 decode): "
              << absl::Now() - warmup_start << "\n";
  }

  LRT_TENSOR_RETURN_IF_ERROR(flags.sampling.Validate());
  Sampler sampler(flags.sampling);
  std::vector<int> history(prompt.begin(), prompt.end());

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
    if (step == 0) step0_time = step_dur;
    ++step;
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::string answer,
                              runtime.detokenize(generated));

  const double prefill_s = absl::ToDoubleSeconds(prefill_time);
  const double prefill_tps = prefill_s > 0.0 ? prompt.size() / prefill_s : 0.0;
  std::cout << "Generated (" << generated.size()
            << " tokens): " << absl::StrJoin(generated, " ") << "\n"
            << "---\n"
            << answer << "\n"
            << "---\n"
            << "Prefill: " << prompt.size() << " tokens in " << prefill_time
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
  return absl::OkStatus();
}

}  // namespace litert::tensor::models::common
