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

#include "tensor/models/common/text_decoder_runtime.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
// clang-format off: <psapi.h> needs the types of <windows.h>.
#include <psapi.h>
// clang-format on
#else
#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
// psapi.h must be included after windows.h.
#include <psapi.h>
#endif
#include <sys/resource.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <ios>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/gguf/gguf_loader.h"
#include "tensor/examples/utils/minijson.h"
#include "tensor/examples/utils/safetensor_loader.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/gguf_metadata.h"
#include "tensor/models/common/tflite_weight_source.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/parallel.h"
#include "sentencepiece_processor.h"  // from @sentencepiece
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
#include "include/tokenizers_cpp.h"  // from @tokenizers_cpp
#endif

namespace litert::tensor::models::common {

int ArgMax(absl::Span<const float> values) {
  return static_cast<int>(std::distance(
      values.begin(), std::max_element(values.begin(), values.end())));
}

TopKLogits ExtractTopKLogits(absl::Span<const float> values, int k) {
  TopKLogits result;
  if (values.empty() || k <= 0) return result;
  const size_t n = values.size();
  const size_t count = std::min<size_t>(static_cast<size_t>(k), n);
  std::vector<int> indices(n);
  for (size_t i = 0; i < n; ++i) indices[i] = static_cast<int>(i);
  const auto cmp = [&](int a, int b) {
    const float va = values[a];
    const float vb = values[b];
    if (std::isnan(va)) return false;
    if (std::isnan(vb)) return true;
    return va > vb || (va == vb && a < b);
  };
  absl::c_partial_sort(indices, indices.begin() + count, cmp);
  result.logits.reserve(count);
  result.tokens.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    result.tokens.push_back(indices[i]);
    result.logits.push_back(values[indices[i]]);
  }
  return result;
}

absl::StatusOr<TensorHandle> QuantizeRowsToInt8(absl::string_view name,
                                                absl::Span<const float> matrix,
                                                int rows, int cols) {
  if (rows <= 0 || cols <= 0 ||
      matrix.size() != static_cast<size_t>(rows) * cols) {
    return absl::InvalidArgumentError(
        absl::StrCat("matrix holds ", matrix.size(), " values, expected ", rows,
                     " x ", cols));
  }
  TensorHandle src(
      {.name = std::string(name),
       .type = Type::kFP32,
       .shape = {rows, cols},
       .buffer = std::vector<float>(matrix.begin(), matrix.end())});
  return QuantizeTensorToInt8Channel(name, src);
}

std::string HostRowIoStats::ToJson() const {
  const auto bucket = [](const HostRowIoBucket& b) {
    return absl::StrCat(R"({"calls":)", b.calls, R"(,"rows":)", b.rows,
                        R"(,"source_bytes":)", b.source_bytes,
                        R"(,"output_bytes":)", b.output_bytes, R"(,"wall_us":)",
                        b.wall_us, R"(,"max_call_us":)", b.max_call_us, "}");
  };
  return absl::StrCat(R"({"embedding":)", bucket(embedding),
                      R"(,"per_layer":)", bucket(per_layer), "}");
}

absl::StatusOr<std::string> PassPerformanceReport::ToJson() const {
  if (!json.empty()) {
    // Backend serializers must supply exactly one object. Do not emit an
    // invalid document or include the offending payload in the error.
    const char* cursor = json.c_str();
    minijson::value value;
    if (minijson::parse(cursor, value) != minijson::no_error ||
        !value.is<minijson::object>() ||
        !absl::StripAsciiWhitespace(
             absl::string_view(json).substr(cursor - json.c_str()))
             .empty()) {
      return absl::InternalError("Invalid backend performance report JSON");
    }
  }
  return absl::StrCat(R"({"phase":")",
                      phase == Phase::kPrefill ? "prefill" : "decode",
                      R"(","seq_len":)", seq_len, R"(,"cache_len":)", cache_len,
                      R"(,"report":)", json.empty() ? "null" : json, "}");
}

std::string MemorySnapshot::ToJson() const {
  return absl::StrFormat(
      "{\"stage\":\"%s\",\"rss_bytes\":%d,\"rss_anon_bytes\":%d,"
      "\"rss_file_bytes\":%d,\"rss_shmem_bytes\":%d,\"swap_bytes\":%d,"
      "\"phys_footprint_bytes\":%d,\"peak_rss_bytes\":%d}",
      stage, rss_bytes, rss_anon_bytes, rss_file_bytes, rss_shmem_bytes,
      swap_bytes, phys_footprint_bytes, peak_rss_bytes);
}

std::string BenchmarkMetrics::ToJsonLine() const {
  std::string out = absl::StrFormat(
      "{\"backend\":\"%s\",\"weights_mode\":\"%s\",\"quantize_tied_head\":%s,"
      "\"low_memory\":%s,\"num_layers\":%d,\"hidden_size\":%d,\"vocab_size\":%"
      "d,"
      "\"prefill_tokens\":%d,\"decode_steps\":%d,\"max_seq_len\":%d,"
      "\"num_runs\":%d,\"prefill_compile_ms\":%.3f,\"decode_compile_ms\":%.3f,"
      "\"prefill_median_ms\":%.3f,\"prefill_mean_ms\":%.3f,"
      "\"prefill_tok_per_s\":%.2f,\"decode_median_ms_per_tok\":%.3f,"
      "\"decode_p90_ms_per_tok\":%.3f,\"decode_p99_ms_per_tok\":%.3f,"
      "\"decode_mean_ms_per_tok\":%.3f,"
      "\"decode_tok_per_s\":%.2f,\"ttft_ms\":%.3f,\"peak_rss_bytes\":%d,"
      "\"peak_rss_mb\":%.2f,\"phys_footprint_bytes\":%d,"
      "\"phys_footprint_mb\":%.2f,\"peak_phys_footprint_bytes\":%d,"
      "\"peak_phys_footprint_mb\":%.2f,\"steady_rss_bytes\":%d,"
      "\"steady_rss_mb\":%.2f,\"memory_stages\":[",
      backend, weights_mode, quantize_tied_head ? "true" : "false",
      low_memory ? "true" : "false", num_layers, hidden_size, vocab_size,
      prefill_tokens, decode_steps, max_seq_len, num_runs, prefill_compile_ms,
      decode_compile_ms, prefill_median_ms, prefill_mean_ms, prefill_tok_per_s,
      decode_median_ms_per_tok, decode_p90_ms_per_tok, decode_p99_ms_per_tok,
      decode_mean_ms_per_tok, decode_tok_per_s, ttft_ms, peak_rss_bytes,
      static_cast<double>(peak_rss_bytes) / (1024.0 * 1024.0),
      phys_footprint_bytes,
      static_cast<double>(phys_footprint_bytes) / (1024.0 * 1024.0),
      peak_phys_footprint_bytes,
      static_cast<double>(peak_phys_footprint_bytes) / (1024.0 * 1024.0),
      steady_rss_bytes,
      static_cast<double>(steady_rss_bytes) / (1024.0 * 1024.0));
  for (size_t i = 0; i < memory_stages.size(); ++i) {
    if (i > 0) absl::StrAppend(&out, ",");
    absl::StrAppend(&out, memory_stages[i].ToJson());
  }
  absl::StrAppend(&out, "]}");
  return out;
}

std::string BenchmarkMetrics::ToSummaryString() const {
  std::string out = absl::StrFormat(
      "Benchmark Summary (%s, weights=%s, tied_head=%s, low_memory=%s):\n"
      "  Model:           %d layers, hidden %d, vocab %d, max_seq_len %d\n"
      "  Compile:         prefill %.2f ms, decode %.2f ms\n"
      "  Prefill (pp%d):  %.2f ms median (%.2f ms mean) -> %.2f tok/s\n"
      "  Decode  (tg%d):  %.2f ms/tok median (p90 %.2f ms/tok, p99 %.2f "
      "ms/tok, mean %.2f ms/tok) -> %.2f tok/s\n"
      "  Peak RSS:        %.2f MB (%d bytes)",
      backend, weights_mode, quantize_tied_head ? "INT8" : "native",
      low_memory ? "true" : "false", num_layers, hidden_size, vocab_size,
      max_seq_len, prefill_compile_ms, decode_compile_ms, prefill_tokens,
      prefill_median_ms, prefill_mean_ms, prefill_tok_per_s, decode_steps,
      decode_median_ms_per_tok, decode_p90_ms_per_tok, decode_p99_ms_per_tok,
      decode_mean_ms_per_tok, decode_tok_per_s,
      static_cast<double>(peak_rss_bytes) / (1024.0 * 1024.0), peak_rss_bytes);
  if (steady_rss_bytes > 0) {
    absl::StrAppendFormat(
        &out, "\n  Steady RSS:      %.2f MB (%d bytes)",
        static_cast<double>(steady_rss_bytes) / (1024.0 * 1024.0),
        steady_rss_bytes);
  }
  if (phys_footprint_bytes > 0 || peak_phys_footprint_bytes > 0) {
    absl::StrAppendFormat(
        &out, "\n  Phys Footprint:  %.2f MB (peak %.2f MB)",
        static_cast<double>(phys_footprint_bytes) / (1024.0 * 1024.0),
        static_cast<double>(peak_phys_footprint_bytes) / (1024.0 * 1024.0));
  }
  if (!memory_stages.empty()) {
    const auto mb = [](int64_t bytes) {
      return static_cast<double>(bytes) / (1024.0 * 1024.0);
    };
    const bool has_split =
        absl::c_any_of(memory_stages, [](const MemorySnapshot& s) {
          return s.rss_anon_bytes > 0 || s.rss_file_bytes > 0;
        });
    absl::StrAppendFormat(
        &out, "\n  Memory by stage (MB):%s\n    %-18s %9s %9s",
        has_split ? "" : " (no anon / file split)", "stage", "rss", "peak_rss");
    if (has_split) {
      absl::StrAppendFormat(&out, " %9s %9s %9s", "anon", "file", "swap");
    }
    for (const MemorySnapshot& s : memory_stages) {
      absl::StrAppendFormat(&out, "\n    %-18s %9.1f %9.1f", s.stage,
                            mb(s.rss_bytes), mb(s.peak_rss_bytes));
      if (has_split) {
        absl::StrAppendFormat(&out, " %9.1f %9.1f %9.1f", mb(s.rss_anon_bytes),
                              mb(s.rss_file_bytes), mb(s.swap_bytes));
      }
    }
  }
  return out;
}

std::string BenchmarkMetrics::ToHarnessReport() const {
  // Labels and units must match `BenchmarkOutputParser.parse`. "Avg" reports
  // the steady-state RSS of generation (`steady_rss_bytes`) when known, else
  // the peak.
  const double peak_mb =
      static_cast<double>(peak_rss_bytes) / (1024.0 * 1024.0);
  const double steady_mb =
      steady_rss_bytes > 0
          ? static_cast<double>(steady_rss_bytes) / (1024.0 * 1024.0)
          : peak_mb;
  return absl::StrFormat(
      "================== Benchmark Results ==================\n"
      "Initialization Time : %.2f ms\n"
      "Prefill Latency     : %.2f ms\n"
      "Prefill Throughput  : %.2f tokens/sec\n"
      "Decode Latency      : %.3f ms\n"
      "Decode p99 Latency  : %.3f ms\n"
      "Decode Throughput   : %.2f tokens/sec\n"
      "CPU Memory (Peak/Avg) : %.1f MB / %.1f MB\n"
      "=======================================================",
      prefill_compile_ms + decode_compile_ms, prefill_median_ms,
      prefill_tok_per_s, decode_median_ms_per_tok, decode_p99_ms_per_tok,
      decode_tok_per_s, peak_mb, steady_mb);
}

namespace runtime_internal {

std::string JoinDir(absl::string_view dir, absl::string_view file) {
  if (dir.empty() || absl::EndsWith(dir, "/")) return absl::StrCat(dir, file);
  return absl::StrCat(dir, "/", file);
}

absl::StatusOr<std::string> ReadFile(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    return absl::NotFoundError(absl::StrCat("Cannot open ", path));
  }
  std::ostringstream contents;
  contents << stream.rdbuf();
  return contents.str();
}

bool IsGgufLinearWeight(absl::string_view name) {
  return absl::EndsWith(name, ".weight") &&
         !absl::EndsWith(name, "norm.weight") &&
         !absl::EndsWith(name, "conv1d.weight") &&
         !absl::EndsWith(name, "embed_tokens.weight") &&
         !absl::EndsWith(name, "embed_tokens_per_layer.weight") &&
         !absl::EndsWith(name, ".router.proj.weight");
}

namespace {

#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
// Instantiates the standalone Hugging Face tokenizer (`tokenizers_cpp`) used by
// Tensor API CLI binaries (`RuntimeOptions::load_tokenizer == true`).
// LiteRT-LM's `TensorApiLlmExecutor` sets `load_tokenizer = false` and uses
// `litert::support::HuggingFaceTokenizer` instead.
absl::StatusOr<std::unique_ptr<Tokenizer>> CreateTokenizerFromJson(
    const std::string& json) {
  std::unique_ptr<Tokenizer> tokenizer =
      tokenizers::Tokenizer::FromBlobJSON(json);
  if (tokenizer == nullptr) {
    return absl::InvalidArgumentError(
        "Failed to create Hugging Face tokenizer from JSON");
  }
  return tokenizer;
}
#endif

absl::StatusOr<std::string> ReadSidecarOrSynthesizeFromGguf(
    const RuntimeOptions& options, absl::string_view filename,
    absl::FunctionRef<absl::StatusOr<std::string>(absl::string_view)>
        synthesize_fn) {
  absl::Status sidecar_status;
  const bool has_model_dir =
      !options.model_dir.empty() && !IsGgufFile(options.model_dir);
  if (has_model_dir) {
    absl::StatusOr<std::string> file_or =
        ReadFile(JoinDir(options.model_dir, filename));
    if (file_or.ok() || !absl::IsNotFound(file_or.status())) {
      return file_or;
    }
    sidecar_status = file_or.status();
  }
  const std::string gguf_path =
      ResolveGgufFile(options.model_dir, options.gguf_path);
  if (gguf_path.empty()) {
    if (!sidecar_status.ok()) {
      return sidecar_status;
    }
    return absl::InvalidArgumentError("model_dir or gguf_path must be set");
  }
  // Standalone `.gguf` files synthesize config/tokenizer strictly from the GGUF
  // header without probing parent directories for sidecar JSON files.
  return synthesize_fn(gguf_path);
}

}  // namespace

absl::StatusOr<std::string> ReadConfigJson(const RuntimeOptions& options) {
  return ReadSidecarOrSynthesizeFromGguf(options, "config.json",
                                         &SynthesizeHfConfigJsonFromGguf);
}

bool HasSentencePieceModel(const RuntimeOptions& options) {
  return !options.model_dir.empty() && !IsGgufFile(options.model_dir) &&
         std::ifstream(JoinDir(options.model_dir, "tokenizer.model"),
                       std::ios::binary)
             .good();
}

absl::StatusOr<LoadedTokenizer> LoadTokenizer(const RuntimeOptions& options,
                                              bool prefer_sentencepiece) {
#if !defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  (void)options;
  (void)prefer_sentencepiece;
  return absl::UnimplementedError(
      "This build has no tokenizer (LITERT_TENSOR_ENABLE_TOKENIZERS_CPP is "
      "off). Tokenize the prompt elsewhere and pass --token_ids on the command "
      "line, or set RuntimeOptions::load_tokenizer = false in code");
#else
  if (prefer_sentencepiece && HasSentencePieceModel(options)) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::string model,
        ReadFile(JoinDir(options.model_dir, "tokenizer.model")));
    // `FromBlobSentencePiece` ignores a failed parse and returns a tokenizer
    // with no pieces, which would encode every prompt to nothing, so parse
    // the model here first.
    if (const absl::Status parsed =
            sentencepiece::SentencePieceProcessor().LoadFromSerializedProto(
                model);
        !parsed.ok()) {
      return absl::InvalidArgumentError(absl::StrCat(
          JoinDir(options.model_dir, "tokenizer.model"),
          " is not a valid SentencePiece model (", model.size(),
          " bytes; e.g. a git-lfs pointer file instead of the model): ",
          parsed.message()));
    }
    std::unique_ptr<Tokenizer> tokenizer =
        tokenizers::Tokenizer::FromBlobSentencePiece(model);
    if (tokenizer == nullptr) {
      return absl::InvalidArgumentError(
          absl::StrCat("Failed to create the SentencePiece tokenizer from ",
                       JoinDir(options.model_dir, "tokenizer.model")));
    }
    return LoadedTokenizer{.tokenizer = std::move(tokenizer),
                           .is_sentencepiece = true};
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const std::string tok_json,
      ReadSidecarOrSynthesizeFromGguf(options, "tokenizer.json",
                                      &SynthesizeHfTokenizerJsonFromGguf));
  LRT_TENSOR_ASSIGN_OR_RETURN(std::unique_ptr<Tokenizer> tokenizer,
                              CreateTokenizerFromJson(tok_json));
  return LoadedTokenizer{.tokenizer = std::move(tokenizer)};
#endif
}

std::vector<int> PrependSentencePieceBos(std::vector<int> tokens,
                                         bool is_sentencepiece,
                                         std::optional<int> bos) {
  if (is_sentencepiece && bos.has_value()) tokens.insert(tokens.begin(), *bos);
  return tokens;
}

int64_t GetPeakRssBytes() {
#if defined(_WIN32)
  // The peak working set is the Windows counterpart of the peak RSS.
  PROCESS_MEMORY_COUNTERS counters = {};
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
    return 0;
  }
  return static_cast<int64_t>(counters.PeakWorkingSetSize);
#else
  struct rusage usage = {};
  if (getrusage(RUSAGE_SELF, &usage) != 0) {
    return 0;
  }
#if defined(__APPLE__)
  // On Darwin `ru_maxrss` is reported in bytes.
  return static_cast<int64_t>(usage.ru_maxrss);
#else
  // On Linux `ru_maxrss` is reported in kilobytes.
  return static_cast<int64_t>(usage.ru_maxrss) * 1024;
#endif
#endif  // defined(_WIN32)
}

int64_t GetPhysFootprintBytes() {
#if defined(__APPLE__)
  task_vm_info_data_t vm_info = {};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm_info),
                &count) != KERN_SUCCESS) {
    return 0;
  }
  return static_cast<int64_t>(vm_info.phys_footprint);
#else
  return 0;
#endif
}

int64_t GetPeakPhysFootprintBytes() {
#if defined(__APPLE__)
  task_vm_info_data_t vm_info = {};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&vm_info),
                &count) != KERN_SUCCESS) {
    return 0;
  }
  return static_cast<int64_t>(vm_info.ledger_phys_footprint_peak);
#else
  return 0;
#endif
}

MemorySnapshot TakeMemorySnapshot(absl::string_view stage) {
  MemorySnapshot snapshot;
  snapshot.stage = std::string(stage);
#if defined(__APPLE__)
  mach_task_basic_info_data_t info = {};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    snapshot.rss_bytes = static_cast<int64_t>(info.resident_size);
  }
  snapshot.phys_footprint_bytes = GetPhysFootprintBytes();
#elif defined(_WIN32)
  PROCESS_MEMORY_COUNTERS counters = {};
  if (K32GetProcessMemoryInfo(GetCurrentProcess(), &counters,
                              sizeof(counters))) {
    snapshot.rss_bytes = static_cast<int64_t>(counters.WorkingSetSize);
  }
#else
  // Linux / Android: `/proc/self/status` (values in kB). `VmRSS` is the sum
  // of `RssAnon`, `RssFile` and `RssShmem`.
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    const std::pair<absl::string_view, absl::string_view> kv =
        absl::StrSplit(line, absl::MaxSplits(':', 1));
    int64_t* field = nullptr;
    if (kv.first == "VmRSS") {
      field = &snapshot.rss_bytes;
    } else if (kv.first == "RssAnon") {
      field = &snapshot.rss_anon_bytes;
    } else if (kv.first == "RssFile") {
      field = &snapshot.rss_file_bytes;
    } else if (kv.first == "RssShmem") {
      field = &snapshot.rss_shmem_bytes;
    } else if (kv.first == "VmSwap") {
      field = &snapshot.swap_bytes;
    } else {
      continue;
    }
    // The value is `\t  123 kB`; `SimpleAtoi` rejects an empty or non-numeric
    // prefix.
    absl::string_view value = absl::StripLeadingAsciiWhitespace(kv.second);
    value = value.substr(0, value.find(' '));
    int64_t kb = 0;
    if (absl::SimpleAtoi(value, &kb)) *field = kb * 1024;
  }
#endif
  snapshot.peak_rss_bytes = std::max(GetPeakRssBytes(), snapshot.rss_bytes);
  return snapshot;
}

double Percentile(std::vector<double> values, double p) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const double idx = p * static_cast<double>(values.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  const double frac = idx - static_cast<double>(lo);
  return values[lo] * (1.0 - frac) + values[hi] * frac;
}

namespace {

// Unified strided block parameterization for per-tensor, per-row
// (`quantized_dimension == 0`: 1 block of width `cols` at `base_block = r`,
// `block_stride = 0`), per-column (`quantized_dimension == 1`: `cols` blocks of
// width `1` at `base_block = 0`, `block_stride = 1`), and blockwise
// (`cols / block_size` blocks at `base_block = r * blocks_per_row`,
// `block_stride = 1`) embedding rows.
struct RowQuantSpec {
  absl::Span<const float> scales;
  size_t block_size = 1;
  size_t base_block = 0;
  size_t block_stride = 0;

  float ScaleAtBlock(size_t b) const {
    if (scales.empty()) {
      return 1.0f;
    }
    if (scales.size() == 1) {
      return scales[0];
    }
    const size_t idx = base_block + b * block_stride;
    return idx < scales.size() ? scales[idx] : 1.0f;
  }
};

struct RowQuantSetup {
  RowQuantSpec spec;
  const ZeroPoints* zero_points = nullptr;
  size_t expected_zp_count = 0;
};

absl::StatusOr<RowQuantSetup> MakePerChannelRowQuantSpec(
    const PerChannelAffineQuantization& pcq, const Shape& shape, int r,
    size_t cols) {
  if (pcq.quantized_dimension == 0) {
    const size_t num_rows =
        pcq.scales.size() > 1
            ? pcq.scales.size()
            : (shape.empty() || shape[0] <= 0 ? size_t{1}
                                              : static_cast<size_t>(shape[0]));
    if (static_cast<size_t>(r) >= num_rows) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Embedding row index ", r, " exceeds channel count ", num_rows));
    }
    return RowQuantSetup{
        .spec = RowQuantSpec{
            .scales = pcq.scales,
            .block_size = std::max<size_t>(1, cols),
            .base_block = static_cast<size_t>(r),
            .block_stride = 0,
        },
        .zero_points = &pcq.zero_points,
        .expected_zp_count = num_rows,
    };
  }
  return RowQuantSetup{
      .spec = RowQuantSpec{
          .scales = pcq.scales,
          .block_size = 1,
          .base_block = 0,
          .block_stride = 1,
      },
      .zero_points = &pcq.zero_points,
      .expected_zp_count = cols,
  };
}

absl::StatusOr<RowQuantSetup> MakeBlockwiseRowQuantSpec(
    const BlockwiseQuantization& bq, int r, size_t cols,
    size_t min_block_multiple, absl::string_view type_label) {
  bq.EnsureMaterialized();
  const int block_size = bq.block_size;
  if (bq.quantized_dimension != 0 || block_size <= 0 ||
      static_cast<size_t>(block_size) % min_block_multiple != 0 ||
      cols % static_cast<size_t>(block_size) != 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        type_label,
        " blockwise embedding table requires quantized_dimension == 0 and a "
        "positive block_size dividing the row width"));
  }
  const size_t blocks_per_row = cols / static_cast<size_t>(block_size);
  const size_t row_blk_base = static_cast<size_t>(r) * blocks_per_row;
  if (row_blk_base + blocks_per_row > bq.scales.size()) {
    return absl::InvalidArgumentError(absl::StrCat(
        type_label,
        " blockwise embedding table has too few scales for requested row"));
  }
  return RowQuantSetup{
      .spec = RowQuantSpec{
          .scales = bq.scales,
          .block_size = static_cast<size_t>(block_size),
          .base_block = row_blk_base,
          .block_stride = 1,
      },
      .zero_points = &bq.zero_points,
      .expected_zp_count = bq.scales.size(),
  };
}

template <class ZpView>
void DequantizeInt8Row(const RowQuantSpec& spec, ZpView zero_points,
                       const int8_t* src, absl::Span<float> out) {
  const size_t num_blocks = out.size() / spec.block_size;
  for (size_t b = 0; b < num_blocks; ++b) {
    const float scale = spec.ScaleAtBlock(b);
    const float zp = static_cast<float>(
        zero_points[spec.base_block + b * spec.block_stride]);
    float* dst = out.data() + b * spec.block_size;
    const int8_t* blk = src + b * spec.block_size;
    for (size_t j = 0; j < spec.block_size; ++j) {
      dst[j] = (static_cast<float>(blk[j]) - zp) * scale;
    }
  }
}

template <class ZpView>
void DequantizeInt4Row(const RowQuantSpec& spec, ZpView zero_points,
                       const int4_t* row_packed, absl::Span<float> out) {
  if (spec.block_size >= 2 && spec.block_size % 2 == 0) {
    const size_t num_blocks = out.size() / spec.block_size;
    const size_t pairs_per_block = spec.block_size / 2;
    for (size_t b = 0; b < num_blocks; ++b) {
      const float scale = spec.ScaleAtBlock(b);
      const float zp = static_cast<float>(
          zero_points[spec.base_block + b * spec.block_stride]);
      const int4_t* blk = row_packed + b * pairs_per_block;
      float* dst = out.data() + b * spec.block_size;
      for (size_t p = 0; p < pairs_per_block; ++p) {
        dst[2 * p] = (static_cast<float>(blk[p].a) - zp) * scale;
        dst[2 * p + 1] = (static_cast<float>(blk[p].b) - zp) * scale;
      }
    }
    return;
  }
  for (size_t j = 0; j < out.size(); j += 2) {
    const int4_t pair = row_packed[j / 2];
    const float zp0 = static_cast<float>(
        zero_points[spec.base_block + j * spec.block_stride]);
    const float zp1 = static_cast<float>(
        zero_points[spec.base_block + (j + 1) * spec.block_stride]);
    out[j] = (static_cast<float>(pair.a) - zp0) * spec.ScaleAtBlock(j);
    out[j + 1] = (static_cast<float>(pair.b) - zp1) * spec.ScaleAtBlock(j + 1);
  }
}

template <class ZpView>
void DequantizeInt2Row(const RowQuantSpec& spec, ZpView zero_points,
                       const int2_t* row_packed, absl::Span<float> out) {
  for (size_t j = 0; j < out.size(); j += 4) {
    const int2_t quad = row_packed[j / 4];
    const int8_t vals[4] = {quad.a, quad.b, quad.c, quad.d};
    for (size_t k = 0; k < 4; ++k) {
      const size_t col = j + k;
      const size_t b = col / spec.block_size;
      const float zp = static_cast<float>(
          zero_points[spec.base_block + b * spec.block_stride]);
      out[col] = (static_cast<float>(vals[k]) - zp) * spec.ScaleAtBlock(b);
    }
  }
}

// Checks that a `PerLayerInputProvider` returned `[num_tokens, width]` values
// (backends with device token embedding cannot catch a mismatch later).
absl::Status ValidateProvidedPerLayerInputs(absl::Span<const float> values,
                                            size_t num_tokens, int width) {
  // Compares by division so that `num_tokens * width` cannot overflow.
  if (width <= 0 || values.size() % static_cast<size_t>(width) != 0 ||
      values.size() / static_cast<size_t>(width) != num_tokens) {
    return absl::InvalidArgumentError(
        absl::StrCat("PerLayerInputProvider returned ", values.size(),
                     " per-layer input values for ", num_tokens,
                     " tokens; expected TotalPerLayerInputDim() = ", width,
                     " values per token"));
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status LookupEmbeddingRow(const TensorHandle& table, int r,
                                absl::Span<float> out) {
  if (r < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Negative embedding row index ", r));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Buffer & buffer, table.GetBuffer());
  if (buffer.TryReadRowAsFp32(r, out)) {
    return absl::OkStatus();
  }
  LockedBufferSpan<const std::byte> locked = buffer.Lock();
  const size_t offset = static_cast<size_t>(r) * out.size();
  switch (table.GetType()) {
    case Type::kFP32: {
      const absl::Span<const float> data = locked.As<const float>();
      if (offset + out.size() > data.size()) {
        return absl::InvalidArgumentError(
            "FP32 embedding table buffer is too small for requested row");
      }
      std::copy_n(data.begin() + offset, out.size(), out.begin());
      return absl::OkStatus();
    }
    case Type::kBF16: {
      const absl::Span<const bf16_t> data = locked.As<const bf16_t>();
      if (offset + out.size() > data.size()) {
        return absl::InvalidArgumentError(
            "BF16 embedding table buffer is too small for requested row");
      }
      for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<float>(data[offset + i]);
      }
      return absl::OkStatus();
    }
    case Type::kI8: {
      std::shared_ptr<const Quantization> q = table.GetQuantization();
      if (q == nullptr) {
        return absl::FailedPreconditionError(
            "INT8 embedding table is missing quantization parameters");
      }
      const absl::Span<const int8_t> data = locked.As<const int8_t>();
      if (offset + out.size() > data.size()) {
        return absl::InvalidArgumentError(
            "INT8 embedding table buffer is too small for requested row");
      }
      RowQuantSetup setup;
      if (auto pcq = q->As<PerChannelAffineQuantization>(); pcq.ok()) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            setup,
            MakePerChannelRowQuantSpec(*pcq, table.GetShape(), r, out.size()));
      } else {
        LRT_TENSOR_ASSIGN_OR_RETURN(const BlockwiseQuantization& bq,
                                    q->As<BlockwiseQuantization>());
        LRT_TENSOR_ASSIGN_OR_RETURN(
            setup, MakeBlockwiseRowQuantSpec(bq, r, out.size(), 1, "INT8"));
      }
      return setup.zero_points->Visit(setup.expected_zp_count, [&](auto zps) {
        DequantizeInt8Row(setup.spec, zps, data.data() + offset, out);
      });
    }
    case Type::kI4: {
      std::shared_ptr<const Quantization> q = table.GetQuantization();
      if (q == nullptr) {
        return absl::FailedPreconditionError(
            "INT4 embedding table is missing quantization parameters");
      }
      if (out.size() % 2 != 0) {
        return absl::InvalidArgumentError(
            "INT4 embedding row width must be a multiple of 2");
      }
      const absl::Span<const int4_t> packed = locked.As<const int4_t>();
      if ((offset + out.size()) / 2 > packed.size()) {
        return absl::InvalidArgumentError(
            "INT4 embedding table buffer is too small for requested row");
      }
      const int4_t* row_packed = packed.data() + offset / 2;
      RowQuantSetup setup;
      if (auto pcq = q->As<PerChannelAffineQuantization>(); pcq.ok()) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            setup,
            MakePerChannelRowQuantSpec(*pcq, table.GetShape(), r, out.size()));
      } else {
        LRT_TENSOR_ASSIGN_OR_RETURN(const BlockwiseQuantization& bq,
                                    q->As<BlockwiseQuantization>());
        LRT_TENSOR_ASSIGN_OR_RETURN(
            setup, MakeBlockwiseRowQuantSpec(bq, r, out.size(), 2, "INT4"));
      }
      return setup.zero_points->Visit(setup.expected_zp_count, [&](auto zps) {
        DequantizeInt4Row(setup.spec, zps, row_packed, out);
      });
    }
    case Type::kI2: {
      std::shared_ptr<const Quantization> q = table.GetQuantization();
      if (q == nullptr) {
        return absl::FailedPreconditionError(
            "INT2 embedding table is missing quantization parameters");
      }
      if (out.size() % 4 != 0) {
        return absl::InvalidArgumentError(
            "INT2 embedding row width must be a multiple of 4");
      }
      const absl::Span<const int2_t> packed = locked.As<const int2_t>();
      if ((offset + out.size()) / 4 > packed.size()) {
        return absl::InvalidArgumentError(
            "INT2 embedding table buffer is too small for requested row");
      }
      RowQuantSetup setup;
      if (auto pcq = q->As<PerChannelAffineQuantization>(); pcq.ok()) {
        LRT_TENSOR_ASSIGN_OR_RETURN(
            setup,
            MakePerChannelRowQuantSpec(*pcq, table.GetShape(), r, out.size()));
      } else {
        LRT_TENSOR_ASSIGN_OR_RETURN(const BlockwiseQuantization& bq,
                                    q->As<BlockwiseQuantization>());
        LRT_TENSOR_ASSIGN_OR_RETURN(
            setup, MakeBlockwiseRowQuantSpec(bq, r, out.size(), 4, "INT2"));
      }
      return setup.zero_points->Visit(setup.expected_zp_count, [&](auto zps) {
        DequantizeInt2Row(setup.spec, zps, packed.data() + offset / 4, out);
      });
    }
    default:
      return absl::UnimplementedError(absl::StrCat(
          "Embedding table of type ", static_cast<int>(table.GetType()),
          " is not supported; expected FP32, BF16, I8, I4 or I2"));
  }
}

namespace {

struct TiedHeadQuantCandidates {
  bool q4_0 = false;
  bool q2_block = false;
  bool q2_channel = false;
  bool qc4 = false;
};

// Returns the quantization scheme to apply when quantizing a tied `lm_head`,
// choosing the highest-priority enabled candidate and falling back to
// per-channel INT8.
WeightQuantization SelectTiedHeadQuantization(
    const TiedHeadQuantCandidates& candidates) {
  if (candidates.q4_0) return WeightQuantization::kQ4_0;
  if (candidates.q2_block) return WeightQuantization::kMixedQ2Q4Channel;
  if (candidates.q2_channel) return WeightQuantization::kMixedQ2ChannelQ4;
  if (candidates.qc4) return WeightQuantization::kInt4Channel;
  return WeightQuantization::kInt8Channel;
}

}  // namespace

bool GgufHasLossyLinearRequantization(
    const GgufLoader& gguf_loader,
    const absl::flat_hash_map<std::string, std::string>& graph_to_checkpoint,
    WeightQuantization scheme,
    absl::FunctionRef<bool(absl::string_view)> is_linear_weight) {
  if (scheme == WeightQuantization::kNone ||
      scheme == WeightQuantization::kInt8Channel) {
    return false;
  }
  for (const auto& [graph_name, ckpt_name] : graph_to_checkpoint) {
    if (!is_linear_weight(graph_name)) continue;
    absl::StatusOr<TensorHandle> meta =
        gguf_loader.LoadTensorMetadataOnly(ckpt_name);
    if (!meta.ok() || meta->GetQuantization() == nullptr) continue;
    if (WillRequantizeLinearWeight(meta->GetType(), meta->GetShape(), scheme) &&
        IsLossyRequantization(meta->GetType(), scheme,
                              meta->GetQuantization().get())) {
      return true;
    }
  }
  return false;
}

absl::StatusOr<bool> PrepareEmbeddingTable(
    const RuntimeOptions& options, absl::string_view embedding_name,
    int vocab_size, int hidden_size,
    ::litert::tensor::examples::LazyTensorMapping& weights,
    TensorHandle& embedding_table, bool tie_word_embeddings,
    bool use_blockwise_int2) {
  const Shape& shape = embedding_table.GetShape();
  const Type type = embedding_table.GetType();
  if (shape != Shape{vocab_size, hidden_size} ||
      (type != Type::kFP32 && type != Type::kBF16 && type != Type::kI8 &&
       type != Type::kI4 && type != Type::kI2)) {
    return absl::FailedPreconditionError(
        absl::StrCat("Embedding table must be FP32, BF16, I8, I4 or I2 [",
                     vocab_size, ", ", hidden_size, "]"));
  }
  const bool has_head_override = options.head_weight_quantization.has_value();
  const WeightQuantization head_scheme =
      options.head_weight_quantization.value_or(options.weight_quantization);
  if (tie_word_embeddings && head_scheme == WeightQuantization::kQ4_0) {
    if ((has_head_override ||
         (type == Type::kI8 && hidden_size % kQ4_0BlockSize == 0)) &&
        options.q4_block_size > 0 &&
        options.q4_block_size != kQ4_0BlockSize) {
      return absl::UnimplementedError(absl::StrCat(
          "tied lm_head kQ4_0 quantization only supports q4_block_size=",
          kQ4_0BlockSize, ", got ", options.q4_block_size));
    }
    if (has_head_override && hidden_size % kQ4_0BlockSize != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "tied lm_head kQ4_0 quantization requires hidden_size (", hidden_size,
          ") divisible by ", kQ4_0BlockSize));
    }
  }
  const bool want_q4_0_head =
      tie_word_embeddings && has_head_override &&
      head_scheme == WeightQuantization::kQ4_0 &&
      hidden_size % kQ4_0BlockSize == 0;
  const bool want_q2_block_head =
      use_blockwise_int2 && tie_word_embeddings &&
      (!options.quantize_tied_head || has_head_override) &&
      head_scheme == WeightQuantization::kMixedQ2Q4Channel &&
      vocab_size >= 262144 && hidden_size >= 1536 &&
      hidden_size % kQ4_0BlockSize == 0;
  const bool want_q2_channel_head =
      tie_word_embeddings &&
      (!options.quantize_tied_head || has_head_override) &&
      head_scheme == WeightQuantization::kMixedQ2ChannelQ4 &&
      vocab_size >= 2 && hidden_size % 4 == 0;
  const bool want_qc4_head =
      tie_word_embeddings && hidden_size % 2 == 0 && vocab_size >= 2 &&
      (head_scheme == WeightQuantization::kInt4Channel ||
       head_scheme == WeightQuantization::kMixedQ2Q4Channel ||
       head_scheme == WeightQuantization::kMixedQ2ChannelQ4);
  const bool want_quantized_head =
      has_head_override
          ? (head_scheme != WeightQuantization::kNone)
          : (options.quantize_tied_head ||
             options.weight_quantization != WeightQuantization::kNone);
  const bool quantize_head =
      tie_word_embeddings && want_quantized_head &&
      (type == Type::kFP32 || type == Type::kBF16);
  const WeightQuantization tied_head_target =
      SelectTiedHeadQuantization(TiedHeadQuantCandidates{
          .q4_0 = want_q4_0_head,
          .q2_block = want_q2_block_head,
          .q2_channel = want_q2_channel_head,
          .qc4 = want_qc4_head &&
                 (!options.quantize_tied_head || has_head_override),
      });
  auto quantize_tied_head_table = [&]() -> absl::Status {
    const absl::Time head_start = absl::Now();
    TensorHandle quant_head;
    if (tied_head_target == WeightQuantization::kQ4_0) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          quant_head, QuantizeTensorToQ4_0(embedding_name, embedding_table));
      ABSL_LOG(INFO) << "Quantized the tied lm_head to Q4_0 in "
                     << absl::Now() - head_start;
    } else if (tied_head_target == WeightQuantization::kMixedQ2Q4Channel) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          quant_head,
          QuantizeTensorToInt2Block32(embedding_name, embedding_table));
      ABSL_LOG(INFO) << "Quantized the tied lm_head to block-32 INT2 in "
                     << absl::Now() - head_start;
    } else if (tied_head_target == WeightQuantization::kMixedQ2ChannelQ4) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          quant_head,
          QuantizeTensorToInt2Channel(embedding_name, embedding_table));
      ABSL_LOG(INFO) << "Quantized the tied lm_head to per-row INT2 in "
                     << absl::Now() - head_start;
    } else if (tied_head_target == WeightQuantization::kInt4Channel) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          quant_head,
          QuantizeTensorToInt4Channel(embedding_name, embedding_table));
      ABSL_LOG(INFO) << "Quantized the tied lm_head to per-row INT4 in "
                     << absl::Now() - head_start;
    } else {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          quant_head,
          QuantizeTensorToInt8Channel(embedding_name, embedding_table));
      ABSL_LOG(INFO) << "Quantized the tied lm_head to per-row INT8 in "
                     << absl::Now() - head_start;
    }
    return weights.Set(embedding_name, std::move(quant_head));
  };
  const bool re_quantize_tied_quantized_head =
      tie_word_embeddings && (type == Type::kI8 || type == Type::kI4) &&
      (want_q4_0_head || want_q2_block_head || want_q2_channel_head ||
       want_qc4_head ||
       (!has_head_override && options.quantize_tied_head) ||
       (has_head_override && head_scheme == WeightQuantization::kInt8Channel &&
        type != Type::kI8));
  if (quantize_head) {
    LRT_TENSOR_RETURN_IF_ERROR(quantize_tied_head_table());
  } else if (tie_word_embeddings && type == Type::kBF16) {
    // Only widen BF16 when the tied lm_head consumes the table as a graph
    // weight; untied BF16 embeddings are decoded per row in
    // `LookupEmbeddingRow`.
    LRT_TENSOR_RETURN_IF_ERROR(
        BF16ToFp32Hooks().OnLoaded(embedding_name, embedding_table));
    if (has_head_override && head_scheme == WeightQuantization::kNone) {
      // Pin the unquantized tied head so cache eviction cannot reload and
      // re-quantize it through `LinearWeightQuantizationHooks`.
      LRT_TENSOR_RETURN_IF_ERROR(weights.Set(embedding_name, embedding_table));
    }
  } else if (tie_word_embeddings && has_head_override &&
             head_scheme == WeightQuantization::kNone && type == Type::kFP32) {
    // Pin the unquantized tied head so cache eviction cannot reload and
    // re-quantize it through `LinearWeightQuantizationHooks`.
    LRT_TENSOR_RETURN_IF_ERROR(weights.Set(embedding_name, embedding_table));
  } else if (re_quantize_tied_quantized_head) {
    WarnIfLossyRequantization(type, tied_head_target, "tied lm_head",
                              embedding_table.GetQuantization().get());
    LRT_TENSOR_RETURN_IF_ERROR(
        QuantizedScaleHooks().OnLoaded(embedding_name, embedding_table));
    LRT_TENSOR_RETURN_IF_ERROR(quantize_tied_head_table());
  } else if (tie_word_embeddings && type == Type::kI8 &&
             head_scheme == WeightQuantization::kQ4_0 &&
             hidden_size % kQ4_0BlockSize == 0) {
    WarnIfLossyRequantization(type, WeightQuantization::kQ4_0, "tied lm_head",
                              embedding_table.GetQuantization().get());
    LRT_TENSOR_RETURN_IF_ERROR(
        QuantizedScaleHooks().OnLoaded(embedding_name, embedding_table));
    const absl::Time head_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        TensorHandle q4_head,
        QuantizeTensorToQ4_0(embedding_name, embedding_table));
    LRT_TENSOR_RETURN_IF_ERROR(weights.Set(embedding_name, std::move(q4_head)));
    ABSL_LOG(INFO) << "Quantized the tied lm_head from INT8 to Q4_0 in "
                   << absl::Now() - head_start;
  } else if (embedding_table.GetQuantization() != nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(
        QuantizedScaleHooks().OnLoaded(embedding_name, embedding_table));
    if (tie_word_embeddings && has_head_override) {
      // Pin the pre-quantized tied head so cache eviction cannot reload and
      // re-quantize it under `options.weight_quantization`.
      LRT_TENSOR_RETURN_IF_ERROR(weights.Set(embedding_name, embedding_table));
    }
  }
  return quantize_head;
}

absl::Status ValidateCreateArgs(absl::string_view model_name,
                                const RuntimeOptions& options,
                                const void* backend) {
  if (backend == nullptr) {
    return absl::InvalidArgumentError(
        absl::StrCat(model_name, " runtime needs a backend"));
  }
  if (options.max_seq_len <= 0) {
    return absl::InvalidArgumentError("max_seq_len must be positive");
  }
  if (options.prefill_chunk_size < 0) {
    return absl::InvalidArgumentError("prefill_chunk_size must be >= 0");
  }
  for (const int bucket : options.prefill_buckets) {
    if (bucket <= 0 || bucket > options.max_seq_len) {
      return absl::InvalidArgumentError(absl::StrCat(
          "prefill bucket ", bucket, " must be in [1, max_seq_len (",
          options.max_seq_len, ")]"));
    }
  }
  auto is_valid_q4_block_size = [](int block_size) {
    return block_size == 0 || block_size == 32 || block_size == 64 ||
           block_size == 128 || block_size == 256;
  };
  if (!is_valid_q4_block_size(options.q4_block_size)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "invalid q4_block_size ", options.q4_block_size,
        "; expected 0 (default) or one of {32, 64, 128, 256}"));
  }
  if (!is_valid_q4_block_size(options.moe_q4_block_size)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "invalid moe_q4_block_size ", options.moe_q4_block_size,
        "; expected 0 (default) or one of {32, 64, 128, 256}"));
  }
  return absl::OkStatus();
}

std::vector<int> ResolvePrefillBuckets(const RuntimeOptions& options,
                                       absl::Span<const int> default_buckets) {
  std::vector<int> buckets = options.prefill_buckets;
  if (buckets.empty() && options.prefill_chunk_size > 0) {
    buckets.push_back(options.prefill_chunk_size);
  }
  if (buckets.empty() && !default_buckets.empty()) {
    std::vector<int> defaults(default_buckets.begin(), default_buckets.end());
    if (const char* env = std::getenv("LRT_PREFILL_BUCKETS");
        env != nullptr && env[0] != '\0') {
      defaults.clear();
      for (const absl::string_view item : absl::StrSplit(env, ',')) {
        int bucket = 0;
        if (absl::SimpleAtoi(item, &bucket) && bucket > 0) {
          defaults.push_back(bucket);
        } else if (item != "exact") {
          ABSL_LOG(WARNING)
              << "Ignoring LRT_PREFILL_BUCKETS entry '" << item << "'";
        }
      }
    }
    for (const int bucket : defaults) {
      if (bucket <= options.max_seq_len) buckets.push_back(bucket);
    }
  }
  std::sort(buckets.begin(), buckets.end(), std::greater<int>());
  buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
  return buckets;
}

namespace {

bool IsWideCpuDecoder(absl::string_view backend_name, int hidden_size) {
  return (backend_name == "xnnpack" || backend_name == "ynnpack") &&
         hidden_size >= kWideCpuDecoderHiddenSize;
}

}  // namespace

std::vector<int> CapCpuPrefillBuckets(std::vector<int> buckets,
                                      absl::string_view backend_name,
                                      int hidden_size) {
  if (!IsWideCpuDecoder(backend_name, hidden_size)) return buckets;
  for (int& bucket : buckets) {
    bucket = std::min(bucket, kMaxWideCpuPrefillBucket);
  }
  buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
  return buckets;
}

int CapCpuPrefillChunkSize(int chunk_size, absl::string_view backend_name,
                           int hidden_size) {
  if (!IsWideCpuDecoder(backend_name, hidden_size)) return chunk_size;
  return std::min(chunk_size, kMaxWideCpuPrefillBucket);
}

int ResolveBucketedPrefillMaxTokens(const RuntimeOptions& options,
                                    bool has_defaults, int default_max_tokens) {
  if (!has_defaults || !options.prefill_buckets.empty() ||
      options.prefill_chunk_size > 0 ||
      options.bucketed_prefill_max_tokens > 0) {
    return options.bucketed_prefill_max_tokens;
  }
  int max_tokens = default_max_tokens;
  if (const char* env = std::getenv("LRT_PREFILL_BUCKETED_MAX_TOKENS");
      env != nullptr && env[0] != '\0' && !absl::SimpleAtoi(env, &max_tokens)) {
    ABSL_LOG(WARNING) << "Ignoring LRT_PREFILL_BUCKETED_MAX_TOKENS='" << env
                      << "'";
    max_tokens = default_max_tokens;
  }
  return max_tokens;
}

bool LayoutSupportsTruncate(const DecoderLayout& layout) {
  for (const LayerStateSpec& spec : layout.layers) {
    if (spec.IsNone()) continue;
    if (!spec.IsKvCache() || spec.sliding_window > 0) return false;
  }
  return true;
}

bool LayoutAllowsDroppedDecodeStep(const DecoderLayout& layout) {
  // `ring_buffer_spare_slot` provides a single extra slot beyond the sliding
  // window, which is safe strictly because `kMaxDeferredSteps == 2` caps
  // lookahead to at most 1 extra dropped step.
  static_assert(ForwardPass::kMaxDeferredSteps == 2,
                "More than 1 lookahead step would need extra ring-buffer "
                "spare slots to avoid overwriting active sliding-window "
                "tokens.");
  for (const LayerStateSpec& spec : layout.layers) {
    if (spec.IsNone()) continue;
    if (!spec.IsKvCache()) return false;
    if (spec.sliding_window > 0 && !spec.ring_buffer_spare_slot) return false;
  }
  return true;
}

absl::Status FormatMissingWeightsError(absl::string_view model_name,
                                       absl::string_view source,
                                       size_t expected_size,
                                       absl::Span<const std::string> missing) {
  return absl::NotFoundError(absl::StrCat(
      source, " is missing ", missing.size(), " of ", expected_size, " ",
      model_name, " decoder tensors, e.g. ",
      absl::StrJoin(missing.first(std::min<size_t>(missing.size(), 5)), ", ")));
}

absl::StatusOr<LoadedCheckpoint> LoadCheckpoint(
    absl::string_view model_name, const RuntimeOptions& options,
    ExpectedWeightsFn expected_fn, NameMappingFn safetensor_mapping_fn,
    NameMappingFn gguf_mapping_fn, bool native_subblock_quantization,
    bool native_subblock_stacked_experts) {
  using ::litert::tensor::examples::LazyTensorMapping;
  using ::litert::tensor::examples::SafetensorLoader;
  LoadedCheckpoint loaded;
  auto check_complete =
      [&](const absl::flat_hash_map<std::string, std::string>& name_mapping,
          absl::string_view source) -> absl::Status {
    LRT_TENSOR_ASSIGN_OR_RETURN(const WeightMap expected,
                                expected_fn(name_mapping));
    const std::vector<std::string> missing = expected.Missing(name_mapping);
    if (missing.empty()) return absl::OkStatus();
    return FormatMissingWeightsError(model_name, source, expected.size(),
                                     missing);
  };
  const std::string resolved_gguf_path =
      ResolveGgufFile(options.model_dir, options.gguf_path);
  if (resolved_gguf_path.empty()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(SafetensorLoader loader,
                                SafetensorLoader::Load(options.model_dir));
    const absl::flat_hash_map<std::string, std::string> name_mapping =
        safetensor_mapping_fn(loader.GetTensorNames());
    if (name_mapping.empty()) {
      return absl::NotFoundError(absl::StrCat(
          "No ", model_name, " text decoder tensors in ", options.model_dir));
    }
    LRT_TENSOR_RETURN_IF_ERROR(check_complete(name_mapping, options.model_dir));
    loaded.num_tensors = name_mapping.size();
    loaded.weights = LazyTensorMapping(name_mapping, std::move(loader));
  }
  loaded.is_gguf = !resolved_gguf_path.empty();
  if (loaded.is_gguf) {
    LRT_TENSOR_ASSIGN_OR_RETURN(std::unique_ptr<GgufLoader> gguf_loader,
                                GgufLoader::Load(resolved_gguf_path));
    gguf_loader->SetLazyQuantizedMatrices(true);
    gguf_loader->SetNativeSubblockQuantization(native_subblock_quantization);
    gguf_loader->SetNativeSubblockStackedExperts(
        native_subblock_stacked_experts);
    const absl::flat_hash_map<std::string, std::string> name_mapping =
        gguf_mapping_fn(gguf_loader->GetTensorNames());
    if (name_mapping.empty()) {
      return absl::NotFoundError(absl::StrCat("No ", model_name,
                                              " text decoder tensors in GGUF ",
                                              resolved_gguf_path));
    }
    LRT_TENSOR_RETURN_IF_ERROR(
        check_complete(name_mapping, resolved_gguf_path));
    loaded.num_tensors = name_mapping.size();
    std::shared_ptr<GgufLoader> shared_loader = std::move(gguf_loader);
    loaded.gguf_loader = shared_loader;
    loaded.gguf_graph_to_checkpoint.reserve(name_mapping.size());
    for (const auto& [checkpoint_name, graph_name] : name_mapping) {
      loaded.gguf_graph_to_checkpoint.emplace(graph_name, checkpoint_name);
    }
    auto skip_weight_data =
        std::make_shared<std::function<bool(absl::string_view)>>();
    loaded.skip_weight_data = skip_weight_data;
    loaded.weights = LazyTensorMapping(
        name_mapping,
        [shared_loader, skip_weight_data, checkpoint_to_graph = name_mapping](
            absl::string_view checkpoint_name) -> absl::StatusOr<TensorHandle> {
          if (skip_weight_data != nullptr && *skip_weight_data) {
            if (auto it = checkpoint_to_graph.find(checkpoint_name);
                it != checkpoint_to_graph.end() &&
                (*skip_weight_data)(it->second)) {
              return shared_loader->LoadTensorMetadataOnly(checkpoint_name);
            }
          }
          return shared_loader->LoadTensor(checkpoint_name);
        });
  }
  loaded.source_label = loaded.is_gguf ? resolved_gguf_path : options.model_dir;
  return loaded;
}

void InitHostCaches(const DecoderLayout& layout, int max_seq_len,
                    std::vector<std::vector<float>>* key_caches,
                    std::vector<std::vector<float>>* value_caches,
                    std::vector<std::vector<float>>* conv_states,
                    std::vector<std::vector<float>>* recurrent_states) {
  const int num_layers = layout.num_layers();
  key_caches->resize(num_layers);
  value_caches->resize(num_layers);
  conv_states->resize(num_layers);
  recurrent_states->resize(num_layers);
  for (int l = 0; l < num_layers; ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (spec.IsKvCache()) {
      const int cap_l = spec.EffectiveCacheLen(max_seq_len);
      (*key_caches)[l].assign(spec.KvCacheSize(cap_l), 0.0f);
      (*value_caches)[l].assign(spec.ValueCacheSize(cap_l), 0.0f);
    } else if (!spec.IsNone()) {
      if (spec.HasConvState()) {
        (*conv_states)[l].assign(spec.ConvStateSize(), 0.0f);
      }
      if (spec.HasRecurrentState()) {
        (*recurrent_states)[l].assign(spec.RecurrentStateSize(), 0.0f);
      }
    }
  }
}

void ResetHostCaches(const DecoderLayout& layout,
                     std::vector<std::vector<float>>* key_caches,
                     std::vector<std::vector<float>>* value_caches,
                     std::vector<std::vector<float>>* conv_states,
                     std::vector<std::vector<float>>* recurrent_states) {
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    std::fill((*key_caches)[l].begin(), (*key_caches)[l].end(), 0.0f);
    std::fill((*value_caches)[l].begin(), (*value_caches)[l].end(), 0.0f);
    if (spec.HasConvState()) {
      (*conv_states)[l].assign(spec.ConvStateSize(), 0.0f);
    } else {
      (*conv_states)[l].clear();
    }
    if (spec.HasRecurrentState()) {
      (*recurrent_states)[l].assign(spec.RecurrentStateSize(), 0.0f);
    } else {
      (*recurrent_states)[l].clear();
    }
  }
}

absl::StatusOr<std::vector<int>> TokenizeText(Tokenizer* tokenizer,
                                              int vocab_size,
                                              absl::string_view text) {
  if (tokenizer == nullptr) {
    std::vector<int> ids;
    ids.reserve(text.size());
    const int mod = std::max(1, vocab_size - 1);
    for (unsigned char c : text) {
      ids.push_back(1 + (static_cast<int>(c) % mod));
    }
    if (ids.empty()) ids.push_back(1);
    return ids;
  }
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  const std::vector<int32_t> encoded = tokenizer->Encode(std::string(text));
  return std::vector<int>(encoded.begin(), encoded.end());
#else
  return absl::UnimplementedError("tokenizers_cpp is disabled in this build");
#endif
}

absl::StatusOr<std::string> DetokenizeTokens(Tokenizer* tokenizer,
                                             absl::Span<const int> tokens) {
  if (tokenizer == nullptr) {
    return absl::StrJoin(tokens, " ");
  }
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
  const std::vector<int32_t> ids(tokens.begin(), tokens.end());
  return tokenizer->Decode(ids);
#else
  return absl::UnimplementedError("tokenizers_cpp is disabled in this build");
#endif
}

namespace {

void RecordHostRowIo(HostRowIoBucket* io, size_t num_rows, uint64_t row_bytes,
                     size_t cols, absl::Time start) {
  if (io == nullptr) return;
  const int64_t elapsed_us =
      std::max<int64_t>(0, absl::ToInt64Microseconds(absl::Now() - start));
  ++io->calls;
  io->rows += num_rows;
  io->source_bytes += num_rows * row_bytes;
  io->output_bytes +=
      static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(cols) *
      sizeof(float);
  io->wall_us += elapsed_us;
  io->max_call_us = std::max(io->max_call_us, elapsed_us);
}

uint64_t EstimateTableRowBytes(const TensorHandle& table, int hidden_size) {
  if (const std::shared_ptr<Buffer> buf = table.GetBufferPtr();
      buf != nullptr) {
    if (std::optional<uint64_t> tflite_bytes = TryGetTfliteSourceRowBytes(*buf);
        tflite_bytes.has_value()) {
      return *tflite_bytes;
    }
    if (std::optional<uint64_t> gguf_bytes = TryGetGgufSourceRowBytes(*buf);
        gguf_bytes.has_value()) {
      return *gguf_bytes;
    }
  }
  return (static_cast<uint64_t>(hidden_size) *
              static_cast<uint64_t>(BitSize(table.GetType())) +
          7) /
         8;
}

absl::Status EmbedTokensInto(const TensorHandle& embedding_table,
                             int vocab_size, int hidden_size,
                             absl::Span<const int> tokens,
                             std::vector<float>* embedded,
                             HostRowIoBucket* io_stats = nullptr) {
  const size_t total = tokens.size() * static_cast<size_t>(hidden_size);
  embedded->resize(total);
  for (const int token : tokens) {
    if (token < 0 || token >= vocab_size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "token ", token, " is outside the vocabulary (", vocab_size, ")"));
    }
  }
  if (tokens.empty()) return absl::OkStatus();
  const absl::Time io_start =
      io_stats != nullptr ? absl::Now() : absl::InfinitePast();
  const auto record_io = [&]() {
    if (io_stats == nullptr) return;
    RecordHostRowIo(io_stats, tokens.size(),
                    EstimateTableRowBytes(embedding_table, hidden_size),
                    hidden_size, io_start);
  };
  if (tokens.size() >= 16 && total >= 65536) {
    if (absl::StatusOr<Buffer&> buf = embedding_table.GetBuffer(); buf.ok()) {
      Buffer& buffer = *buf;
      if (buffer.TryReadRowAsFp32(
              tokens[0], absl::MakeSpan(*embedded).subspan(0, hidden_size))) {
        std::atomic<bool> failed{false};
        ParallelFor(
            tokens.size() - 1, /*min_grain=*/16,
            [&](size_t begin, size_t end) {
              for (size_t idx = begin; idx < end; ++idx) {
                if (failed.load(std::memory_order_relaxed)) return;
                const size_t i = idx + 1;
                if (!buffer.TryReadRowAsFp32(
                        tokens[i], absl::MakeSpan(*embedded).subspan(
                                       i * hidden_size, hidden_size))) {
                  failed.store(true, std::memory_order_relaxed);
                  return;
                }
              }
            },
            /*max_threads=*/8);
        if (!failed.load(std::memory_order_relaxed)) {
          record_io();
          return absl::OkStatus();
        }
      }
    }
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    LRT_TENSOR_RETURN_IF_ERROR(LookupEmbeddingRow(
        embedding_table, tokens[i],
        absl::MakeSpan(*embedded).subspan(i * hidden_size, hidden_size)));
  }
  record_io();
  return absl::OkStatus();
}

absl::Status EmbedTokensFromGgufInto(const GgufRowReader& reader,
                                     int vocab_size, int hidden_size,
                                     absl::Span<const int> tokens,
                                     std::vector<float>* embedded,
                                     HostRowIoBucket* io_stats = nullptr) {
  const size_t total = tokens.size() * static_cast<size_t>(hidden_size);
  embedded->resize(total);
  for (const int token : tokens) {
    if (token < 0 || token >= vocab_size) {
      return absl::InvalidArgumentError(absl::StrCat(
          "token ", token, " is outside the vocabulary (", vocab_size, ")"));
    }
  }
  if (tokens.empty()) return absl::OkStatus();
  const absl::Time io_start =
      io_stats != nullptr ? absl::Now() : absl::InfinitePast();
  if (tokens.size() >= 16 && total >= 65536) {
    absl::Mutex err_mu;
    absl::Status first_err;
    std::atomic<bool> failed{false};
    ParallelFor(
        tokens.size(), /*min_grain=*/16,
        [&](size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            if (failed.load(std::memory_order_relaxed)) return;
            absl::Status s =
                reader.ReadRow(tokens[i], absl::MakeSpan(*embedded).subspan(
                                              i * hidden_size, hidden_size));
            if (!s.ok()) {
              absl::MutexLock lock(err_mu);
              if (first_err.ok()) first_err = std::move(s);
              failed.store(true, std::memory_order_relaxed);
              return;
            }
          }
        },
        /*max_threads=*/8);
    if (first_err.ok()) {
      RecordHostRowIo(io_stats, tokens.size(), reader.row_bytes(), hidden_size,
                      io_start);
    }
    return first_err;
  }
  for (size_t i = 0; i < tokens.size(); ++i) {
    LRT_TENSOR_RETURN_IF_ERROR(reader.ReadRow(
        tokens[i],
        absl::MakeSpan(*embedded).subspan(i * hidden_size, hidden_size)));
  }
  RecordHostRowIo(io_stats, tokens.size(), reader.row_bytes(), hidden_size,
                  io_start);
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<std::vector<float>> EmbedTokens(
    const TensorHandle& embedding_table, int vocab_size, int hidden_size,
    absl::Span<const int> tokens, const GgufRowReader* embedding_gguf_reader,
    HostRowIoBucket* io_stats) {
  std::vector<float> embedded;
  if (embedding_gguf_reader != nullptr && embedding_gguf_reader->valid()) {
    LRT_TENSOR_RETURN_IF_ERROR(EmbedTokensFromGgufInto(
        *embedding_gguf_reader, vocab_size, hidden_size, tokens, &embedded,
        io_stats));
  } else {
    LRT_TENSOR_RETURN_IF_ERROR(EmbedTokensInto(
        embedding_table, vocab_size, hidden_size, tokens, &embedded, io_stats));
  }
  return embedded;
}

absl::Status StoreSequenceState(
    const DecoderLayout& layout, int max_seq_len, int seq_len,
    bool supports_device_state, ForwardOutputs* outputs, int* position,
    std::vector<std::vector<float>>* key_caches,
    std::vector<std::vector<float>>* value_caches,
    std::vector<std::vector<float>>* conv_states,
    std::vector<std::vector<float>>* recurrent_states) {
  if (supports_device_state) {
    *position += seq_len;
    return absl::OkStatus();
  }
  const size_t num_layers = static_cast<size_t>(layout.num_layers());
  if (outputs->keys.size() != num_layers ||
      outputs->values.size() != num_layers ||
      outputs->conv_states.size() != num_layers ||
      outputs->recurrent_states.size() != num_layers) {
    return absl::InvalidArgumentError(absl::StrCat(
        "StoreState: output state vector sizes (", outputs->keys.size(), ", ",
        outputs->values.size(), ", ", outputs->conv_states.size(), ", ",
        outputs->recurrent_states.size(), ") must all equal num_layers (",
        num_layers, ")"));
  }
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (spec.IsNone()) continue;
    if (spec.IsKvCache()) {
      const size_t expected_k = static_cast<size_t>(spec.KvCacheSize(seq_len));
      const size_t expected_v =
          static_cast<size_t>(spec.ValueCacheSize(seq_len));
      if (outputs->keys[l].size() != expected_k ||
          outputs->values[l].size() != expected_v) {
        return absl::InvalidArgumentError(absl::StrCat(
            "StoreState: layer ", l, " key/value output size (",
            outputs->keys[l].size(), ", ", outputs->values[l].size(),
            ") != expected (", expected_k, ", ", expected_v, ")"));
      }
      const int cap_l = spec.EffectiveCacheLen(max_seq_len);
      if (cap_l <= 0) continue;
      const size_t head_dim = spec.head_dim;
      for (int h = 0; h < spec.num_kv_heads; ++h) {
        for (int t = 0; t < seq_len; ++t) {
          const int slot = spec.RingBufferSlot(*position + t, cap_l);
          const size_t src = (static_cast<size_t>(h) * seq_len + t) * head_dim;
          const size_t dst = (static_cast<size_t>(h) * cap_l + slot) * head_dim;
          std::copy_n(outputs->keys[l].begin() + src, head_dim,
                      (*key_caches)[l].begin() + dst);
        }
      }
      const int v_heads = spec.EffectiveValueNumKvHeads();
      for (int h = 0; h < v_heads; ++h) {
        for (int t = 0; t < seq_len; ++t) {
          const int slot = spec.RingBufferSlot(*position + t, cap_l);
          const size_t src = (static_cast<size_t>(h) * seq_len + t) * head_dim;
          const size_t dst = (static_cast<size_t>(h) * cap_l + slot) * head_dim;
          std::copy_n(outputs->values[l].begin() + src, head_dim,
                      (*value_caches)[l].begin() + dst);
        }
      }
    } else {
      (*conv_states)[l] = std::move(outputs->conv_states[l]);
      (*recurrent_states)[l] = std::move(outputs->recurrent_states[l]);
    }
  }
  *position += seq_len;
  return absl::OkStatus();
}

absl::StatusOr<ForwardOutputs> RunCachedForwardStep(
    ForwardPass* pass, const DecoderLayout& layout,
    const TensorHandle& embedding_table, int max_seq_len,
    bool supports_device_token_embedding, bool supports_device_mask_and_rope,
    bool supports_device_state, absl::Span<const int> chunk,
    bool last_token_logits_only, bool sample_argmax_only, bool skip_logits,
    int* position, std::vector<std::vector<float>>* key_caches,
    std::vector<std::vector<float>>* value_caches,
    std::vector<std::vector<float>>* conv_states,
    std::vector<std::vector<float>>* recurrent_states,
    CachedStepScratch* scratch, const TensorHandle& per_layer_embedding_table,
    int per_layer_vocab_size, const GgufRowReader* per_layer_gguf_reader,
    const GgufRowReader* embedding_gguf_reader, int sample_top_k,
    PerLayerInputProvider* per_layer_input_provider,
    HostRowIoStats* host_row_io) {
  const int chunk_len = static_cast<int>(chunk.size());
  for (const int token : chunk) {
    if (token < 0 || token >= layout.vocab_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("token ", token, " is outside the vocabulary (",
                       layout.vocab_size, ")"));
    }
  }
  // Reuse caller-owned scratch buffers so decode steps avoid per-step heap
  // churn and keep external input pointers stable across `pass->Run` calls,
  // while releasing peak capacity when the runtime is destroyed.
  CachedStepScratch local_scratch;
  CachedStepScratch& buf = scratch != nullptr ? *scratch : local_scratch;
  std::vector<float>& embedded = buf.embedded;
  std::vector<float>& per_layer_inputs = buf.per_layer_inputs;
  MaskAndRopeTables& tables = buf.tables;
  embedded.clear();
  per_layer_inputs.clear();
  if (layout.HasPerLayerInputs() && per_layer_input_provider != nullptr) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        per_layer_inputs, per_layer_input_provider->Compute(*position, chunk));
    LRT_TENSOR_RETURN_IF_ERROR(ValidateProvidedPerLayerInputs(
        per_layer_inputs, chunk.size(), layout.TotalPerLayerInputDim()));
  }
  if (!supports_device_token_embedding) {
    HostRowIoBucket* emb_io =
        host_row_io != nullptr ? &host_row_io->embedding : nullptr;
    if (embedding_gguf_reader != nullptr && embedding_gguf_reader->valid()) {
      LRT_TENSOR_RETURN_IF_ERROR(EmbedTokensFromGgufInto(
          *embedding_gguf_reader, layout.vocab_size, layout.hidden_size, chunk,
          &embedded, emb_io));
    } else {
      LRT_TENSOR_RETURN_IF_ERROR(
          EmbedTokensInto(embedding_table, layout.vocab_size,
                          layout.hidden_size, chunk, &embedded, emb_io));
    }
    if (layout.HasPerLayerInputs() && per_layer_input_provider == nullptr) {
      HostRowIoBucket* ple_io =
          host_row_io != nullptr ? &host_row_io->per_layer : nullptr;
      if (per_layer_gguf_reader != nullptr && per_layer_gguf_reader->valid()) {
        LRT_TENSOR_RETURN_IF_ERROR(EmbedTokensFromGgufInto(
            *per_layer_gguf_reader, per_layer_vocab_size,
            layout.TotalPerLayerInputDim(), chunk, &per_layer_inputs, ple_io));
      } else if (per_layer_embedding_table.GetStatus().ok()) {
        LRT_TENSOR_RETURN_IF_ERROR(EmbedTokensInto(
            per_layer_embedding_table, per_layer_vocab_size,
            layout.TotalPerLayerInputDim(), chunk, &per_layer_inputs, ple_io));
      }
    }
  }
  if (!supports_device_mask_and_rope) {
    FillMaskAndRopeTables(layout, *position, chunk_len, max_seq_len, &tables);
  } else {
    tables.attention_mask.clear();
    tables.rope_cos.clear();
    tables.rope_sin.clear();
    tables.local_attention_mask.clear();
    tables.local_rope_cos.clear();
    tables.local_rope_sin.clear();
  }

  ForwardInputs inputs;
  inputs.token_ids = chunk;
  inputs.embedded_input = embedded;
  inputs.attention_mask = tables.attention_mask;
  inputs.rope_cos = tables.rope_cos;
  inputs.rope_sin = tables.rope_sin;
  inputs.local_attention_mask = tables.local_attention_mask;
  inputs.local_rope_cos = tables.local_rope_cos;
  inputs.local_rope_sin = tables.local_rope_sin;
  inputs.per_layer_inputs = per_layer_inputs;
  inputs.start_pos = *position;
  inputs.last_token_logits_only = last_token_logits_only;
  inputs.sample_argmax_only = sample_argmax_only;
  inputs.sample_top_k = sample_top_k;
  inputs.skip_logits = skip_logits;
  if (!supports_device_state) {
    const int num_layers = layout.num_layers();
    inputs.key_caches.reserve(num_layers);
    inputs.value_caches.reserve(num_layers);
    inputs.conv_states.reserve(num_layers);
    inputs.recurrent_states.reserve(num_layers);
    for (int l = 0; l < num_layers; ++l) {
      inputs.key_caches.emplace_back((*key_caches)[l]);
      inputs.value_caches.emplace_back((*value_caches)[l]);
      inputs.conv_states.emplace_back((*conv_states)[l]);
      inputs.recurrent_states.emplace_back((*recurrent_states)[l]);
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(ForwardOutputs outputs, pass->Run(inputs));
  LRT_TENSOR_RETURN_IF_ERROR(StoreSequenceState(
      layout, max_seq_len, chunk_len, supports_device_state, &outputs, position,
      key_caches, value_caches, conv_states, recurrent_states));
  return outputs;
}

absl::StatusOr<ForwardOutputs> RunUncachedPrefillStep(
    ForwardPass* pass, const DecoderLayout& layout,
    const TensorHandle& embedding_table, int max_seq_len,
    bool supports_device_token_embedding, bool supports_device_mask_and_rope,
    bool supports_device_state, absl::Span<const int> tokens,
    bool last_token_logits_only, bool sample_argmax_only, bool skip_logits,
    int* position, std::vector<std::vector<float>>* key_caches,
    std::vector<std::vector<float>>* value_caches,
    std::vector<std::vector<float>>* conv_states,
    std::vector<std::vector<float>>* recurrent_states,
    const TensorHandle& per_layer_embedding_table, int per_layer_vocab_size,
    const GgufRowReader* per_layer_gguf_reader,
    const GgufRowReader* embedding_gguf_reader, int sample_top_k,
    PerLayerInputProvider* per_layer_input_provider,
    HostRowIoStats* host_row_io) {
  const int seq_len = static_cast<int>(tokens.size());
  for (const int token : tokens) {
    if (token < 0 || token >= layout.vocab_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("token ", token, " is outside the vocabulary (",
                       layout.vocab_size, ")"));
    }
  }
  thread_local std::vector<float> embedded;
  thread_local std::vector<float> per_layer_inputs;
  thread_local MaskAndRopeTables tables;
  embedded.clear();
  per_layer_inputs.clear();
  if (layout.HasPerLayerInputs() && per_layer_input_provider != nullptr) {
    LRT_TENSOR_ASSIGN_OR_RETURN(per_layer_inputs,
                                per_layer_input_provider->Compute(0, tokens));
    LRT_TENSOR_RETURN_IF_ERROR(ValidateProvidedPerLayerInputs(
        per_layer_inputs, tokens.size(), layout.TotalPerLayerInputDim()));
  }
  const bool timing =
      seq_len > 1 && std::getenv("LRT_DECODE_TIMING") != nullptr;
  const absl::Time t0 = timing ? absl::Now() : absl::InfinitePast();
  if (!supports_device_token_embedding) {
    HostRowIoBucket* emb_io =
        host_row_io != nullptr ? &host_row_io->embedding : nullptr;
    if (embedding_gguf_reader != nullptr && embedding_gguf_reader->valid()) {
      LRT_TENSOR_RETURN_IF_ERROR(EmbedTokensFromGgufInto(
          *embedding_gguf_reader, layout.vocab_size, layout.hidden_size, tokens,
          &embedded, emb_io));
    } else {
      LRT_TENSOR_RETURN_IF_ERROR(
          EmbedTokensInto(embedding_table, layout.vocab_size,
                          layout.hidden_size, tokens, &embedded, emb_io));
    }
    if (layout.HasPerLayerInputs() && per_layer_input_provider == nullptr) {
      HostRowIoBucket* ple_io =
          host_row_io != nullptr ? &host_row_io->per_layer : nullptr;
      if (per_layer_gguf_reader != nullptr && per_layer_gguf_reader->valid()) {
        LRT_TENSOR_RETURN_IF_ERROR(EmbedTokensFromGgufInto(
            *per_layer_gguf_reader, per_layer_vocab_size,
            layout.TotalPerLayerInputDim(), tokens, &per_layer_inputs, ple_io));
      } else if (per_layer_embedding_table.GetStatus().ok()) {
        LRT_TENSOR_RETURN_IF_ERROR(EmbedTokensInto(
            per_layer_embedding_table, per_layer_vocab_size,
            layout.TotalPerLayerInputDim(), tokens, &per_layer_inputs, ple_io));
      }
    }
  }
  const absl::Time t_embed = timing ? absl::Now() : absl::InfinitePast();
  if (!supports_device_mask_and_rope) {
    FillMaskAndRopeTables(layout, /*start_pos=*/0, seq_len, /*cache_len=*/0,
                          &tables);
  } else {
    tables.attention_mask.clear();
    tables.rope_cos.clear();
    tables.rope_sin.clear();
    tables.local_attention_mask.clear();
    tables.local_rope_cos.clear();
    tables.local_rope_sin.clear();
  }
  if (timing) {
    const absl::Time t_mask = absl::Now();
    ABSL_LOG(WARNING) << "LRT_PREFILL_PREP seq_len=" << seq_len << " embed_ms="
                      << absl::ToDoubleMilliseconds(t_embed - t0)
                      << " mask_rope_ms="
                      << absl::ToDoubleMilliseconds(t_mask - t_embed);
  }
  ForwardInputs inputs;
  inputs.token_ids = tokens;
  inputs.embedded_input = embedded;
  inputs.attention_mask = tables.attention_mask;
  inputs.rope_cos = tables.rope_cos;
  inputs.rope_sin = tables.rope_sin;
  inputs.local_attention_mask = tables.local_attention_mask;
  inputs.local_rope_cos = tables.local_rope_cos;
  inputs.local_rope_sin = tables.local_rope_sin;
  inputs.per_layer_inputs = per_layer_inputs;
  inputs.start_pos = 0;
  inputs.last_token_logits_only = last_token_logits_only;
  inputs.sample_argmax_only = sample_argmax_only;
  inputs.sample_top_k = sample_top_k;
  inputs.skip_logits = skip_logits;
  LRT_TENSOR_ASSIGN_OR_RETURN(ForwardOutputs outputs, pass->Run(inputs));
  LRT_TENSOR_RETURN_IF_ERROR(StoreSequenceState(
      layout, max_seq_len, seq_len, supports_device_state, &outputs, position,
      key_caches, value_caches, conv_states, recurrent_states));
  return outputs;
}

absl::StatusOr<std::vector<int>> ValidateAndBuildBenchmarkPrompt(
    const BenchmarkOptions& options, int max_seq_len, int vocab_size) {
  if (options.prefill_tokens <= 0) {
    return absl::InvalidArgumentError("prefill_tokens must be positive");
  }
  if (options.decode_steps < 0) {
    return absl::InvalidArgumentError("decode_steps must be non-negative");
  }
  if (options.num_runs <= 0) {
    return absl::InvalidArgumentError("num_runs must be positive");
  }
  if (options.prefill_tokens > max_seq_len ||
      options.decode_steps > max_seq_len - options.prefill_tokens) {
    return absl::InvalidArgumentError(absl::StrCat(
        "prefill_tokens (", options.prefill_tokens, ") + decode_steps (",
        options.decode_steps, ") exceeds max_seq_len (", max_seq_len, ")"));
  }

  std::vector<int> prompt(options.prefill_tokens);
  if (!options.prompt_tokens.empty()) {
    for (int i = 0; i < options.prefill_tokens; ++i) {
      prompt[i] = options.prompt_tokens[i % options.prompt_tokens.size()];
    }
  } else {
    const int64_t mod =
        std::max<int64_t>(1, static_cast<int64_t>(vocab_size) - 1);
    for (int i = 0; i < options.prefill_tokens; ++i) {
      prompt[i] =
          static_cast<int>(1 + ((static_cast<int64_t>(i) * 7 + 3) % mod));
    }
  }
  return prompt;
}

BenchmarkMetrics FinalizeBenchmarkMetrics(
    const BenchmarkOptions& options, const DecoderLayout& layout,
    absl::string_view backend_name, bool is_gguf,
    WeightQuantization weight_quantization, bool quantize_tied_head,
    bool low_memory, int max_seq_len, double prefill_compile_ms,
    double decode_compile_ms, absl::Span<const double> prefill_ms_samples,
    absl::Span<const double> decode_step_ms_samples,
    std::vector<int> generated_tokens, bool is_tflite,
    std::vector<MemorySnapshot> memory_stages) {
  BenchmarkMetrics metrics;
  metrics.backend = std::string(backend_name);
  metrics.weights_mode =
      is_gguf
          ? "gguf"
          : (is_tflite
                 ? "tflite_qat"
                 : std::string(WeightQuantizationName(weight_quantization)));
  metrics.quantize_tied_head = quantize_tied_head;
  metrics.low_memory = low_memory;
  metrics.num_layers = layout.num_layers();
  metrics.hidden_size = layout.hidden_size;
  metrics.vocab_size = layout.vocab_size;
  metrics.prefill_tokens = options.prefill_tokens;
  metrics.decode_steps = options.decode_steps;
  metrics.max_seq_len = max_seq_len;
  metrics.num_runs = options.num_runs;
  metrics.prefill_compile_ms = prefill_compile_ms;
  metrics.decode_compile_ms = decode_compile_ms;

  std::vector<double> prefill_vec(prefill_ms_samples.begin(),
                                  prefill_ms_samples.end());
  metrics.prefill_median_ms = Percentile(prefill_vec, 0.50);
  double prefill_sum = 0.0;
  for (double v : prefill_ms_samples) prefill_sum += v;
  metrics.prefill_mean_ms =
      prefill_sum / static_cast<double>(prefill_ms_samples.size());
  metrics.prefill_tok_per_s =
      metrics.prefill_median_ms > 0.0
          ? (options.prefill_tokens * 1000.0) / metrics.prefill_median_ms
          : 0.0;
  metrics.ttft_ms = metrics.prefill_median_ms;

  if (!decode_step_ms_samples.empty()) {
    std::vector<double> decode_vec(decode_step_ms_samples.begin(),
                                   decode_step_ms_samples.end());
    metrics.decode_median_ms_per_tok = Percentile(decode_vec, 0.50);
    metrics.decode_p90_ms_per_tok = Percentile(decode_vec, 0.90);
    metrics.decode_p99_ms_per_tok = Percentile(decode_vec, 0.99);
    double decode_sum = 0.0;
    for (double v : decode_step_ms_samples) decode_sum += v;
    metrics.decode_mean_ms_per_tok =
        decode_sum / static_cast<double>(decode_step_ms_samples.size());
    metrics.decode_tok_per_s = metrics.decode_median_ms_per_tok > 0.0
                                   ? 1000.0 / metrics.decode_median_ms_per_tok
                                   : 0.0;
  }
  metrics.peak_rss_bytes = GetPeakRssBytes();
  metrics.phys_footprint_bytes = GetPhysFootprintBytes();
  metrics.peak_phys_footprint_bytes =
      std::max(GetPeakPhysFootprintBytes(), metrics.phys_footprint_bytes);
  for (const MemorySnapshot& snapshot : memory_stages) {
    metrics.peak_rss_bytes = std::max(
        metrics.peak_rss_bytes,
        std::max(snapshot.peak_rss_bytes, snapshot.rss_bytes));
    metrics.peak_phys_footprint_bytes = std::max(
        metrics.peak_phys_footprint_bytes, snapshot.phys_footprint_bytes);
    // The `warmup` stage wins; `benchmark_end` is the fallback without warmup.
    if (snapshot.stage == "warmup" ||
        (metrics.steady_rss_bytes == 0 && snapshot.stage == "benchmark_end")) {
      metrics.steady_rss_bytes = snapshot.rss_bytes;
    }
  }
  metrics.memory_stages = std::move(memory_stages);
  metrics.generated_tokens = std::move(generated_tokens);
  return metrics;
}

}  // namespace runtime_internal
}  // namespace litert::tensor::models::common
