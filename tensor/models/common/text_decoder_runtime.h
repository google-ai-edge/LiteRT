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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TEXT_DECODER_RUNTIME_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TEXT_DECODER_RUNTIME_H_

// Model-agnostic text-in / text-out runtime for a decoder on the Tensor API.
//
// `TextDecoderRuntime<ModelTraits>` owns the weights (served lazily from the
// safetensors / GGUF checkpoint through `LazyTensorMapping` with the model's
// checkpoint hooks), the tokenizer (a SentencePiece `tokenizer.model`, else a
// Hugging Face `tokenizer.json`), and the per-sequence state kept on the host
// when the backend does not keep it on device:
//
//   * a fixed-capacity KV cache per attention layer
//     ([num_kv_heads, max_seq_len, head_dim]); the decode graph attends over
//     the whole capacity and an additive mask hides the unused slots, so the
//     decode graph is compiled once and reused for every step;
//   * the conv / recurrent states per linear-attention (SSM) layer.
//
// `Prefill` runs the prompt from the start of a sequence (one graph per prompt
// length), `Decode` appends one token, `Generate` runs greedy decoding until
// an end-of-turn token or `max_new_tokens`, `Benchmark` runs the structured
// performance protocol. The execution backend is injected as a
// `RuntimeBackend<Config>` (`xnnpack_runtime_backend.h`, the ML Drift and
// ExecutionPlan backends of the model).
//
// Everything model-specific comes from `ModelTraits`, which extends the
// `ModelTraits` of `xnnpack_runtime_backend.h` with the checkpoint and
// tokenizer conventions:
//
//   struct MyModelTraits {
//     using Config = ...;
//     // Display name for logs ("Qwen3.5").
//     static constexpr absl::string_view kName = "...";
//     // Parses (and validates) the Hugging Face `config.json`; checks an
//     // in-memory config.
//     static absl::StatusOr<Config> ParseConfig(absl::string_view json);
//     static absl::Status ValidateConfig(const Config&);
//     static DecoderLayout Layout(const Config&);
//     template <class Tag>
//     static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
//         const Config&, TensorMapping&, int seq_len, int cache_len);
//     // Graph name of the [vocab, hidden] embedding table (also the tied
//     // lm_head when `HasTiedLmHead` is true).
//     static absl::string_view EmbeddingTensorName();
//     // Whether `lm_head` shares `EmbeddingTensorName()` rather than a
//     // separate `lm_head.weight` tensor.
//     static bool HasTiedLmHead(const Config&);
//     // Checkpoint name -> graph name over the decoder tensors of a
//     // safetensors / GGUF checkpoint (empty when none match).
//     static absl::flat_hash_map<std::string, std::string>
//     CheckpointNameMapping(absl::Span<const std::string> names);
//     static absl::flat_hash_map<std::string, std::string> GgufNameMapping(
//         absl::Span<const std::string> names);
//     // Register the load-time hooks of each checkpoint kind. Traits that
//     // support per-class quantization or block-size overrides may also define
//     // `RegisterCheckpointHooks(LazyTensorMapping&, const RuntimeOptions&)`,
//     // which takes precedence over the `WeightQuantization` overloads.
//     static void RegisterCheckpointHooks(LazyTensorMapping&,
//                                         WeightQuantization);
//     static void RegisterGgufCheckpointHooks(LazyTensorMapping&,
//                                             const Config&);
//     // Optional: TFLite FlatBuffer / `.litertlm` config + weight mapping
//     // (native QAT weights preserved without requantization). Models may also
//     // expose `InferConfigAndMapTfliteWeights(src)` for single-pass cold
//     // inspection and `EncodeConfigForCache`/`DecodeConfigFromCache` to reuse
//     // cached metadata alongside `weight_cache_path`.
//     static absl::StatusOr<Config> InferConfigFromTflite(
//         const TfliteWeightSource&);
//     static absl::StatusOr<TfliteWeightMapping> MapTfliteWeights(
//         const Config&, const TfliteWeightSource&);
//     static void RegisterTfliteCheckpointHooks(LazyTensorMapping&,
//                                               const Config&);
//     // Optional: whether `kQ4_0` load-time quantization re-quantizes the
//     // GGUF tensor with graph name `name` (default:
//     // `runtime_internal::IsGgufLinearWeight`).
//     static bool IsGgufLinearWeight(absl::string_view name);
//     // Name and shape of every decoder tensor (graph convention); drives
//     // checkpoint completeness checks and synthetic weights.
//     static WeightMap DeclareWeights(const Config&);
//     // Optional: adapts the parsed config to a checkpoint before its
//     // tensors are declared, from the graph names the checkpoint provides
//     // (e.g. to enable an optional feature whose weights are present).
//     static absl::Status ResolveCheckpointConfig(
//         absl::FunctionRef<bool(absl::string_view)> has_tensor, Config*);
//     // Chat template for a single user turn and end-of-turn detection.
//     static std::string FormatUserTurn(absl::string_view message);
//     static bool IsEndOfTurn(int token);
//     // Optional: host provider of `per_layer_inputs` for layouts with
//     // `HasPerLayerInputs()` whose per-layer inputs are not a per-token
//     // table lookup (e.g. hashed n-gram embeddings over the preceding
//     // tokens). It replaces `PerLayerEmbeddingTensorName()` (whose table is
//     // then not loaded) and runs on every backend, including those with
//     // device token embedding. It is called before the checkpoint hooks are
//     // registered; returning `nullptr` for a layout with
//     // `HasPerLayerInputs()` fails runtime creation with
//     // `FailedPrecondition`. The provider must not keep references to the
//     // config, options, or weights (the weights are moved into the runtime).
//     static absl::StatusOr<std::unique_ptr<PerLayerInputProvider>>
//     CreatePerLayerInputProvider(const Config&, const RuntimeOptions&,
//                                 TensorMapping&);
//     // Optional: the BOS token that `Tokenize` prepends when the tokenizer
//     // is a SentencePiece model (Hugging Face tokenizers add BOS in their
//     // post-processor; SentencePiece leaves it to the caller).
//     static constexpr int kSentencePieceBosToken = ...;
//   };

#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/examples/gguf/gguf_loader.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/sampler.h"
#include "tensor/models/common/tflite_weight_source.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
// `third_party/tokenizers_cpp` is the C++ binding to Hugging Face's Rust
// `tokenizers` crate (the same underlying library wrapped by
// `litert::support::HuggingFaceTokenizer` in `litert_lm`). Used directly here
// only when `RuntimeOptions::load_tokenizer` is true for standalone Tensor API
// CLI runners so `litert/tensor` does not depend upward on `litert_lm`;
// `TensorApiLlmExecutor` sets `load_tokenizer = false` and uses LiteRT-LM's
// `HuggingFaceTokenizer` instead.
#include "include/tokenizers_cpp.h"  // from @tokenizers_cpp
#endif

namespace litert::tensor::models::common {

#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
using Tokenizer = tokenizers::Tokenizer;
#else
// Opaque stub when built without `tokenizers_cpp` (for example in pure-C++ OSS
// builds where callers supply tokenization externally and set
// `RuntimeOptions::load_tokenizer = false`).
class Tokenizer {
 public:
  virtual ~Tokenizer() = default;
  virtual size_t GetVocabSize() const { return 0; }
};
#endif

struct RuntimeOptions {
  // Directory holding `config.json`, `tokenizer.json`, and `.safetensors`
  // shards (or a direct `.gguf` file path when `IsGgufFile(model_dir)`).
  std::string model_dir;
  // Optional direct path to a `.gguf` file. When set (or when `model_dir`
  // points directly at a `.gguf` file), weights are loaded from the GGUF
  // checkpoint via `GgufLoader`. If `model_dir` is also set to a directory,
  // `config.json` and `tokenizer.json` are read from `model_dir` when present;
  // standalone `.gguf` paths synthesize both strictly from the GGUF header.
  std::string gguf_path;
  // Optional raw/mmap'd TFLite FlatBuffer byte spans (e.g. `.litertlm`
  // sections). When `prefill_decode` is non-empty, config and weights are
  // loaded directly via `TfliteWeightSource` with native QAT bit allocations
  // preserved.
  TfliteModelBuffers tflite_models;
  // Capacity of the KV cache: prompt plus generated tokens. The decode graph
  // is compiled for this capacity.
  int max_seq_len = 512;
  // Optional fixed chunk size for static-shape chunked prefill (`0` = disabled,
  // compiles a single prefill pass for the exact prompt length). When `> 0`,
  // prompts are prefilled in chunks of `prefill_chunk_size` tokens over the
  // `max_seq_len` cache (with any tail `< prefill_chunk_size` tokens stepped
  // through the `seq_len = 1` decode pass), so at most one fixed-chunk prefill
  // graph and one decode graph are ever compiled across arbitrary prompt
  // lengths.
  int prefill_chunk_size = 0;
  // Token counts of the cached passes that `Append` and `Warmup` use to
  // extend a sequence; each is compiled once over the full `max_seq_len`
  // cache. `Append` runs the largest bucket that fits the remaining tokens
  // until fewer tokens than the smallest bucket remain, and steps those
  // through the decode pass. Without `prefill_chunk_size`, `Prefill` with
  // `last_token_logits_only` runs them too for prompts of up to
  // `bucketed_prefill_max_tokens` tokens, so that new prompt lengths don't
  // compile new passes. Empty: `{prefill_chunk_size}` when that is set;
  // otherwise the model's `kDefaultFixedPrefillBuckets` (those up to
  // `max_seq_len`, with `kDefaultBucketedPrefillMaxTokens`) when declared and
  // the backend `PrefersFixedPrefillShapes()` (unless
  // `release_prefill_pass_after_run`; `LRT_PREFILL_BUCKETS=exact` or
  // `=<n>,<n>,...` overrides these default buckets); otherwise `Prefill`
  // compiles a pass for the exact prompt length, and `Append` runs `Prefill`
  // at the start of a sequence and decode steps after it.
  std::vector<int> prefill_buckets;
  // The longest prompt that `Prefill` (and `Append` at the start of a
  // sequence) runs through `prefill_buckets`; longer ones compile a pass for
  // their exact length, which runs faster than many bucket passes once the
  // compile is paid. 0: any length.
  int bucketed_prefill_max_tokens = 0;
  // Frees the compiled prefill pass right after it ran (it is recompiled for
  // the next prompt), so that at most one compiled pass holds packed weights
  // at a time. Trades prefill compile time for memory; for devices.
  bool release_prefill_pass_after_run = false;
  // Load-time weight quantization applied to unquantized (BF16/FP32) Linear
  // projections of the text decoder:
  //   * `kNone`: keep checkpoint precision;
  //   * `kInt8Channel`: LiteRT-LM `dynamic_wi8_afp32` per-channel INT8;
  //   * `kQ4_0`: GGML `Q4_0` block-32 symmetric INT4.
  // When `weight_quantization != kNone`, the tied `lm_head` is also quantized
  // to per-row INT8 (matching LiteRT-LM and keeping a large vocabulary head
  // accurate while cutting its FP32 copy by 4x).
  WeightQuantization weight_quantization = WeightQuantization::kNone;
  // Serves the tied lm_head from a per-row symmetric INT8 copy of the
  // embedding table (scale = max|row| / 127, round half to even) instead of
  // the FP32 table; the host embedding lookup keeps reading the checkpoint's
  // own rows. Implied when `weight_quantization != kNone`.
  bool quantize_tied_head = false;
  // Optional quantization overrides for the output projection (`lm_head`) and
  // per-layer embedding (`ple`) weights when supported by `ModelTraits` via
  // `RegisterCheckpointHooks(LazyTensorMapping&, const RuntimeOptions&)`
  // (`std::nullopt` inherits `weight_quantization`).
  std::optional<WeightQuantization> head_weight_quantization;
  std::optional<WeightQuantization> ple_weight_quantization;
  // Optional block size override for `kQ4_0` blockwise INT4 weights (0 =
  // model default, e.g. 32; valid overrides: 32, 64, 128, or 256).
  int q4_block_size = 0;
  // Optional `kQ4_0` block size override specifically for routed MoE expert
  // weights (0 = inherit `q4_block_size`; valid overrides: 32, 64, 128, or
  // 256).
  int moe_q4_block_size = 0;
  // Whether `Create` loads a `tokenizers::Tokenizer` (`tokenizers_cpp`) for
  // standalone `TextDecoderRuntime::Tokenize` / `Detokenize` calls. Set to
  // `false` by `TensorApiLlmExecutor` in `litert_lm`, which tokenizes via
  // `litert::support::HuggingFaceTokenizer` (`ModelResources::GetTokenizer()`).
  bool load_tokenizer = true;
  // Optional weight-cache path and model token forwarded from `DecoderOptions`
  // so TFLite checkpoints can validate and persist `.tflmeta` metadata next to
  // the backend weight cache.
  std::string weight_cache_path;
  std::string weight_cache_model_token;
  // Collect optional backend snapshots for PerformancePasses().
  bool enable_performance_reporting = false;
};

// Aggregate host-side embedding / per-layer row lookup counters (never records
// token IDs or row indices).
struct HostRowIoBucket {
  uint64_t calls = 0;
  uint64_t rows = 0;
  uint64_t source_bytes = 0;
  uint64_t output_bytes = 0;
  int64_t wall_us = 0;
  int64_t max_call_us = 0;
};

struct HostRowIoStats {
  HostRowIoBucket embedding;
  HostRowIoBucket per_layer;

  void Reset() {
    embedding = {};
    per_layer = {};
  }
  std::string ToJson() const;
};

// A snapshot is scoped to a compiled graph, not a timed iteration: the decode
// pass can also handle a prefill remainder. Empty JSON means unavailable.
struct PassPerformanceReport {
  enum class Phase { kPrefill, kDecode };
  Phase phase;
  int seq_len;
  int cache_len;
  std::string json;

  absl::StatusOr<std::string> ToJson() const;
};

struct BenchmarkOptions {
  // Number of prompt tokens to prefill.
  int prefill_tokens = 64;
  // Number of autoregressive decode steps to run after prefill.
  int decode_steps = 32;
  // Number of timed benchmark runs (after an optional warmup run).
  int num_runs = 1;
  // Whether to execute a warmup prefill + decode pass before timing (ignored
  // when `release_prefill_pass_after_run` is set, since pure execution time is
  // already separated from compilation inside `Prefill` and `Decode`).
  bool warmup = true;
  // Optional prompt tokens; if empty, deterministic synthetic token IDs in
  // [1, vocab_size) are used.
  std::vector<int> prompt_tokens;
  // How the timed decode steps pick their tokens (`DecodeSampled`; greedy
  // by default). The prefill always takes its greedy token.
  SamplingOptions sampling;
};

// Host memory of the process at a named stage of a runtime's life (see
// `TextDecoderRuntime::memory_stages()`). Sizes are bytes; 0 means the
// counter is unavailable on this platform.
struct MemorySnapshot {
  // `create_start` (checkpoint opened, nothing loaded), `created` (weights
  // loaded / quantized, nothing compiled), `prefill_compiled`,
  // `decode_compiled` (before the checkpoint copy of the weights is released),
  // `warmup` (decode pass resident, weights released, KV cache allocated:
  // the steady state of generation), and `benchmark_end`.
  std::string stage;
  // Current resident set size: `VmRSS` of `/proc/self/status` on Linux /
  // Android (the quantity `tflite::profiling::memory::GetMemoryUsage()`
  // reports), `resident_size` of the Mach task on Apple, the working set on
  // Windows.
  int64_t rss_bytes = 0;
  // Linux / Android only: the resident anonymous pages (heap: packed weights,
  // KV cache, activations), resident file-backed pages (mmap'd checkpoint, i.e.
  // reclaimable by the kernel), resident shared memory, and swapped-out pages.
  int64_t rss_anon_bytes = 0;
  int64_t rss_file_bytes = 0;
  int64_t rss_shmem_bytes = 0;
  int64_t swap_bytes = 0;
  // Apple only: `phys_footprint` (what Jetsam / Activity Monitor charge).
  int64_t phys_footprint_bytes = 0;
  // Lifetime peak resident set size of the process so far.
  int64_t peak_rss_bytes = 0;

  // Formats the snapshot as a JSON object.
  std::string ToJson() const;
};

struct BenchmarkMetrics {
  std::string backend;
  std::string weights_mode;
  bool quantize_tied_head = false;
  bool low_memory = false;
  int num_layers = 0;
  int hidden_size = 0;
  int vocab_size = 0;
  int prefill_tokens = 0;
  int decode_steps = 0;
  int max_seq_len = 0;
  int num_runs = 0;
  double prefill_compile_ms = 0.0;
  double decode_compile_ms = 0.0;
  double prefill_median_ms = 0.0;
  double prefill_mean_ms = 0.0;
  double prefill_tok_per_s = 0.0;
  double decode_median_ms_per_tok = 0.0;
  double decode_p90_ms_per_tok = 0.0;
  double decode_p99_ms_per_tok = 0.0;
  double decode_mean_ms_per_tok = 0.0;
  double decode_tok_per_s = 0.0;
  double ttft_ms = 0.0;
  int64_t peak_rss_bytes = 0;
  int64_t phys_footprint_bytes = 0;
  int64_t peak_phys_footprint_bytes = 0;
  // Resident set size in the steady state of generation (the `warmup` stage:
  // decode pass compiled, checkpoint weights released, KV cache allocated), or
  // at `benchmark_end` when the benchmark ran without warmup. Unlike
  // `peak_rss_bytes`, excludes the transient load / compile peak.
  int64_t steady_rss_bytes = 0;
  // Host memory at each stage of the runtime's life (`MemorySnapshot::stage`),
  // from `create_start` to `benchmark_end`.
  std::vector<MemorySnapshot> memory_stages;
  std::vector<int> generated_tokens;
  // A prefill remainder or KV-only prefix may have compiled the decode pass.
  // In that case prefill_compile_ms already includes decode_compile_ms.
  bool prefill_compiled_decode = false;

  // Formats the metrics as a single-line JSON object (`RunRecord` schema).
  // Includes `memory_stages` as an array of `MemorySnapshot::ToJson()`.
  std::string ToJsonLine() const;
  // Formats a human-readable multi-line benchmark summary.
  std::string ToSummaryString() const;
  // Formats the metrics in the `================== Benchmark Results` block
  // consumed by the shared benchmark / audit harness (`BenchmarkOutputParser`):
  // initialization (compile) time, median prefill / decode latency and
  // throughput, and peak host memory.
  std::string ToHarnessReport() const;
};

// Top-k logits and token IDs of a single position, sorted in descending logit
// order (ties broken by smaller token ID).
struct TopKLogits {
  std::vector<float> logits;
  std::vector<int> tokens;
};

// Index of the largest value (the first one on ties, like `torch.argmax`).
int ArgMax(absl::Span<const float> values);

// Extracts the top `k` logits and token IDs from `values` in descending order
// (ties broken by smaller token ID).
TopKLogits ExtractTopKLogits(absl::Span<const float> values, int k);

// Per-row symmetric INT8 round-to-nearest quantization of a [rows, cols]
// FP32 matrix (scale = max|row| / 127, rows of zeros get scale 1), as a
// `kI8` tensor with `PerChannelAffineQuantization` on dimension 0. This is
// the `quantize_tied_head` recipe.
absl::StatusOr<TensorHandle> QuantizeRowsToInt8(absl::string_view name,
                                                absl::Span<const float> matrix,
                                                int rows, int cols);

// Helpers of `TextDecoderRuntime` that do not depend on the model.
namespace runtime_internal {

// Additive mask value of a hidden key position (matches `CausalMask`).
inline constexpr float kMaskedOut = -1e9f;

std::string JoinDir(absl::string_view dir, absl::string_view file);
absl::StatusOr<std::string> ReadFile(const std::string& path);
// Whether `kQ4_0` load-time quantization re-quantizes the GGUF tensor with
// graph name `name` by default: 2-D Linear projection weights, i.e.
// `*.weight` tensors other than norm scales (`*norm.weight`) and depthwise
// convolution filters (`*conv1d.weight`).
bool IsGgufLinearWeight(absl::string_view name);
// Reads `config.json` from `options.model_dir` when an explicit directory is
// provided, or synthesizes a Hugging Face `config.json` strictly from the
// `.gguf` checkpoint header (`options.gguf_path` or a `.gguf` file passed via
// `options.model_dir`).
absl::StatusOr<std::string> ReadConfigJson(const RuntimeOptions& options);
// Whether `options.model_dir` is a directory with a SentencePiece
// `tokenizer.model`.
bool HasSentencePieceModel(const RuntimeOptions& options);
struct LoadedTokenizer {
  std::unique_ptr<Tokenizer> tokenizer;
  // Whether `tokenizer` is the raw SentencePiece `tokenizer.model` (which,
  // unlike `tokenizer.json`, adds no BOS or special tokens itself).
  bool is_sentencepiece = false;
};
// Loads the SentencePiece `tokenizer.model` of `options.model_dir` when
// `prefer_sentencepiece` and the directory has one, else `tokenizer.json` from
// `options.model_dir` when an explicit directory is provided, or synthesizes a
// Hugging Face `tokenizer.json` strictly from the `.gguf` checkpoint header.
// `TextDecoderRuntime` prefers SentencePiece only for models whose traits
// declare `kSentencePieceBosToken`.
absl::StatusOr<LoadedTokenizer> LoadTokenizer(const RuntimeOptions& options,
                                              bool prefer_sentencepiece);
// `tokens` with `bos` prepended when the tokenizer is the raw SentencePiece
// model (`LoadedTokenizer::is_sentencepiece`) and `bos` is set.
std::vector<int> PrependSentencePieceBos(std::vector<int> tokens,
                                         bool is_sentencepiece,
                                         std::optional<int> bos);
int64_t GetPeakRssBytes();
int64_t GetPhysFootprintBytes();
int64_t GetPeakPhysFootprintBytes();
// Samples the process's host memory now, labelled `stage`.
MemorySnapshot TakeMemorySnapshot(absl::string_view stage);
double Percentile(std::vector<double> values, double p);
// Looks up row `r` of a [rows, cols] FP32, BF16, I8, I4, or I2 embedding table
// and dequantizes it into `out` as FP32.
absl::Status LookupEmbeddingRow(const TensorHandle& table, int r,
                                absl::Span<float> out);
// Checks the shape / type of the embedding table and, per `options` (when
// `tie_word_embeddings` is true), replaces the graph's copy by a per-row INT8
// (`quantize_tied_head`) or Q4_0 one, converts BF16 to FP32 in place, or
// sanitizes the quantization scales. Returns whether the graph serves a
// runtime-quantized INT8 tied head.
absl::StatusOr<bool> PrepareEmbeddingTable(
    const RuntimeOptions& options, absl::string_view embedding_name,
    int vocab_size, int hidden_size,
    ::litert::tensor::examples::LazyTensorMapping& weights,
    TensorHandle& embedding_table, bool tie_word_embeddings = true,
    bool use_blockwise_int2 = false);

// A loaded checkpoint: the lazily served weights and where they came from.
struct LoadedCheckpoint {
  ::litert::tensor::examples::LazyTensorMapping weights;
  bool is_gguf = false;
  size_t num_tensors = 0;
  std::string source_label;
  // Populated for GGUF checkpoints so host-only embedding tables (such as
  // Gemma 4's per-layer embeddings and token embeddings) can dequantize rows on
  // demand without eagerly transcoding multi-GB matrices at startup.
  std::shared_ptr<const GgufLoader> gguf_loader;
  absl::flat_hash_map<std::string, std::string> gguf_graph_to_checkpoint;
  // Optional predicate invoked by the GGUF lazy weight loader with a graph
  // weight name; when set and returning true, the loader returns a bufferless
  // metadata-only `TensorHandle` so warm weight-cache hits skip reading and
  // re-quantizing payload bytes.
  std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data;
};

using NameMappingFn =
    absl::FunctionRef<absl::flat_hash_map<std::string, std::string>(
        absl::Span<const std::string>)>;
// The expected decoder tensors of a checkpoint, given its name mapping
// (checkpoint name -> graph name).
using ExpectedWeightsFn = absl::FunctionRef<absl::StatusOr<WeightMap>(
    const absl::flat_hash_map<std::string, std::string>&)>;

absl::Status ValidateCreateArgs(absl::string_view model_name,
                                const RuntimeOptions& options,
                                const void* backend);

// The `Append` buckets of `options`, largest first and without duplicates:
// `prefill_buckets`, else `{prefill_chunk_size}` when that is set, else
// `default_buckets` up to `max_seq_len` (or the `LRT_PREFILL_BUCKETS`
// override of the defaults: `exact` for none, or a comma-separated list).
std::vector<int> ResolvePrefillBuckets(
    const RuntimeOptions& options, absl::Span<const int> default_buckets = {});

// CPU backends (XNNPACK, YNNPACK) plan one activation arena per compiled pass,
// which grows with the bucket length times the model width: a 1024-token
// Gemma 4 E4B pass holds ~450 MB of activations, against ~170 MB for E2B.
// Decoders at least `kWideCpuDecoderHiddenSize` wide therefore run longer
// prompts through `kMaxWideCpuPrefillBucket`-token passes, which cost them
// little prefill throughput.
inline constexpr int kWideCpuDecoderHiddenSize = 2048;
inline constexpr int kMaxWideCpuPrefillBucket = 256;

// `buckets` (largest first) with every bucket above `kMaxWideCpuPrefillBucket`
// replaced by it when `backend_name` is a CPU backend and `hidden_size` is at
// least `kWideCpuDecoderHiddenSize`; `buckets` otherwise.
std::vector<int> CapCpuPrefillBuckets(std::vector<int> buckets,
                                      absl::string_view backend_name,
                                      int hidden_size);

// `RuntimeOptions::prefill_chunk_size` capped like `CapCpuPrefillBuckets`
// caps a bucket, so that chunked `Prefill()` compiles the same pass lengths as
// `Append()` and `Warmup()` (0, no chunking, stays 0).
int CapCpuPrefillChunkSize(int chunk_size, absl::string_view backend_name,
                           int hidden_size);

// `RuntimeOptions::bucketed_prefill_max_tokens`, or, when that is unset (0)
// and `ResolvePrefillBuckets` falls back to default buckets (`has_defaults`),
// `default_max_tokens` (`LRT_PREFILL_BUCKETED_MAX_TOKENS` overrides that
// default).
int ResolveBucketedPrefillMaxTokens(const RuntimeOptions& options,
                                    bool has_defaults, int default_max_tokens);

// True when every layer's sequence state is a KV cache without a sliding
// window (or no state), so that dropping the last tokens only needs a shorter
// position: the attention mask hides the dropped slots until they are
// overwritten.
bool LayoutSupportsTruncate(const DecoderLayout& layout);

// True when a decode step past the end of the sequence may run and be dropped
// (pipelined decoding): every layer's state is a KV cache, whose slot of the
// dropped token is overwritten by the next token before any query reads it,
// or no state. Ring buffers need `LayerStateSpec::ring_buffer_spare_slot`
// (otherwise that slot still holds a key / value in the next token's window).
bool LayoutAllowsDroppedDecodeStep(const DecoderLayout& layout);

absl::StatusOr<LoadedCheckpoint> LoadCheckpoint(
    absl::string_view model_name, const RuntimeOptions& options,
    ExpectedWeightsFn expected_fn, NameMappingFn safetensor_mapping_fn,
    NameMappingFn gguf_mapping_fn, bool native_subblock_quantization = false,
    bool native_subblock_stacked_experts = true);

void InitHostCaches(const DecoderLayout& layout, int max_seq_len,
                    std::vector<std::vector<float>>* key_caches,
                    std::vector<std::vector<float>>* value_caches,
                    std::vector<std::vector<float>>* conv_states,
                    std::vector<std::vector<float>>* recurrent_states);

void ResetHostCaches(const DecoderLayout& layout,
                     std::vector<std::vector<float>>* key_caches,
                     std::vector<std::vector<float>>* value_caches,
                     std::vector<std::vector<float>>* conv_states,
                     std::vector<std::vector<float>>* recurrent_states);

absl::StatusOr<std::vector<int>> TokenizeText(Tokenizer* tokenizer,
                                              int vocab_size,
                                              absl::string_view text);

absl::StatusOr<std::string> DetokenizeTokens(Tokenizer* tokenizer,
                                             absl::Span<const int> tokens);

absl::StatusOr<std::vector<float>> EmbedTokens(
    const TensorHandle& embedding_table, int vocab_size, int hidden_size,
    absl::Span<const int> tokens,
    const GgufRowReader* embedding_gguf_reader = nullptr,
    HostRowIoBucket* io_stats = nullptr);

absl::Status StoreSequenceState(
    const DecoderLayout& layout, int max_seq_len, int seq_len,
    bool supports_device_state, ForwardOutputs* outputs, int* position,
    std::vector<std::vector<float>>* key_caches,
    std::vector<std::vector<float>>* value_caches,
    std::vector<std::vector<float>>* conv_states,
    std::vector<std::vector<float>>* recurrent_states);

// C++17 detection trait for optional
// `ModelTraits::RegisterCheckpointHooks(LazyTensorMapping&,
// const RuntimeOptions&)`.
template <class T, class = void>
struct HasRegisterCheckpointHooksWithOptions : std::false_type {};

template <class T>
struct HasRegisterCheckpointHooksWithOptions<
    T, std::void_t<decltype(T::RegisterCheckpointHooks(
           std::declval<::litert::tensor::examples::LazyTensorMapping&>(),
           std::declval<const RuntimeOptions&>()))>> : std::true_type {};

// Reusable scratch buffers owned by `TextDecoderRuntime` so decode steps avoid
// per-step heap churn while releasing peak capacity when the runtime is
// destroyed (instead of pinning thread-local buffers on calling threads).
struct CachedStepScratch {
  std::vector<float> embedded;
  std::vector<float> per_layer_inputs;
  MaskAndRopeTables tables;
};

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
    CachedStepScratch* scratch,
    const TensorHandle& per_layer_embedding_table = TensorHandle::Invalid(),
    int per_layer_vocab_size = 0,
    const GgufRowReader* per_layer_gguf_reader = nullptr,
    const GgufRowReader* embedding_gguf_reader = nullptr, int sample_top_k = 0,
    PerLayerInputProvider* per_layer_input_provider = nullptr,
    HostRowIoStats* host_row_io = nullptr);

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
    const TensorHandle& per_layer_embedding_table = TensorHandle::Invalid(),
    int per_layer_vocab_size = 0,
    const GgufRowReader* per_layer_gguf_reader = nullptr,
    const GgufRowReader* embedding_gguf_reader = nullptr, int sample_top_k = 0,
    PerLayerInputProvider* per_layer_input_provider = nullptr,
    HostRowIoStats* host_row_io = nullptr);

absl::Status FormatMissingWeightsError(absl::string_view model_name,
                                       absl::string_view source,
                                       size_t expected_size,
                                       absl::Span<const std::string> missing);

absl::StatusOr<std::vector<int>> ValidateAndBuildBenchmarkPrompt(
    const BenchmarkOptions& options, int max_seq_len, int vocab_size);

BenchmarkMetrics FinalizeBenchmarkMetrics(
    const BenchmarkOptions& options, const DecoderLayout& layout,
    absl::string_view backend_name, bool is_gguf,
    WeightQuantization weight_quantization, bool quantize_tied_head,
    bool low_memory, int max_seq_len, double prefill_compile_ms,
    double decode_compile_ms, absl::Span<const double> prefill_ms_samples,
    absl::Span<const double> decode_step_ms_samples,
    std::vector<int> generated_tokens, bool is_tflite = false,
    std::vector<MemorySnapshot> memory_stages = {});

template <class T, class = void>
struct HasSupportsKvOnlyPrefix : std::false_type {};
template <class T>
struct HasSupportsKvOnlyPrefix<
    T, std::void_t<decltype(T::SupportsKvOnlyPrefix(
           std::declval<const typename T::Config&>()))>> : std::true_type {};

template <class T, class = void>
struct HasEarlySlicesKvSharedLogits : std::false_type {};
template <class T>
struct HasEarlySlicesKvSharedLogits<
    T, std::void_t<decltype(T::EarlySlicesKvSharedLogits(
           std::declval<const typename T::Config&>()))>> : std::true_type {};

template <class T, class = void>
struct HasSentencePieceBosToken : std::false_type {};
template <class T>
struct HasSentencePieceBosToken<T, std::void_t<decltype(T::kSentencePieceBosToken)>>
    : std::true_type {};

template <class T, class = void>
struct HasTfliteWeights : std::false_type {};
template <class T>
struct HasTfliteWeights<
    T, std::void_t<decltype(T::InferConfigFromTflite(
                       std::declval<const TfliteWeightSource&>())),
                   decltype(T::MapTfliteWeights(
                       std::declval<const typename T::Config&>(),
                       std::declval<const TfliteWeightSource&>()))>>
    : std::true_type {};

template <class T, class = void>
struct HasConfigCacheCodec : std::false_type {};
template <class T>
struct HasConfigCacheCodec<
    T, std::void_t<decltype(T::EncodeConfigForCache(
                       std::declval<const typename T::Config&>())),
                   decltype(T::DecodeConfigFromCache(
                       std::declval<absl::string_view>()))>>
    : std::true_type {};

template <class T, class = void>
struct HasInferConfigAndMapTfliteWeights : std::false_type {};
template <class T>
struct HasInferConfigAndMapTfliteWeights<
    T, std::void_t<decltype(T::InferConfigAndMapTfliteWeights(
           std::declval<const TfliteWeightSource&>()))>> : std::true_type {};

template <class T, class = void>
struct HasEncodeConfigForCache : std::false_type {};
template <class T>
struct HasEncodeConfigForCache<
    T, std::void_t<decltype(T::EncodeConfigForCache(
           std::declval<const typename T::Config&>()))>> : std::true_type {};

template <class T, class = void>
struct HasResolveCheckpointConfig : std::false_type {};
template <class T>
struct HasResolveCheckpointConfig<
    T, std::void_t<decltype(T::ResolveCheckpointConfig(
           std::declval<bool (*)(absl::string_view)>(),
           std::declval<typename T::Config*>()))>> : std::true_type {};

template <class T, class = void>
struct HasSyntheticWeights : std::false_type {};
template <class T>
struct HasSyntheticWeights<
    T, std::void_t<decltype(T::SyntheticWeights(
           std::declval<const typename T::Config&>(),
           std::declval<const WeightMap&>(),
           std::declval<WeightQuantization>()))>> : std::true_type {};

template <class T, class = void>
struct HasCreatePerLayerInputProvider : std::false_type {};
template <class T>
struct HasCreatePerLayerInputProvider<
    T, std::void_t<decltype(T::CreatePerLayerInputProvider(
           std::declval<const typename T::Config&>(),
           std::declval<const RuntimeOptions&>(),
           std::declval<::litert::tensor::examples::LazyTensorMapping&>()))>>
    : std::true_type {};

template <class T, class = void>
struct HasPerLayerEmbeddingTensorName : std::false_type {};
template <class T>
struct HasPerLayerEmbeddingTensorName<
    T, std::void_t<decltype(T::PerLayerEmbeddingTensorName())>>
    : std::true_type {};

template <class T, class = void>
struct HasRegisterTfliteCheckpointHooks : std::false_type {};
template <class T>
struct HasRegisterTfliteCheckpointHooks<
    T, std::enable_if_t<std::is_same_v<
           decltype(T::RegisterTfliteCheckpointHooks(
               std::declval<::litert::tensor::examples::LazyTensorMapping&>(),
               std::declval<const typename T::Config&>())),
           void>>> : std::true_type {};

template <class T, class = void>
struct HasIsGgufLinearWeight : std::false_type {};
template <class T>
struct HasIsGgufLinearWeight<
    T, std::void_t<decltype(T::IsGgufLinearWeight(
           std::declval<absl::string_view>()))>> : std::true_type {};

template <class T, class = void>
struct HasRegisterCheckpointHooksWithBlockwiseInt2 : std::false_type {};
template <class T>
struct HasRegisterCheckpointHooksWithBlockwiseInt2<
    T, std::void_t<decltype(T::RegisterCheckpointHooks(
           std::declval<::litert::tensor::examples::LazyTensorMapping&>(),
           std::declval<WeightQuantization>(), std::declval<bool>()))>>
    : std::true_type {};

template <class T, class = void>
struct HasDefaultFixedPrefillBuckets : std::false_type {};
template <class T>
struct HasDefaultFixedPrefillBuckets<
    T, std::void_t<decltype(T::kDefaultFixedPrefillBuckets)>>
    : std::true_type {};

template <class T, class = void>
struct HasDefaultBucketedPrefillMaxTokens : std::false_type {};
template <class T>
struct HasDefaultBucketedPrefillMaxTokens<
    T, std::void_t<decltype(T::kDefaultBucketedPrefillMaxTokens)>>
    : std::true_type {};

// Returns true if any mapped linear tensor in `gguf_loader` would be
// re-quantized by `LinearWeightQuantizationHooks` for `scheme` with a lossy
// transition, inspecting only tensor metadata until the first match.
bool GgufHasLossyLinearRequantization(
    const GgufLoader& gguf_loader,
    const absl::flat_hash_map<std::string, std::string>& graph_to_checkpoint,
    WeightQuantization scheme,
    absl::FunctionRef<bool(absl::string_view)> is_linear_weight);

}  // namespace runtime_internal

template <class ModelTraits>
class TextDecoderRuntime {
 public:
  using Config = typename ModelTraits::Config;
  using Backend = RuntimeBackend<Config>;
  using LazyTensorMapping = ::litert::tensor::examples::LazyTensorMapping;
  using Tokenizer = common::Tokenizer;

  // Loads the config, the tokenizer and the weight mapping; nothing is
  // compiled until the first `Prefill`.
  static absl::StatusOr<std::unique_ptr<TextDecoderRuntime>> Create(
      const RuntimeOptions& options, std::unique_ptr<Backend> backend);

  // Creates a runtime from an in-memory config and pre-populated weight map
  // (already in graph convention), without a tokenizer (`Tokenize` /
  // `Detokenize` use a synthetic fallback). Used by hermetic unit tests.
  static absl::StatusOr<std::unique_ptr<TextDecoderRuntime>> CreateFromWeights(
      const Config& config, LazyTensorMapping weights,
      const RuntimeOptions& options, std::unique_ptr<Backend> backend);

  // Creates a runtime backed by deterministic synthetic weights in checkpoint
  // convention for `config` (no external checkpoint or tokenizer files needed).
  // Honours `options.weight_quantization`, `options.quantize_tied_head`,
  // `options.max_seq_len`, and `options.release_prefill_pass_after_run`.
  static absl::StatusOr<std::unique_ptr<TextDecoderRuntime>> CreateSynthetic(
      const Config& config, const RuntimeOptions& options,
      std::unique_ptr<Backend> backend);

  ~TextDecoderRuntime() {
    // Waits for any speculative single-step deferred step (and its async host
    // uploads) before `decode_pass_` and its host buffers are destroyed.
    if (absl::Status s = DrainPendingDeferredStep(); !s.ok()) {
      ABSL_LOG(ERROR) << "Draining the pending deferred decode step failed: "
                      << s;
    }
    if (skip_weight_data_ != nullptr) {
      *skip_weight_data_ = nullptr;
    }
  }

  const Config& config() const { return config_; }
  const DecoderLayout& layout() const { return layout_; }
  const Backend& backend() const { return *backend_; }
  absl::string_view backend_name() const { return backend_->Name(); }
  int max_seq_len() const { return max_seq_len_; }
  int prefill_chunk_size() const { return prefill_chunk_size_; }
  // Number of tokens in the current sequence.
  int position() const { return position_; }
  absl::Duration last_prefill_compile_duration() const {
    return last_prefill_compile_duration_;
  }
  absl::Duration last_prefill_run_duration() const {
    return last_prefill_run_duration_;
  }
  absl::Duration last_decode_compile_duration() const {
    return last_decode_compile_duration_;
  }
  absl::Duration last_decode_run_duration() const {
    return last_decode_run_duration_;
  }

  // The model's chat template for a single user turn.
  static std::string FormatUserTurn(absl::string_view message) {
    return ModelTraits::FormatUserTurn(message);
  }
  // True for the tokens that end an assistant turn or the text.
  static bool IsEndOfTurn(int token) { return ModelTraits::IsEndOfTurn(token); }

  absl::StatusOr<std::vector<int>> Tokenize(absl::string_view text) const {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::vector<int> tokens,
        runtime_internal::TokenizeText(tokenizer_.get(), layout_.vocab_size,
                                       text));
    return runtime_internal::PrependSentencePieceBos(
        std::move(tokens), tokenizer_ != nullptr && tokenizer_is_sentencepiece_,
        SentencePieceBosToken());
  }
  // Decodes `tokens`, keeping special tokens in the text.
  absl::StatusOr<std::string> Detokenize(absl::Span<const int> tokens) const {
    return runtime_internal::DetokenizeTokens(tokenizer_.get(), tokens);
  }

  // Starts a new sequence with `tokens` (at most `max_seq_len`). Returns the
  // logits of every position, [tokens.size(), vocab_size] (or only the last
  // position [vocab_size] when `last_token_logits_only` is true).
  absl::StatusOr<std::vector<float>> Prefill(
      absl::Span<const int> tokens, bool last_token_logits_only = false);
  // Starts a new sequence with `tokens` and returns the greedy argmax token ID
  // of the final position, using on-device argmax when supported by the
  // backend.
  absl::StatusOr<int> PrefillNextToken(absl::Span<const int> tokens);
  // Appends one token to the sequence. Returns its logits, [vocab_size].
  absl::StatusOr<std::vector<float>> Decode(int token);
  // Appends one token to the sequence and returns the greedy argmax token ID,
  // using on-device argmax when supported by the backend.
  absl::StatusOr<int> DecodeNextToken(int token);
  // Greedy decoding: appends `token` (the next token of the sequence) and then
  // every generated token but the last, and returns up to `max_tokens` greedy
  // argmax tokens, the same as `DecodeNextToken` calls that feed back their
  // results. Stops after a token for which `stop` returns true (returned, not
  // appended) and at `max_seq_len`. When the decode pass supports deferred
  // steps (`ForwardPass::SupportsDeferredSteps`, e.g. ML Drift on OpenCL
  // unless `LRT_PIPELINED_DECODE=0`) and dropping a step is safe for the
  // layout, the steps are pipelined: each is enqueued before the previous
  // token is read, so a stop is seen one step late and that step's result is
  // dropped (its keys / values land in a slot that the next token overwrites
  // before any query reads it). Pipelined calls that fail mid-call (e.g. a
  // `PerLayerInputProvider` or device error) may leave a drained step in the
  // device state without advancing the position; call `ResetSequence()`
  // before reusing the runtime when `LayoutAllowsDroppedDecodeStep` is false
  // (conv / recurrent layouts).
  absl::StatusOr<std::vector<int>> DecodeGreedy(int token, int max_tokens);
  absl::StatusOr<std::vector<int>> DecodeGreedy(
      int token, int max_tokens, absl::FunctionRef<bool(int)> stop);
  // `DecodeGreedy` that draws every token with `sampler` (from the logits of
  // the last position, penalizing the tokens of `history` and the generated
  // ones with `SamplingOptions::repetition_penalty`). Pipelined as
  // `DecodeGreedy` when the decode pass returns the top-k logits of deferred
  // steps (`ForwardPass::MaxDeferredTopK`), for samplers with `top_k` in
  // [1, MaxDeferredTopK()] and no repetition penalty: the host then draws from
  // the top-k logits (`Sampler::SampleTopK`) instead of downloading the full
  // logits. The same `ResetSequence()` requirement as `DecodeGreedy` applies
  // after mid-call errors.
  absl::StatusOr<std::vector<int>> DecodeSampled(int token, int max_tokens,
                                                 Sampler& sampler,
                                                 std::vector<int> history = {});
  absl::StatusOr<std::vector<int>> DecodeSampled(
      int token, int max_tokens, Sampler& sampler, std::vector<int> history,
      absl::FunctionRef<bool(int)> stop);
  // Host time per token of the last `DecodeGreedy` / `DecodeSampled`.
  // Non-pipelined calls record each forward pass's run duration
  // (`last_decode_run_duration_`, excluding CPU `Sampler::Sample`), whereas
  // pipelined calls record wall-clock time from the previous token (or call
  // start for the first token), which includes `SampleTopK`, `Embed`, and
  // next-step enqueueing.
  absl::Span<const absl::Duration> last_decode_step_durations() const {
    return decode_step_durations_;
  }
  // Whether the last `DecodeGreedy` / `DecodeSampled` pipelined its steps.
  bool last_decode_pipelined() const { return last_decode_pipelined_; }
  // Host memory at each stage of this runtime's life so far, in order:
  // `create_start`, `created`, then `prefill_compiled` / `decode_compiled` as
  // passes get compiled, and `warmup` / `benchmark_end` from `Benchmark`.
  absl::Span<const MemorySnapshot> memory_stages() const {
    return memory_stages_;
  }
  // Snapshots of the available passes, in deterministic shape order. Includes
  // the last low-memory prefill even after its compiled graph was released.
  std::vector<PassPerformanceReport> PerformancePasses() const;

  // Aggregate host-side row I/O collected when performance reporting is enabled
  // (reset before the timed loop in `Benchmark()`).
  const HostRowIoStats& host_row_io() const { return host_row_io_; }
  void ResetHostRowIo() { host_row_io_.Reset(); }

  // Hardware GPU + host breakdown of the last pipelined `DecodeGreedy` /
  // `DecodeSampled` call.
  ForwardPass::DecodeTimingBreakdown last_decode_timing_breakdown() const {
    return last_decode_timing_breakdown_;
  }
  // Appends `tokens` to the current sequence (which may be empty) and returns
  // the logits of the last appended position, [vocab_size]. Unlike `Prefill`,
  // the sequence is not reset: the new tokens attend over every earlier one.
  // Runs the `prefill_buckets` passes, then decode steps (see
  // `RuntimeOptions::prefill_buckets`).
  absl::StatusOr<std::vector<float>> Append(absl::Span<const int> tokens);
  // Appends `tokens` like `Append` and returns the greedy argmax token ID of
  // the last appended position, using on-device argmax when supported by the
  // backend (the logits then stay on the device).
  absl::StatusOr<int> AppendNextToken(absl::Span<const int> tokens);
  // Largest `top_k` supported on device by `AppendTopK` (0 if not supported or
  // before `Warmup()` / first decode compile).
  int MaxDeviceTopK() const {
    return decode_pass_ != nullptr ? decode_pass_->MaxDeviceTopK() : 0;
  }
  // Appends `tokens` like `Append` and returns the top-`top_k` logits and token
  // IDs of the last appended position in descending order, keeping full logits
  // on device when supported.
  absl::StatusOr<TopKLogits> AppendTopK(absl::Span<const int> tokens,
                                        int top_k);
  // Compiles the decode pass and every `prefill_buckets` pass, so that later
  // `Append` and `Decode` calls do not compile.
  absl::Status Warmup();
  // `Append` bucket sizes, largest first.
  absl::Span<const int> prefill_buckets() const { return prefill_buckets_; }
  // True when `Truncate` can drop tokens from the end of the sequence in
  // place, i.e. every layer keeps only a KV cache without a sliding window.
  bool SupportsTruncate() const {
    return runtime_internal::LayoutSupportsTruncate(layout_);
  }
  // Drops the tokens after the first `position` ones (0 <= position <=
  // `position()`). Truncating to 0 resets the sequence; otherwise it needs
  // `SupportsTruncate()` (conv / recurrent state cannot be rewound) and fails
  // with FailedPrecondition when it is false.
  absl::Status Truncate(int position);
  // Forgets the current sequence (compiled graphs are kept), propagating any
  // device-state reset error.
  absl::Status ResetSequence();
  // Best-effort void wrapper around `ResetSequence()` that logs on error.
  void Reset();

  struct Generation {
    // Generated tokens, including the end-of-turn token when one was reached.
    std::vector<int> tokens;
    std::string text;
    bool ended = false;
  };
  // Autoregressive decoding: prefills `prompt` and samples tokens using
  // `sampling` (defaults to greedy argmax) until an end-of-turn token or
  // `max_new_tokens` tokens.
  absl::StatusOr<Generation> Generate(absl::Span<const int> prompt,
                                      int max_new_tokens,
                                      const SamplingOptions& sampling = {});

  // Runs the structured performance benchmark protocol (optional warmup,
  // `num_runs` iterations of `prefill_tokens` prefill + `decode_steps` decode
  // steps, median/p90/mean latency and peak RSS collection).
  absl::StatusOr<BenchmarkMetrics> Benchmark(const BenchmarkOptions& options);

 private:
  static absl::StatusOr<std::unique_ptr<TextDecoderRuntime>> CreateInternal(
      const Config& config, LazyTensorMapping weights,
      std::unique_ptr<Tokenizer> tokenizer, const RuntimeOptions& options,
      std::unique_ptr<Backend> backend, bool is_gguf, size_t num_tensors,
      absl::string_view source_label,
      std::shared_ptr<const GgufLoader> gguf_loader = nullptr,
      const absl::flat_hash_map<std::string, std::string>*
          gguf_graph_to_checkpoint = nullptr,
      std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data =
          nullptr,
      bool is_tflite = false);

  TextDecoderRuntime(const Config& config, std::unique_ptr<Backend> backend,
                     LazyTensorMapping weights,
                     std::unique_ptr<Tokenizer> tokenizer,
                     const RuntimeOptions& options);

  // Looks `tokens` up in the embedding table, [tokens.size(), hidden_size].
  absl::StatusOr<std::vector<float>> Embed(absl::Span<const int> tokens) {
    return runtime_internal::EmbedTokens(
        embedding_table_, layout_.vocab_size, layout_.hidden_size, tokens,
        embedding_gguf_reader_.valid() ? &embedding_gguf_reader_ : nullptr,
        enable_performance_reporting_ ? &host_row_io_.embedding : nullptr);
  }
  absl::StatusOr<ForwardOutputs> RunPrefillInternal(
      absl::Span<const int> tokens, bool last_token_logits_only,
      bool sample_argmax_only, int sample_top_k = 0);
  absl::StatusOr<ForwardOutputs> RunChunkedPrefillInternal(
      absl::Span<const int> tokens, bool last_token_logits_only,
      bool sample_argmax_only, int sample_top_k = 0);
  absl::StatusOr<ForwardOutputs> RunCachedStep(ForwardPass* pass,
                                               absl::Span<const int> chunk,
                                               bool last_token_logits_only,
                                               bool sample_argmax_only,
                                               bool skip_logits = false,
                                               int sample_top_k = 0);
  absl::StatusOr<ForwardOutputs> RunDecodeInternal(int token,
                                                   bool sample_argmax_only);
  // `DecodeGreedy` (null `sampler`) or `DecodeSampled` (without history).
  // When `may_stop_early` is false, `stop` never terminates the loop early, so
  // `RunPipelinedDecode` pipelines on every layout and executes exactly
  // `num_steps` steps without dropping a speculatively enqueued step on
  // success. A mid-call error still drains (executes) an enqueued step without
  // advancing the position, so callers must `ResetSequence()` after errors
  // when `LayoutAllowsDroppedDecodeStep` is false.
  absl::StatusOr<std::vector<int>> RunDecode(int token, int max_tokens,
                                             Sampler* sampler,
                                             std::vector<int> history,
                                             absl::FunctionRef<bool(int)> stop,
                                             bool may_stop_early = true);
  // `RunDecode` with deferred steps of `decode_pass_` (compiled), for
  // `num_steps` (> 0) tokens that fit in the cache.
  absl::StatusOr<std::vector<int>> RunPipelinedDecode(
      int token, int num_steps, Sampler* sampler,
      absl::FunctionRef<bool(int)> stop);
  // Enqueues the deferred step of `pass` at `pos` for pipelined decode,
  // reading back its argmax token (`top_k == 0`) or its top-`top_k` logits.
  absl::StatusOr<int64_t> EnqueuePipelinedDecodeStep(ForwardPass* pass, int pos,
                                                     int top_k);
  // Provides the embedding (and per-layer inputs at `pos`) of `token` to the
  // deferred step `id` of `pass`.
  absl::Status ProvidePipelinedStepToken(ForwardPass* pass, int64_t id, int pos,
                                         int token);
  // Whether single-token `DecodeNextToken` / `AppendNextToken` / `AppendTopK`
  // can keep one speculative deferred step queued in `decode_pass_`.
  bool CanPipelineSingleStep(int top_k) const;
  // Drains any speculatively enqueued single-step deferred step before running
  // a non-pipelined pass, changing sequence position, or resetting state.
  absl::Status DrainPendingDeferredStep();
  // Executes one single-token decode step using `decode_pass_` deferred steps,
  // speculatively enqueuing `position_ + 1` while the current step runs.
  absl::Status RunPipelinedSingleStep(int token, int top_k, int* sampled_token,
                                      TopKLogits* top_k_out);
  // Checks that `tokens` (not empty) fit after the current sequence.
  absl::Status CheckAppend(absl::Span<const int> tokens) const;
  // Runs the `Append` passes over `tokens` (checked by `CheckAppend`) and
  // returns the outputs of the last one: the logits of the last position, or
  // with `sample_argmax_only` its argmax token when the backend supports it.
  absl::StatusOr<ForwardOutputs> RunAppend(absl::Span<const int> tokens,
                                           bool sample_argmax_only,
                                           int sample_top_k = 0);
  absl::Status CompileDecodePass();
  void ReleasePrefillPass();
  // Whether `Append` / `AppendNextToken` at position 0 go through `Prefill` /
  // `PrefillNextToken` (one pass of the prompt length) rather than the append
  // passes: without prefill buckets (or chunks), or for prompts longer than
  // `bucketed_prefill_max_tokens`.
  bool PrefillsFirstAppend(int seq_len) const {
    return prefill_buckets_.empty() ||
           (prefill_chunk_size_ == 0 && bucketed_prefill_max_tokens_ > 0 &&
            seq_len > bucketed_prefill_max_tokens_);
  }
  // Whether `Prefill` runs a `seq_len`-token prompt through `prefill_buckets_`
  // (see `RuntimeOptions::bucketed_prefill_max_tokens`).
  bool UseBucketsForPrefill(int seq_len) const {
    return prefill_chunk_size_ == 0 && !prefill_buckets_.empty() &&
           (bucketed_prefill_max_tokens_ <= 0 ||
            seq_len <= bucketed_prefill_max_tokens_);
  }
  // Shortest `Append` bucket that compiles an uncached (`cache_len = 0`)
  // initial-prefill variant for `position_ == 0`, enabling GEMM-style prefill
  // SDPA on the first prefill turn while sharing GPU weights via
  // `SharedWeightsCache`.
  static constexpr int kMinUncachedAppendBucket = 256;

  // Returns the `Append` pass for `seq_len` new tokens over the full cache,
  // compiling it on first use.
  absl::StatusOr<ForwardPass*> GetOrCompileAppendPass(int seq_len);
  // Returns the uncached (`cache_len = 0`) `Append` pass for `seq_len` new
  // tokens at `position_ == 0`, compiling it on first use.
  absl::StatusOr<ForwardPass*> GetOrCompileInitialAppendPass(int seq_len);
  // Copies the keys / values of `seq_len` tokens produced by a pass into the
  // host caches at positions `position_` ..; moves the conv / recurrent states.
  absl::Status StoreState(ForwardOutputs* outputs, int seq_len) {
    return runtime_internal::StoreSequenceState(
        layout_, max_seq_len_, seq_len, backend_->SupportsDeviceState(),
        outputs, &position_, &key_caches_, &value_caches_, &conv_states_,
        &recurrent_states_);
  }

  void ReleaseLoadedWeightsIfCached() {
    if (backend_->SupportsDeviceState() && decode_pass_ != nullptr) {
      if (const size_t released = weights_.ReleaseTensorsNotPinned();
          released > 0) {
        ABSL_LOG(INFO) << "Released " << released
                       << " cached host weight tensors after " << backend_name()
                       << " compile";
#if defined(__APPLE__)
        if (const char* env = std::getenv("LRT_METAL_MALLOC_PRESSURE_RELIEF");
            env == nullptr || !(env[0] == '0' && env[1] == '\0')) {
          malloc_zone_pressure_relief(nullptr, 0);
        }
#endif
      }
    }
  }

  // Whether the model benefits from KV-only prefix prefill (e.g. Gemma 4 E2B /
  // E4B with KV-shared upper layers).
  bool HasKvOnlyPrefix() const {
    if constexpr (runtime_internal::HasSupportsKvOnlyPrefix<
                      ModelTraits>::value) {
      return ModelTraits::SupportsKvOnlyPrefix(config_);
    } else {
      return false;
    }
  }

  bool HasEarlySliceKvSharedLogits() const {
    if constexpr (runtime_internal::HasEarlySlicesKvSharedLogits<
                      ModelTraits>::value) {
      return ModelTraits::EarlySlicesKvSharedLogits(config_);
    } else {
      return false;
    }
  }
  bool UseKvOnlyPrefixInAppend() const {
    return HasKvOnlyPrefix() && !HasEarlySliceKvSharedLogits();
  }

  // `ModelTraits::kSentencePieceBosToken` when declared.
  static constexpr std::optional<int> SentencePieceBosToken() {
    if constexpr (runtime_internal::HasSentencePieceBosToken<
                      ModelTraits>::value) {
      return ModelTraits::kSentencePieceBosToken;
    } else {
      return std::nullopt;
    }
  }

  // Appends the process's current host memory to `memory_stages_` (see
  // `memory_stages()`).
  void RecordMemoryStage(absl::string_view stage) {
    memory_stages_.push_back(runtime_internal::TakeMemorySnapshot(stage));
  }

  Config config_;
  DecoderLayout layout_;
  std::unique_ptr<Backend> backend_;
  LazyTensorMapping weights_;
  std::unique_ptr<Tokenizer> tokenizer_;
  // Whether `tokenizer_` is a SentencePiece model, which doesn't add BOS.
  bool tokenizer_is_sentencepiece_ = false;

  TensorHandle embedding_table_;
  GgufRowReader embedding_gguf_reader_;
  TensorHandle per_layer_embedding_table_ = TensorHandle::Invalid();
  GgufRowReader per_layer_gguf_reader_;
  std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data_;
  int per_layer_vocab_size_ = 0;
  // Optional host provider of `per_layer_inputs` (see
  // `ModelTraits::CreatePerLayerInputProvider`); takes precedence over
  // `per_layer_embedding_table_`.
  std::unique_ptr<PerLayerInputProvider> per_layer_input_provider_;
  int max_seq_len_;
  int prefill_chunk_size_ = 0;
  bool release_prefill_pass_after_run_;
  bool enable_performance_reporting_;
  HostRowIoStats host_row_io_;
  std::optional<PassPerformanceReport> released_prefill_report_;
  WeightQuantization weight_quantization_;
  bool quantize_tied_head_;
  bool is_gguf_ = false;
  bool is_tflite_ = false;
  bool defer_weight_release_ = false;

  // Single on-demand `Prefill(tokens)` pass compiled for the exact prompt
  // `seq_len` (optionally returning full `[seq_len, vocab_size]` logits and
  // optionally freed after run via `release_prefill_pass_after_run_`).
  std::unique_ptr<ForwardPass> prefill_pass_;
  int prefill_seq_len_ = 0;
  int prefill_cache_len_ = 0;
  bool prefill_last_token_only_ = false;
  bool prefill_kv_only_ = false;
  std::unique_ptr<ForwardPass> decode_pass_;
  // Reusable fixed-bucket `Append` passes by `seq_len`, compiled over the full
  // KV cache (`cache_len = max_seq_len_`) with `last_token_logits_only = true`
  // for `position_ > 0` chunks.
  absl::flat_hash_map<int, std::unique_ptr<ForwardPass>> append_passes_;
  // Reusable fixed-bucket `Append` passes by `seq_len`, compiled with
  // `cache_len = 0` and `last_token_logits_only = true` (retained across turns
  // from `Warmup()`, unlike `prefill_pass_`) so the first chunk at
  // `position_ == 0` (`seq_len >= kMinUncachedAppendBucket`) uses the uncached
  // GEMM/flash prefill attention path instead of scanning a `max_seq_len_` KV
  // cache.
  absl::flat_hash_map<int, std::unique_ptr<ForwardPass>> initial_append_passes_;
  std::vector<int> prefill_buckets_;
  int bucketed_prefill_max_tokens_ = 0;
  absl::Duration last_prefill_compile_duration_;
  absl::Duration last_prefill_run_duration_;
  absl::Duration last_decode_compile_duration_;
  absl::Duration last_decode_run_duration_;
  std::vector<absl::Duration> decode_step_durations_;
  bool last_decode_pipelined_ = false;
  ForwardPass::DecodeTimingBreakdown last_decode_timing_breakdown_;
  struct PendingDeferredStep {
    int64_t id = -1;
    int position = -1;
    int top_k = 0;
  };
  std::optional<PendingDeferredStep> pending_deferred_step_;
  absl::Duration single_step_pipe_wait_time_;
  absl::Duration single_step_pipe_host_time_;
  int single_step_pipe_timed_steps_ = 0;
  std::vector<MemorySnapshot> memory_stages_;

  int position_ = 0;
  // Per layer: [num_kv_heads, max_seq_len, head_dim] for KV-cache layers,
  // states for conv / recurrent layers. Empty when the backend keeps the state
  // on device.
  std::vector<std::vector<float>> key_caches_;
  std::vector<std::vector<float>> value_caches_;
  std::vector<std::vector<float>> conv_states_;
  std::vector<std::vector<float>> recurrent_states_;
  runtime_internal::CachedStepScratch step_scratch_;
};

// ---------------------------------------------------------------------------
// Implementation.

template <class T>
absl::StatusOr<std::unique_ptr<TextDecoderRuntime<T>>>
TextDecoderRuntime<T>::Create(const RuntimeOptions& options,
                              std::unique_ptr<Backend> backend) {
  LRT_TENSOR_RETURN_IF_ERROR(
      runtime_internal::ValidateCreateArgs(T::kName, options, backend.get()));
  const bool has_tflite = !options.tflite_models.prefill_decode.empty();
  if (options.model_dir.empty() && options.gguf_path.empty() && !has_tflite) {
    return absl::InvalidArgumentError(
        "model_dir, gguf_path, or tflite_models.prefill_decode must be set");
  }

  const absl::Time load_start = absl::Now();
  Config config;
  runtime_internal::LoadedCheckpoint loaded;
  RuntimeOptions effective_options = options;
  bool is_tflite = false;
  if (has_tflite) {
    if constexpr (runtime_internal::HasTfliteWeights<T>::value) {
      if (effective_options.weight_quantization != WeightQuantization::kNone ||
          effective_options.quantize_tied_head ||
          effective_options.head_weight_quantization.has_value() ||
          effective_options.ple_weight_quantization.has_value() ||
          effective_options.q4_block_size > 0 ||
          effective_options.moe_q4_block_size > 0) {
        ABSL_LOG(WARNING)
            << "Ignoring weight_quantization / quantize_tied_head / "
               "mixed-precision overrides for native TFLite QAT checkpoint";
        effective_options.weight_quantization = WeightQuantization::kNone;
        effective_options.quantize_tied_head = false;
        effective_options.head_weight_quantization = std::nullopt;
        effective_options.ple_weight_quantization = std::nullopt;
        effective_options.q4_block_size = 0;
        effective_options.moe_q4_block_size = 0;
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(
          std::shared_ptr<const TfliteWeightSource> tflite_source,
          TfliteWeightSource::Open(options.tflite_models));
      TfliteWeightMapping mapping;
      const std::string tflite_meta_cache_path =
          effective_options.weight_cache_path.empty()
              ? std::string{}
              : absl::StrCat(effective_options.weight_cache_path, ".tflmeta");
      bool loaded_from_cache = false;
      if (!tflite_meta_cache_path.empty()) {
        if constexpr (runtime_internal::HasConfigCacheCodec<T>::value) {
          if (std::optional<TfliteMetadataCacheEntry> cached =
                  LoadTfliteMetadataCache(
                      tflite_meta_cache_path, T::kName,
                      effective_options.weight_cache_model_token,
                      *tflite_source);
              cached.has_value()) {
            absl::StatusOr<Config> decoded =
                T::DecodeConfigFromCache(cached->config_blob);
            if (decoded.ok() && T::ValidateConfig(*decoded).ok()) {
              const WeightMap cached_expected = T::DeclareWeights(*decoded);
              std::vector<std::string> cached_available;
              cached_available.reserve(cached->mapping.graph_to_tflite.size());
              for (const auto& [graph_name, unused_spec] :
                   cached->mapping.graph_to_tflite) {
                cached_available.push_back(graph_name);
              }
              if (cached_expected.Missing(cached_available).empty()) {
                config = *std::move(decoded);
                mapping = std::move(cached->mapping);
                loaded_from_cache = true;
              }
            }
          }
        }
      }
      if (!loaded_from_cache) {
        if constexpr (runtime_internal::HasInferConfigAndMapTfliteWeights<
                          T>::value) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              auto inferred, T::InferConfigAndMapTfliteWeights(*tflite_source));
          config = std::move(inferred.first);
          LRT_TENSOR_RETURN_IF_ERROR(T::ValidateConfig(config));
          mapping = std::move(inferred.second);
        } else {
          LRT_TENSOR_ASSIGN_OR_RETURN(config,
                                      T::InferConfigFromTflite(*tflite_source));
          LRT_TENSOR_RETURN_IF_ERROR(T::ValidateConfig(config));
          LRT_TENSOR_ASSIGN_OR_RETURN(
              mapping, T::MapTfliteWeights(config, *tflite_source));
        }
        if (!tflite_meta_cache_path.empty()) {
          if constexpr (runtime_internal::HasEncodeConfigForCache<T>::value) {
            SaveTfliteMetadataCache(tflite_meta_cache_path, T::kName,
                                    effective_options.weight_cache_model_token,
                                    *tflite_source,
                                    T::EncodeConfigForCache(config), mapping);
          }
        }
      }
      const WeightMap expected = T::DeclareWeights(config);
      std::vector<std::string> available;
      available.reserve(mapping.graph_to_tflite.size());
      for (const auto& [graph_name, unused_spec] : mapping.graph_to_tflite) {
        available.push_back(graph_name);
      }
      const std::vector<std::string> missing = expected.Missing(available);
      if (!missing.empty()) {
        return runtime_internal::FormatMissingWeightsError(
            T::kName, "tflite", expected.size(), missing);
      }
      loaded.num_tensors = mapping.graph_to_tflite.size();
      loaded.source_label = "tflite";
      loaded.skip_weight_data =
          std::make_shared<std::function<bool(absl::string_view)>>();
      loaded.weights = TfliteWeightSource::CreateTensorMapping(
          std::move(tflite_source), std::move(mapping),
          loaded.skip_weight_data);
      is_tflite = true;
    } else {
      return absl::UnimplementedError(absl::StrCat(
          T::kName, " runtime does not support TFLite weight loading"));
    }
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(std::string config_json,
                                runtime_internal::ReadConfigJson(options));
    LRT_TENSOR_ASSIGN_OR_RETURN(config, T::ParseConfig(config_json));

    const auto expected_weights =
        [&config](
            const absl::flat_hash_map<std::string, std::string>& name_mapping)
        -> absl::StatusOr<WeightMap> {
      if constexpr (runtime_internal::HasResolveCheckpointConfig<T>::value) {
        absl::flat_hash_set<absl::string_view> graph_names;
        for (const auto& [checkpoint_name, graph_name] : name_mapping) {
          graph_names.insert(graph_name);
        }
        LRT_TENSOR_RETURN_IF_ERROR(T::ResolveCheckpointConfig(
            [&](absl::string_view name) { return graph_names.contains(name); },
            &config));
      }
      return T::DeclareWeights(config);
    };
    LRT_TENSOR_ASSIGN_OR_RETURN(
        loaded,
        runtime_internal::LoadCheckpoint(
            T::kName, options, expected_weights, &T::CheckpointNameMapping,
            &T::GgufNameMapping, backend->SupportsNativeSubblockQuantization(),
            backend->SupportsNativeSubblockStackedExperts()));
  }
  runtime_internal::LoadedTokenizer tokenizer;
  if (effective_options.load_tokenizer) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        tokenizer, runtime_internal::LoadTokenizer(
                       effective_options, SentencePieceBosToken().has_value()));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::unique_ptr<TextDecoderRuntime> runtime,
      CreateInternal(config, std::move(loaded.weights),
                     std::move(tokenizer.tokenizer), effective_options,
                     std::move(backend), loaded.is_gguf, loaded.num_tensors,
                     loaded.source_label, std::move(loaded.gguf_loader),
                     &loaded.gguf_graph_to_checkpoint,
                     std::move(loaded.skip_weight_data), is_tflite));
  runtime->tokenizer_is_sentencepiece_ = tokenizer.is_sentencepiece;
  if (runtime->tokenizer_ != nullptr &&
      runtime->tokenizer_->GetVocabSize() !=
          static_cast<size_t>(runtime->layout_.vocab_size)) {
    ABSL_LOG(WARNING) << "The tokenizer has "
                      << runtime->tokenizer_->GetVocabSize()
                      << " tokens but the model's vocabulary has "
                      << runtime->layout_.vocab_size;
  }
  ABSL_LOG(INFO) << "Opened " << T::kName << " runtime from "
                 << loaded.source_label << " in " << absl::Now() - load_start;
  return runtime;
}

template <class T>
absl::StatusOr<std::unique_ptr<TextDecoderRuntime<T>>>
TextDecoderRuntime<T>::CreateSynthetic(const Config& config,
                                       const RuntimeOptions& options,
                                       std::unique_ptr<Backend> backend) {
  LRT_TENSOR_RETURN_IF_ERROR(
      runtime_internal::ValidateCreateArgs(T::kName, options, backend.get()));
  LRT_TENSOR_RETURN_IF_ERROR(T::ValidateConfig(config));
  const WeightMap declared = T::DeclareWeights(config);
  std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data;
  LazyTensorMapping weights = [&]() {
    if constexpr (runtime_internal::HasSyntheticWeights<T>::value) {
      return T::SyntheticWeights(config, declared, options.weight_quantization);
    } else {
      skip_weight_data =
          std::make_shared<std::function<bool(absl::string_view)>>();
      return declared.SyntheticWeights(/*seed=*/1, skip_weight_data);
    }
  }();
  // Synthetic runtimes never read weights from disk; clear checkpoint paths so
  // traits such as `CreatePerLayerInputProvider` synthesize auxiliary tables.
  RuntimeOptions synthetic_options = options;
  synthetic_options.model_dir.clear();
  synthetic_options.gguf_path.clear();
  synthetic_options.tflite_models = {};
  return CreateInternal(config, std::move(weights),
                        /*tokenizer=*/nullptr, synthetic_options,
                        std::move(backend), /*is_gguf=*/false, declared.size(),
                        "synthetic", /*gguf_loader=*/nullptr,
                        /*gguf_graph_to_checkpoint=*/nullptr,
                        std::move(skip_weight_data));
}

template <class T>
absl::StatusOr<std::unique_ptr<TextDecoderRuntime<T>>>
TextDecoderRuntime<T>::CreateFromWeights(const Config& config,
                                         LazyTensorMapping weights,
                                         const RuntimeOptions& options,
                                         std::unique_ptr<Backend> backend) {
  LRT_TENSOR_RETURN_IF_ERROR(
      runtime_internal::ValidateCreateArgs(T::kName, options, backend.get()));
  LRT_TENSOR_RETURN_IF_ERROR(T::ValidateConfig(config));
  return CreateInternal(config, std::move(weights), /*tokenizer=*/nullptr,
                        options, std::move(backend),
                        /*is_gguf=*/!options.gguf_path.empty(),
                        /*num_tensors=*/0, "in-memory weights");
}

template <class T>
absl::StatusOr<std::unique_ptr<TextDecoderRuntime<T>>>
TextDecoderRuntime<T>::CreateInternal(
    const Config& config, LazyTensorMapping weights,
    std::unique_ptr<Tokenizer> tokenizer, const RuntimeOptions& options,
    std::unique_ptr<Backend> backend, bool is_gguf, size_t num_tensors,
    absl::string_view source_label,
    std::shared_ptr<const GgufLoader> gguf_loader,
    const absl::flat_hash_map<std::string, std::string>*
        gguf_graph_to_checkpoint,
    std::shared_ptr<std::function<bool(absl::string_view)>> skip_weight_data,
    bool is_tflite) {
  const DecoderLayout layout = T::Layout(config);
  LRT_TENSOR_RETURN_IF_ERROR(layout.Validate());
  std::vector<MemorySnapshot> memory_stages;
  memory_stages.push_back(runtime_internal::TakeMemorySnapshot("create_start"));
  if (options.enable_performance_reporting) {
    backend->SetPerformanceReporting(true);
  }
  // Preload any persistent weight cache on disk before loading tensors so warm
  // starts can skip reading and re-quantizing checkpoint payload bytes.
  backend->PreloadWeightCache();
  Backend* const raw_backend = backend.get();
  const absl::string_view embedding_name = T::EmbeddingTensorName();
  const bool tie_word_embeddings = T::HasTiedLmHead(config);
  // Open a zero-copy GGUF row reader for token embeddings when available so
  // host `Embed()` never retains a separate multi-hundred-MB table in RAM (and
  // warm cache hits skip loading `token_embd` payload bytes altogether).
  GgufRowReader embedding_gguf_reader;
  if (gguf_loader != nullptr && gguf_graph_to_checkpoint != nullptr) {
    if (auto it = gguf_graph_to_checkpoint->find(embedding_name);
        it != gguf_graph_to_checkpoint->end()) {
      absl::StatusOr<GgufRowReader> reader =
          GgufLoader::CreateRowReader(gguf_loader, it->second);
      if (reader.ok() && reader->rows() == layout.vocab_size &&
          reader->cols() == layout.hidden_size) {
        embedding_gguf_reader = std::move(*reader);
      }
    }
  }
  if (skip_weight_data != nullptr) {
    // Only GGUF opens a separate GgufRowReader for host token embeddings;
    // non-GGUF paths (e.g., `.litertlm` TfliteMappedBuffer) read rows from
    // `embedding_table`, so its buffer cannot be omitted on warm cache hits.
    const bool need_host_embedding_data = !embedding_gguf_reader.valid();
    *skip_weight_data = [raw_backend, embedding_name,
                         need_host_embedding_data](absl::string_view name) {
      if (need_host_embedding_data && name == embedding_name) {
        return false;
      }
      return raw_backend->HasPreloadedWeight(name);
    };
  }
  absl::Cleanup clear_skip_on_error = [&skip_weight_data] {
    if (skip_weight_data != nullptr) {
      *skip_weight_data = nullptr;
    }
  };
  TensorHandle embedding_table = TensorHandle::Invalid();
  if (tie_word_embeddings || !embedding_gguf_reader.valid()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(embedding_table, weights.Get(embedding_name));
  }
  // Load host-only per-layer embeddings before registering checkpoint hooks so
  // linear-weight quantization and BF16->FP32 conversion do not materialize
  // multi-GB heap copies (`LookupEmbeddingRow` decodes BF16 rows on
  // demand). For GGUF checkpoints, open a zero-copy `GgufRowReader` directly
  // over the mmap'd tensor so multi-GB Q6_K/Q8_0 PLE tables are never
  // transcoded at startup.
  TensorHandle per_layer_embedding_table = TensorHandle::Invalid();
  GgufRowReader per_layer_gguf_reader;
  int per_layer_vocab_size = 0;
  // A `CreatePerLayerInputProvider` trait supplies the per-layer inputs, so
  // its per-layer embedding table (if any) is not loaded. The provider is
  // created here, before the checkpoint hooks are registered, for the same
  // reason: providers that read from `weights` see the raw checkpoint tensors.
  constexpr bool kHasPerLayerInputProvider =
      runtime_internal::HasCreatePerLayerInputProvider<T>::value;
  std::unique_ptr<PerLayerInputProvider> per_layer_input_provider;
  if constexpr (kHasPerLayerInputProvider) {
    if (layout.HasPerLayerInputs()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          per_layer_input_provider,
          T::CreatePerLayerInputProvider(config, options, weights));
      if (per_layer_input_provider == nullptr) {
        return absl::FailedPreconditionError(absl::StrCat(
            T::kName,
            ": CreatePerLayerInputProvider returned null for a layout with "
            "per-layer inputs"));
      }
    }
  }
  if (layout.HasPerLayerInputs() && !kHasPerLayerInputProvider) {
    if constexpr (runtime_internal::HasPerLayerEmbeddingTensorName<T>::value) {
      const absl::string_view ple_name = T::PerLayerEmbeddingTensorName();
      if (!ple_name.empty()) {
        bool opened_gguf_reader = false;
        if (gguf_loader != nullptr && gguf_graph_to_checkpoint != nullptr) {
          if (auto it = gguf_graph_to_checkpoint->find(ple_name);
              it != gguf_graph_to_checkpoint->end()) {
            LRT_TENSOR_ASSIGN_OR_RETURN(
                per_layer_gguf_reader,
                GgufLoader::CreateRowReader(gguf_loader, it->second));
            if (per_layer_gguf_reader.rows() <= 0 ||
                per_layer_gguf_reader.cols() !=
                    layout.TotalPerLayerInputDim()) {
              return absl::FailedPreconditionError(
                  absl::StrCat("Per-layer embedding table '", ple_name,
                               "' must have shape [>0, ",
                               layout.TotalPerLayerInputDim(), "]"));
            }
            per_layer_vocab_size = per_layer_gguf_reader.rows();
            opened_gguf_reader = true;
          }
        }
        if (!opened_gguf_reader) {
          LRT_TENSOR_ASSIGN_OR_RETURN(per_layer_embedding_table,
                                      weights.Get(ple_name));
          const Shape& ple_shape = per_layer_embedding_table.GetShape();
          if (ple_shape.size() != 2 || ple_shape[0] <= 0 ||
              ple_shape[1] != layout.TotalPerLayerInputDim()) {
            return absl::FailedPreconditionError(
                absl::StrCat("Per-layer embedding table '", ple_name,
                             "' must have shape [>0, ",
                             layout.TotalPerLayerInputDim(), "]"));
          }
          per_layer_vocab_size = ple_shape[0];
          if (per_layer_embedding_table.GetQuantization() != nullptr) {
            LRT_TENSOR_RETURN_IF_ERROR(QuantizedScaleHooks().OnLoaded(
                ple_name, per_layer_embedding_table));
          }
        }
      }
    }
  }
  const bool use_blockwise_int2 = backend->SupportsBlockwiseInt2();
  const bool has_quant_overrides =
      options.head_weight_quantization.has_value() ||
      options.ple_weight_quantization.has_value() ||
      options.q4_block_size > 0 || options.moe_q4_block_size > 0;
  if (is_tflite) {
    // Traits that register their own TFLite hooks own scale sanitization too.
    if constexpr (runtime_internal::HasRegisterTfliteCheckpointHooks<
                      T>::value) {
      T::RegisterTfliteCheckpointHooks(weights, config);
    } else {
      weights.Register<QuantizedScaleHooks>();
    }
  } else if (is_gguf) {
    if (has_quant_overrides) {
      return absl::UnimplementedError(absl::StrCat(
          T::kName,
          " runtime does not support mixed-precision quantization or "
          "q4_block_size overrides for GGUF checkpoints"));
    }
    if (options.weight_quantization == WeightQuantization::kQ4_0 ||
        options.weight_quantization == WeightQuantization::kInt4Channel ||
        options.weight_quantization == WeightQuantization::kMixedQ2Q4Channel ||
        options.weight_quantization == WeightQuantization::kMixedQ2ChannelQ4) {
      NamePredicate is_linear = [](absl::string_view name) {
        if constexpr (runtime_internal::HasIsGgufLinearWeight<T>::value) {
          return T::IsGgufLinearWeight(name);
        } else {
          return runtime_internal::IsGgufLinearWeight(name);
        }
      };
      if (gguf_loader != nullptr && gguf_graph_to_checkpoint != nullptr &&
          runtime_internal::GgufHasLossyLinearRequantization(
              *gguf_loader, *gguf_graph_to_checkpoint,
              options.weight_quantization, is_linear)) {
        ABSL_LOG(WARNING)
            << "Requesting load-time RTN quantization (--weights="
            << WeightQuantizationName(options.weight_quantization)
            << ") on a GGUF checkpoint; already-quantized tensors will be "
               "re-quantized with potential accuracy loss (for example, "
               "re-quantizing Q4_0 to INT2). Use --weights=none to preserve "
               "checkpoint quantization.";
      }
      weights.Register<LinearWeightQuantizationHooks>(
          options.weight_quantization, std::move(is_linear),
          use_blockwise_int2);
    }
    T::RegisterGgufCheckpointHooks(weights, config);
  } else {
    if constexpr (runtime_internal::HasRegisterCheckpointHooksWithOptions<
                      T>::value) {
      T::RegisterCheckpointHooks(weights, options);
    } else {
      if (has_quant_overrides) {
        return absl::UnimplementedError(absl::StrCat(
            T::kName,
            " runtime does not support head/ple weight quantization or "
            "q4_block_size/moe_q4_block_size overrides"));
      }
      if constexpr (runtime_internal::
                        HasRegisterCheckpointHooksWithBlockwiseInt2<T>::value) {
        T::RegisterCheckpointHooks(weights, options.weight_quantization,
                                   use_blockwise_int2);
      } else {
        T::RegisterCheckpointHooks(weights, options.weight_quantization);
      }
    }
  }
  bool quantize_head = false;
  Type head_type = Type::kFP32;
  if (embedding_table.GetStatus().ok()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        quantize_head,
        runtime_internal::PrepareEmbeddingTable(
            options, embedding_name, layout.vocab_size, layout.hidden_size,
            weights, embedding_table, tie_word_embeddings, use_blockwise_int2));
    head_type = embedding_table.GetType();
    if (tie_word_embeddings) {
      if (auto tied_head = weights.Get(embedding_name); tied_head.ok()) {
        head_type = tied_head->GetType();
      }
    }
    if (embedding_gguf_reader.valid()) {
      // Host `Embed()` reads directly from the mmap'd GGUF row reader; release
      // the raw table copy immediately to cut peak and steady-state RSS.
      embedding_table = TensorHandle::Invalid();
    }
  }

  std::unique_ptr<TextDecoderRuntime> runtime(
      new TextDecoderRuntime(config, std::move(backend), std::move(weights),
                             std::move(tokenizer), options));
  runtime->per_layer_input_provider_ = std::move(per_layer_input_provider);
  runtime->embedding_table_ = std::move(embedding_table);
  runtime->embedding_gguf_reader_ = std::move(embedding_gguf_reader);
  runtime->per_layer_embedding_table_ = std::move(per_layer_embedding_table);
  runtime->per_layer_gguf_reader_ = std::move(per_layer_gguf_reader);
  runtime->skip_weight_data_ = std::move(skip_weight_data);
  std::move(clear_skip_on_error).Cancel();
  runtime->per_layer_vocab_size_ = per_layer_vocab_size;
  runtime->is_gguf_ = is_gguf;
  runtime->is_tflite_ = is_tflite;
  runtime->quantize_tied_head_ = quantize_head;
  runtime->memory_stages_ = std::move(memory_stages);
  runtime->RecordMemoryStage("created");
  const absl::string_view head_label =
      head_type == Type::kI2
          ? "INT2"
          : (head_type == Type::kI4
                 ? "INT4"
                 : ((quantize_head || head_type == Type::kI8) ? "INT8"
                                                              : "FP32"));
  ABSL_LOG(INFO) << T::kName << " runtime: " << num_tensors
                 << " text decoder tensors, " << layout.num_layers()
                 << " layers, vocab " << layout.vocab_size << ", backend "
                 << runtime->backend_name() << ", max_seq_len "
                 << options.max_seq_len << ", source " << source_label
                 << ", weights "
                 << (is_tflite
                         ? absl::string_view("tflite_qat")
                         : WeightQuantizationName(options.weight_quantization))
                 << ", "
                 << (tie_word_embeddings
                         ? absl::StrCat("tied head ", head_label)
                         : std::string("untied head"));
  return runtime;
}

template <class T>
TextDecoderRuntime<T>::TextDecoderRuntime(const Config& config,
                                          std::unique_ptr<Backend> backend,
                                          LazyTensorMapping weights,
                                          std::unique_ptr<Tokenizer> tokenizer,
                                          const RuntimeOptions& options)
    : config_(config),
      layout_(T::Layout(config)),
      backend_(std::move(backend)),
      weights_(std::move(weights)),
      tokenizer_(std::move(tokenizer)),
      embedding_table_(TensorHandle::Invalid()),
      max_seq_len_(options.max_seq_len),
      prefill_chunk_size_(options.prefill_chunk_size),
      release_prefill_pass_after_run_(options.release_prefill_pass_after_run),
      enable_performance_reporting_(options.enable_performance_reporting),
      weight_quantization_(options.weight_quantization),
      quantize_tied_head_(options.quantize_tied_head) {
  if (enable_performance_reporting_) backend_->SetPerformanceReporting(true);
  absl::Span<const int> default_buckets;
  if constexpr (runtime_internal::HasDefaultFixedPrefillBuckets<T>::value) {
    if (backend_->PrefersFixedPrefillShapes() &&
        !options.release_prefill_pass_after_run) {
      default_buckets = T::kDefaultFixedPrefillBuckets;
    }
  }
  prefill_buckets_ =
      runtime_internal::ResolvePrefillBuckets(options, default_buckets);
  prefill_buckets_ = runtime_internal::CapCpuPrefillBuckets(
      std::move(prefill_buckets_), backend_->Name(), layout_.hidden_size);
  prefill_chunk_size_ = runtime_internal::CapCpuPrefillChunkSize(
      prefill_chunk_size_, backend_->Name(), layout_.hidden_size);
  int default_max_tokens = 0;
  if constexpr (runtime_internal::HasDefaultBucketedPrefillMaxTokens<
                    T>::value) {
    default_max_tokens = T::kDefaultBucketedPrefillMaxTokens;
  }
  bucketed_prefill_max_tokens_ =
      runtime_internal::ResolveBucketedPrefillMaxTokens(
          options, !default_buckets.empty(), default_max_tokens);
  if (!backend_->SupportsDeviceState()) {
    runtime_internal::InitHostCaches(layout_, max_seq_len_, &key_caches_,
                                     &value_caches_, &conv_states_,
                                     &recurrent_states_);
  }
}

template <class T>
void TextDecoderRuntime<T>::ReleasePrefillPass() {
  if (enable_performance_reporting_) {
    released_prefill_report_ = PassPerformanceReport{
        PassPerformanceReport::Phase::kPrefill, prefill_seq_len_,
        prefill_cache_len_, prefill_pass_->PerformanceReportJson()};
  }
  prefill_pass_.reset();
  prefill_seq_len_ = 0;
  prefill_cache_len_ = 0;
  prefill_last_token_only_ = false;
  prefill_kv_only_ = false;
}

template <class T>
std::vector<PassPerformanceReport> TextDecoderRuntime<T>::PerformancePasses()
    const {
  using Phase = PassPerformanceReport::Phase;
  std::vector<PassPerformanceReport> passes;
  if (!enable_performance_reporting_) return passes;
  if (prefill_pass_) {
    passes.push_back({Phase::kPrefill, prefill_seq_len_, prefill_cache_len_,
                      prefill_pass_->PerformanceReportJson()});
  } else if (released_prefill_report_) {
    passes.push_back(*released_prefill_report_);
  }
  for (const int bucket : prefill_buckets_) {
    if (auto it = initial_append_passes_.find(bucket);
        it != initial_append_passes_.end()) {
      passes.push_back(
          {Phase::kPrefill, bucket, 0, it->second->PerformanceReportJson()});
    }
    if (auto it = append_passes_.find(bucket); it != append_passes_.end()) {
      passes.push_back({Phase::kPrefill, bucket, max_seq_len_,
                        it->second->PerformanceReportJson()});
    }
  }
  if (decode_pass_) {
    passes.push_back({Phase::kDecode, 1, max_seq_len_,
                      decode_pass_->PerformanceReportJson()});
  }
  return passes;
}

template <class T>
absl::Status TextDecoderRuntime<T>::ResetSequence() {
  LRT_TENSOR_RETURN_IF_ERROR(DrainPendingDeferredStep());
  position_ = 0;
  if (backend_->SupportsDeviceState()) {
    return backend_->ResetState(config_, max_seq_len_);
  }
  runtime_internal::ResetHostCaches(layout_, &key_caches_, &value_caches_,
                                    &conv_states_, &recurrent_states_);
  return absl::OkStatus();
}

template <class T>
void TextDecoderRuntime<T>::Reset() {
  absl::Status status = ResetSequence();
  if (!status.ok()) {
    ABSL_LOG(ERROR) << "Failed to reset device state: " << status;
  }
}

template <class T>
absl::StatusOr<ForwardOutputs> TextDecoderRuntime<T>::RunCachedStep(
    ForwardPass* pass, absl::Span<const int> chunk, bool last_token_logits_only,
    bool sample_argmax_only, bool skip_logits, int sample_top_k) {
  LRT_TENSOR_RETURN_IF_ERROR(DrainPendingDeferredStep());
  return runtime_internal::RunCachedForwardStep(
      pass, layout_, embedding_table_, max_seq_len_,
      backend_->SupportsDeviceTokenEmbedding(),
      backend_->SupportsDeviceMaskAndRope(), backend_->SupportsDeviceState(),
      chunk, last_token_logits_only, sample_argmax_only, skip_logits,
      &position_, &key_caches_, &value_caches_, &conv_states_,
      &recurrent_states_, &step_scratch_, per_layer_embedding_table_,
      per_layer_vocab_size_,
      per_layer_gguf_reader_.valid() ? &per_layer_gguf_reader_ : nullptr,
      embedding_gguf_reader_.valid() ? &embedding_gguf_reader_ : nullptr,
      sample_top_k, per_layer_input_provider_.get(),
      enable_performance_reporting_ ? &host_row_io_ : nullptr);
}

template <class T>
absl::StatusOr<ForwardOutputs> TextDecoderRuntime<T>::RunChunkedPrefillInternal(
    absl::Span<const int> tokens, bool last_token_logits_only,
    bool sample_argmax_only, int sample_top_k) {
  const int seq_len = static_cast<int>(tokens.size());
  const int chunk_size = prefill_chunk_size_;
  const bool use_kv_only =
      last_token_logits_only && UseKvOnlyPrefixInAppend() && seq_len >= 2;
  const int chunk_limit = use_kv_only ? (seq_len - 1) : seq_len;
  LRT_TENSOR_RETURN_IF_ERROR(ResetSequence());
  last_prefill_compile_duration_ = absl::ZeroDuration();
  last_prefill_run_duration_ = absl::ZeroDuration();

  ForwardOutputs final_outputs;
  std::vector<float> all_logits;
  if (!last_token_logits_only) {
    all_logits.reserve(static_cast<size_t>(seq_len) * layout_.vocab_size);
  }

  ForwardPass* reusable_append_pass = nullptr;
  if (last_token_logits_only && use_kv_only == UseKvOnlyPrefixInAppend()) {
    if (auto it = append_passes_.find(chunk_size); it != append_passes_.end()) {
      reusable_append_pass = it->second.get();
    }
  }

  int offset = 0;
  while (offset + chunk_size <= chunk_limit) {
    ForwardPass* active_pass = reusable_append_pass;
    if (active_pass == nullptr) {
      if (prefill_pass_ == nullptr || prefill_seq_len_ != chunk_size ||
          prefill_cache_len_ != max_seq_len_ ||
          prefill_last_token_only_ != last_token_logits_only ||
          prefill_kv_only_ != use_kv_only) {
        prefill_pass_.reset();
        released_prefill_report_.reset();
        const absl::Time compile_start = absl::Now();
        if (use_kv_only) {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              prefill_pass_,
              backend_->CompileKvOnlyPrefix(config_, weights_, chunk_size,
                                            /*cache_len=*/max_seq_len_));
        } else {
          LRT_TENSOR_ASSIGN_OR_RETURN(
              prefill_pass_, backend_->Compile(config_, weights_, chunk_size,
                                               /*cache_len=*/max_seq_len_,
                                               last_token_logits_only));
        }
        prefill_seq_len_ = chunk_size;
        prefill_cache_len_ = max_seq_len_;
        prefill_last_token_only_ = last_token_logits_only;
        prefill_kv_only_ = use_kv_only;
        last_prefill_compile_duration_ += absl::Now() - compile_start;
        RecordMemoryStage("prefill_compiled");
      }
      active_pass = prefill_pass_.get();
    }
    const bool is_final_chunk =
        !use_kv_only && (offset + chunk_size == seq_len);
    const absl::Time run_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ForwardOutputs chunk_out,
        RunCachedStep(active_pass, tokens.subspan(offset, chunk_size),
                      last_token_logits_only,
                      sample_argmax_only && is_final_chunk,
                      /*skip_logits=*/use_kv_only ||
                          (last_token_logits_only && !is_final_chunk),
                      is_final_chunk ? sample_top_k : 0));
    last_prefill_run_duration_ += absl::Now() - run_start;
    if (!last_token_logits_only) {
      all_logits.insert(all_logits.end(), chunk_out.logits.begin(),
                        chunk_out.logits.end());
    } else if (is_final_chunk) {
      final_outputs = std::move(chunk_out);
    }
    offset += chunk_size;
  }

  if (release_prefill_pass_after_run_ &&
      !backend_->SharesWeightsAcrossPasses() && prefill_pass_ != nullptr) {
    ReleasePrefillPass();
  }

  while (offset < seq_len) {
    if (decode_pass_ == nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
      last_prefill_compile_duration_ += last_decode_compile_duration_;
    }
    const bool is_final_token = (offset + 1 == seq_len);
    const absl::Time run_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ForwardOutputs step_out,
        RunCachedStep(decode_pass_.get(), tokens.subspan(offset, 1),
                      /*last_token_logits_only=*/true,
                      sample_argmax_only && is_final_token,
                      /*skip_logits=*/last_token_logits_only && !is_final_token,
                      is_final_token ? sample_top_k : 0));
    last_prefill_run_duration_ += absl::Now() - run_start;
    if (!last_token_logits_only) {
      all_logits.insert(all_logits.end(), step_out.logits.begin(),
                        step_out.logits.end());
    } else if (is_final_token) {
      final_outputs = std::move(step_out);
    }
    ++offset;
  }

  if (!last_token_logits_only) {
    final_outputs.logits = std::move(all_logits);
  }
  ReleaseLoadedWeightsIfCached();
  return final_outputs;
}

template <class T>
absl::StatusOr<ForwardOutputs> TextDecoderRuntime<T>::RunPrefillInternal(
    absl::Span<const int> tokens, bool last_token_logits_only,
    bool sample_argmax_only, int sample_top_k) {
  const int seq_len = static_cast<int>(tokens.size());
  if (seq_len <= 0) {
    return absl::InvalidArgumentError("Prefill needs at least one token");
  }
  if (seq_len > max_seq_len_) {
    return absl::InvalidArgumentError(absl::StrCat(
        "prompt of ", seq_len, " tokens exceeds max_seq_len ", max_seq_len_));
  }
  for (const int token : tokens) {
    if (token < 0 || token >= layout_.vocab_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("token ", token, " is outside the vocabulary (",
                       layout_.vocab_size, ")"));
    }
  }
  const bool use_chunk_kv_only =
      last_token_logits_only && UseKvOnlyPrefixInAppend() && seq_len >= 2;
  if (prefill_chunk_size_ > 0 &&
      (use_chunk_kv_only ? (seq_len - 1) : seq_len) >= prefill_chunk_size_) {
    return RunChunkedPrefillInternal(tokens, last_token_logits_only,
                                     sample_argmax_only, sample_top_k);
  }
  const bool use_kv_only =
      last_token_logits_only && HasKvOnlyPrefix() && seq_len >= 2;
  if (last_token_logits_only && UseBucketsForPrefill(seq_len)) {
    // The fixed `prefill_buckets` passes (then decode steps) from the start of
    // a new sequence (`RunAppend` resets the state at position 0).
    position_ = 0;
    return RunAppend(tokens, sample_argmax_only, sample_top_k);
  }
  LRT_TENSOR_RETURN_IF_ERROR(ResetSequence());
  last_prefill_compile_duration_ = absl::ZeroDuration();
  if (use_kv_only) {
    const int prefix_len = seq_len - 1;
    if (prefill_pass_ == nullptr || prefill_seq_len_ != prefix_len ||
        prefill_cache_len_ != 0 || !prefill_kv_only_) {
      prefill_pass_.reset();
      released_prefill_report_.reset();
      const absl::Time start = absl::Now();
      LRT_TENSOR_ASSIGN_OR_RETURN(
          prefill_pass_,
          backend_->CompileKvOnlyPrefix(config_, weights_, prefix_len,
                                        /*cache_len=*/0));
      prefill_seq_len_ = prefix_len;
      prefill_cache_len_ = 0;
      prefill_last_token_only_ = true;
      prefill_kv_only_ = true;
      last_prefill_compile_duration_ = absl::Now() - start;
      ABSL_LOG(INFO) << "Compiled the KV-only prefix pass for " << prefix_len
                     << " tokens on " << backend_name() << " in "
                     << last_prefill_compile_duration_;
      RecordMemoryStage("prefill_compiled");
    }

    const absl::Time run_start = absl::Now();
    LRT_TENSOR_RETURN_IF_ERROR(
        runtime_internal::RunUncachedPrefillStep(
            prefill_pass_.get(), layout_, embedding_table_, max_seq_len_,
            backend_->SupportsDeviceTokenEmbedding(),
            backend_->SupportsDeviceMaskAndRope(),
            backend_->SupportsDeviceState(), tokens.first(prefix_len),
            /*last_token_logits_only=*/true, /*sample_argmax_only=*/false,
            /*skip_logits=*/true, &position_, &key_caches_, &value_caches_,
            &conv_states_, &recurrent_states_, per_layer_embedding_table_,
            per_layer_vocab_size_,
            per_layer_gguf_reader_.valid() ? &per_layer_gguf_reader_ : nullptr,
            embedding_gguf_reader_.valid() ? &embedding_gguf_reader_ : nullptr,
            /*sample_top_k=*/0, per_layer_input_provider_.get(),
            enable_performance_reporting_ ? &host_row_io_ : nullptr)
            .status());
    absl::Duration run_dur = absl::Now() - run_start;
    if (release_prefill_pass_after_run_ &&
        !backend_->SharesWeightsAcrossPasses()) {
      ReleasePrefillPass();
    }

    if (decode_pass_ == nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
      last_prefill_compile_duration_ += last_decode_compile_duration_;
    }
    const absl::Time final_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ForwardOutputs outputs,
        RunCachedStep(decode_pass_.get(), tokens.last(1),
                      /*last_token_logits_only=*/true, sample_argmax_only,
                      /*skip_logits=*/false, sample_top_k));
    run_dur += absl::Now() - final_start;
    last_prefill_run_duration_ = run_dur;
    ABSL_LOG(INFO) << "Executed KV-only prefix + final token prefill for "
                   << seq_len << " tokens on " << backend_name() << " in "
                   << run_dur << " ("
                   << seq_len / absl::ToDoubleSeconds(run_dur) << " tok/s)";
    ReleaseLoadedWeightsIfCached();
    return outputs;
  }

  if (prefill_pass_ == nullptr || prefill_seq_len_ != seq_len ||
      prefill_cache_len_ != 0 ||
      prefill_last_token_only_ != last_token_logits_only || prefill_kv_only_) {
    prefill_pass_.reset();
    released_prefill_report_.reset();
    const absl::Time start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        prefill_pass_,
        backend_->Compile(config_, weights_, seq_len, /*cache_len=*/0,
                          last_token_logits_only));
    prefill_seq_len_ = seq_len;
    prefill_cache_len_ = 0;
    prefill_last_token_only_ = last_token_logits_only;
    prefill_kv_only_ = false;
    last_prefill_compile_duration_ = absl::Now() - start;
    ABSL_LOG(INFO) << "Compiled the prefill pass for " << seq_len
                   << " tokens on " << backend_name() << " in "
                   << last_prefill_compile_duration_;
    RecordMemoryStage("prefill_compiled");
  }

  const absl::Time run_start = absl::Now();
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ForwardOutputs outputs,
      runtime_internal::RunUncachedPrefillStep(
          prefill_pass_.get(), layout_, embedding_table_, max_seq_len_,
          backend_->SupportsDeviceTokenEmbedding(),
          backend_->SupportsDeviceMaskAndRope(),
          backend_->SupportsDeviceState(), tokens, last_token_logits_only,
          sample_argmax_only, /*skip_logits=*/false, &position_, &key_caches_,
          &value_caches_, &conv_states_, &recurrent_states_,
          per_layer_embedding_table_, per_layer_vocab_size_,
          per_layer_gguf_reader_.valid() ? &per_layer_gguf_reader_ : nullptr,
          embedding_gguf_reader_.valid() ? &embedding_gguf_reader_ : nullptr,
          sample_top_k, per_layer_input_provider_.get(),
          enable_performance_reporting_ ? &host_row_io_ : nullptr));
  const absl::Duration run_dur = absl::Now() - run_start;
  last_prefill_run_duration_ = run_dur;
  ABSL_LOG(INFO) << "Executed the prefill pass for " << seq_len << " tokens on "
                 << backend_name() << " in " << run_dur << " ("
                 << seq_len / absl::ToDoubleSeconds(run_dur) << " tok/s)";
  if (release_prefill_pass_after_run_ &&
      !backend_->SharesWeightsAcrossPasses()) {
    ReleasePrefillPass();
  }
  ReleaseLoadedWeightsIfCached();
  return outputs;
}

template <class T>
absl::StatusOr<std::vector<float>> TextDecoderRuntime<T>::Prefill(
    absl::Span<const int> tokens, bool last_token_logits_only) {
  LRT_TENSOR_ASSIGN_OR_RETURN(ForwardOutputs outputs,
                              RunPrefillInternal(tokens, last_token_logits_only,
                                                 /*sample_argmax_only=*/false));
  // Model graphs may ignore `last_token_logits_only` and return every
  // position; keep only the last one then.
  const size_t vocab = static_cast<size_t>(layout_.vocab_size);
  if (last_token_logits_only && outputs.logits.size() > vocab) {
    const absl::Span<const float> last_row =
        absl::MakeConstSpan(outputs.logits).last(vocab);
    return std::vector<float>(last_row.begin(), last_row.end());
  }
  return std::move(outputs.logits);
}

template <class T>
absl::StatusOr<int> TextDecoderRuntime<T>::PrefillNextToken(
    absl::Span<const int> tokens) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ForwardOutputs outputs,
      RunPrefillInternal(tokens, /*last_token_logits_only=*/true,
                         /*sample_argmax_only=*/true));
  if (outputs.sampled_token.has_value()) {
    return *outputs.sampled_token;
  }
  return ArgMax(absl::MakeConstSpan(outputs.logits).last(layout_.vocab_size));
}

template <class T>
absl::Status TextDecoderRuntime<T>::CompileDecodePass() {
  const absl::Time start = absl::Now();
  LRT_TENSOR_ASSIGN_OR_RETURN(
      decode_pass_, backend_->Compile(config_, weights_, /*seq_len=*/1,
                                      /*cache_len=*/max_seq_len_));
  last_decode_compile_duration_ = absl::Now() - start;
  ABSL_LOG(INFO) << "Compiled the decode pass (cache capacity " << max_seq_len_
                 << ") on " << backend_name() << " in "
                 << last_decode_compile_duration_;
  RecordMemoryStage("decode_compiled");
  if (!defer_weight_release_) {
    ReleaseLoadedWeightsIfCached();
  }
  return absl::OkStatus();
}

template <class T>
absl::StatusOr<ForwardOutputs> TextDecoderRuntime<T>::RunDecodeInternal(
    int token, bool sample_argmax_only) {
  if (position_ == 0) {
    return absl::FailedPreconditionError("Decode needs a Prefill first");
  }
  if (position_ >= max_seq_len_) {
    return absl::ResourceExhaustedError(absl::StrCat(
        "the sequence already holds max_seq_len (", max_seq_len_, ") tokens"));
  }
  last_decode_compile_duration_ = absl::ZeroDuration();
  if (decode_pass_ == nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
  }

  const absl::Time run_start = absl::Now();
  const int tokens[] = {token};
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ForwardOutputs outputs,
      RunCachedStep(decode_pass_.get(), tokens, /*last_token_logits_only=*/true,
                    sample_argmax_only));
  last_decode_run_duration_ = absl::Now() - run_start;
  return outputs;
}

template <class T>
absl::StatusOr<std::vector<float>> TextDecoderRuntime<T>::Decode(int token) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ForwardOutputs outputs,
      RunDecodeInternal(token, /*sample_argmax_only=*/false));
  return std::move(outputs.logits);
}

template <class T>
absl::StatusOr<int> TextDecoderRuntime<T>::DecodeNextToken(int token) {
  if (position_ == 0) {
    return absl::FailedPreconditionError("Decode needs a Prefill first");
  }
  if (position_ >= max_seq_len_) {
    return absl::ResourceExhaustedError(absl::StrCat(
        "the sequence already holds max_seq_len (", max_seq_len_, ") tokens"));
  }
  last_decode_compile_duration_ = absl::ZeroDuration();
  if (decode_pass_ == nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
  }
  if (CanPipelineSingleStep(/*top_k=*/0)) {
    int sampled = 0;
    LRT_TENSOR_RETURN_IF_ERROR(
        RunPipelinedSingleStep(token, /*top_k=*/0, &sampled, nullptr));
    return sampled;
  }
  // `RunDecodeInternal` resets `last_decode_compile_duration_`: keep the time
  // of compiling `decode_pass_` above.
  const absl::Duration compile_duration = last_decode_compile_duration_;
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ForwardOutputs outputs,
      RunDecodeInternal(token, /*sample_argmax_only=*/true));
  last_decode_compile_duration_ = compile_duration;
  if (outputs.sampled_token.has_value()) {
    return *outputs.sampled_token;
  }
  return ArgMax(outputs.logits);
}

template <class T>
absl::StatusOr<std::vector<int>> TextDecoderRuntime<T>::DecodeGreedy(
    int token, int max_tokens) {
  return RunDecode(
      token, max_tokens, /*sampler=*/nullptr, {}, [](int) { return false; },
      /*may_stop_early=*/false);
}

template <class T>
absl::StatusOr<std::vector<int>> TextDecoderRuntime<T>::DecodeGreedy(
    int token, int max_tokens, absl::FunctionRef<bool(int)> stop) {
  return RunDecode(token, max_tokens, /*sampler=*/nullptr, {}, stop,
                   /*may_stop_early=*/true);
}

template <class T>
absl::StatusOr<std::vector<int>> TextDecoderRuntime<T>::DecodeSampled(
    int token, int max_tokens, Sampler& sampler, std::vector<int> history) {
  return RunDecode(
      token, max_tokens, sampler.options().IsPureGreedy() ? nullptr : &sampler,
      std::move(history), [](int) { return false; },
      /*may_stop_early=*/false);
}

template <class T>
absl::StatusOr<std::vector<int>> TextDecoderRuntime<T>::DecodeSampled(
    int token, int max_tokens, Sampler& sampler, std::vector<int> history,
    absl::FunctionRef<bool(int)> stop) {
  return RunDecode(token, max_tokens,
                   sampler.options().IsPureGreedy() ? nullptr : &sampler,
                   std::move(history), stop, /*may_stop_early=*/true);
}

template <class T>
absl::StatusOr<std::vector<int>> TextDecoderRuntime<T>::RunDecode(
    int token, int max_tokens, Sampler* sampler, std::vector<int> history,
    absl::FunctionRef<bool(int)> stop, bool may_stop_early) {
  decode_step_durations_.clear();
  last_decode_pipelined_ = false;
  last_decode_timing_breakdown_ = {};
  std::vector<int> tokens;
  if (max_tokens <= 0) return tokens;
  if (position_ == 0) {
    return absl::FailedPreconditionError("Decode needs a Prefill first");
  }
  if (position_ >= max_seq_len_) {
    return absl::ResourceExhaustedError(absl::StrCat(
        "the sequence already holds max_seq_len (", max_seq_len_, ") tokens"));
  }
  LRT_TENSOR_RETURN_IF_ERROR(DrainPendingDeferredStep());
  last_decode_compile_duration_ = absl::ZeroDuration();
  if (decode_pass_ == nullptr) {
    LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
  }
  const absl::Duration compile_duration = last_decode_compile_duration_;
  const int num_steps = std::min(max_tokens, max_seq_len_ - position_);
  // The sampler draws from the top-k logits of the steps.
  const bool device_top_k =
      sampler == nullptr ||
      (sampler->options().repetition_penalty == 1.0f &&
       sampler->options().top_k > 0 &&
       sampler->options().top_k <= decode_pass_->MaxDeferredTopK() &&
       sampler->options().top_k < layout_.vocab_size);
  const bool profiling = [&] {
    const char* prof = std::getenv("LRT_PROFILE");
    return prof != nullptr &&
           (absl::string_view(prof) == "1" || absl::string_view(prof) == "2");
  }();
  if (!profiling && device_top_k && decode_pass_->SupportsDeferredSteps() &&
      backend_->SupportsDeviceState() &&
      !backend_->SupportsDeviceTokenEmbedding() &&
      (!may_stop_early ||
       runtime_internal::LayoutAllowsDroppedDecodeStep(layout_))) {
    last_decode_pipelined_ = true;
    return RunPipelinedDecode(token, num_steps, sampler, stop);
  }
  tokens.reserve(num_steps);
  for (int i = 0; i < num_steps; ++i) {
    if (sampler == nullptr) {
      LRT_TENSOR_ASSIGN_OR_RETURN(token, DecodeNextToken(token));
    } else {
      history.push_back(token);
      LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> logits,
                                  Decode(token));
      token = sampler->Sample(logits, history);
    }
    decode_step_durations_.push_back(last_decode_run_duration_);
    tokens.push_back(token);
    if (stop(token)) break;
  }
  last_decode_compile_duration_ = compile_duration;
  return tokens;
}

template <class T>
absl::StatusOr<int64_t> TextDecoderRuntime<T>::EnqueuePipelinedDecodeStep(
    ForwardPass* pass, int pos, int top_k) {
  MaskAndRopeTables tables;
  if (!backend_->SupportsDeviceMaskAndRope()) {
    tables = MakeMaskAndRopeTables(layout_, pos, /*seq_len=*/1, max_seq_len_);
  }
  ForwardInputs inputs;
  tables.BindTo(&inputs);
  inputs.start_pos = pos;
  inputs.last_token_logits_only = true;
  inputs.sample_argmax_only = top_k == 0;
  inputs.sample_top_k = top_k;
  return pass->EnqueueDeferredStep(inputs);
}

template <class T>
bool TextDecoderRuntime<T>::CanPipelineSingleStep(int top_k) const {
  if (decode_pass_ == nullptr || !decode_pass_->SupportsDeferredSteps() ||
      !backend_->SupportsDeviceState() ||
      backend_->SupportsDeviceTokenEmbedding() ||
      !runtime_internal::LayoutAllowsDroppedDecodeStep(layout_)) {
    return false;
  }
  if (const char* prof = std::getenv("LRT_PROFILE");
      prof != nullptr &&
      (absl::string_view(prof) == "1" || absl::string_view(prof) == "2")) {
    return false;
  }
  if (top_k == 0) return true;
  return top_k > 0 && top_k <= decode_pass_->MaxDeferredTopK() &&
         top_k < layout_.vocab_size;
}

template <class T>
absl::Status TextDecoderRuntime<T>::DrainPendingDeferredStep() {
  if (!pending_deferred_step_.has_value()) return absl::OkStatus();
  pending_deferred_step_.reset();
  if (decode_pass_ == nullptr) return absl::OkStatus();
  return decode_pass_->DrainDeferredSteps();
}

template <class T>
absl::Status TextDecoderRuntime<T>::RunPipelinedSingleStep(
    int token, int top_k, int* sampled_token, TopKLogits* top_k_out) {
  ForwardPass* const pass = decode_pass_.get();
  bool succeeded = false;
  absl::Cleanup drain_on_error = [this, pass, &succeeded] {
    if (succeeded) return;
    pending_deferred_step_.reset();
    if (absl::Status s = pass->DrainDeferredSteps(); !s.ok()) {
      ABSL_LOG(ERROR) << "Draining deferred decode steps failed: " << s;
    }
  };
  const absl::Time step_start = absl::Now();
  int64_t id = -1;
  if (pending_deferred_step_.has_value() &&
      pending_deferred_step_->position == position_ &&
      pending_deferred_step_->top_k == top_k) {
    id = pending_deferred_step_->id;
    pending_deferred_step_.reset();
  } else {
    LRT_TENSOR_RETURN_IF_ERROR(DrainPendingDeferredStep());
    LRT_TENSOR_ASSIGN_OR_RETURN(
        id, EnqueuePipelinedDecodeStep(pass, position_, top_k));
  }
  LRT_TENSOR_RETURN_IF_ERROR(
      ProvidePipelinedStepToken(pass, id, position_, token));
  if (position_ + 1 < max_seq_len_) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const int64_t next_id,
        EnqueuePipelinedDecodeStep(pass, position_ + 1, top_k));
    pending_deferred_step_ = PendingDeferredStep{
        .id = next_id, .position = position_ + 1, .top_k = top_k};
  }
  const absl::Time wait_start = absl::Now();
  if (top_k == 0) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const int sampled, pass->WaitStepToken(id));
    if (sampled < 0 || sampled >= layout_.vocab_size) {
      return absl::InternalError(absl::StrCat("decoded token ", sampled,
                                              " is outside the vocabulary"));
    }
    *sampled_token = sampled;
  } else {
    std::vector<float> logits;
    std::vector<int> tokens;
    LRT_TENSOR_RETURN_IF_ERROR(pass->WaitStepTopK(id, &logits, &tokens));
    for (const int t : tokens) {
      if (t < 0 || t >= layout_.vocab_size) {
        return absl::InternalError(absl::StrCat("decoded top-k token ", t,
                                                " is outside the vocabulary"));
      }
    }
    *top_k_out =
        TopKLogits{.logits = std::move(logits), .tokens = std::move(tokens)};
  }
  const absl::Time now = absl::Now();
  ++position_;
  last_decode_run_duration_ = now - step_start;
  if (std::getenv("LRT_DECODE_TIMING") != nullptr) {
    single_step_pipe_host_time_ += wait_start - step_start;
    single_step_pipe_wait_time_ += now - wait_start;
    if (++single_step_pipe_timed_steps_ == 16) {
      ABSL_LOG(WARNING)
          << "LRT_DECODE_TIMING single_step_pipelined host_ms="
          << absl::ToDoubleMilliseconds(single_step_pipe_host_time_) / 16
          << " wait_ms="
          << absl::ToDoubleMilliseconds(single_step_pipe_wait_time_) / 16;
      single_step_pipe_timed_steps_ = 0;
      single_step_pipe_host_time_ = single_step_pipe_wait_time_ =
          absl::ZeroDuration();
    }
  }
  succeeded = true;
  return absl::OkStatus();
}

template <class T>
absl::Status TextDecoderRuntime<T>::ProvidePipelinedStepToken(ForwardPass* pass,
                                                              int64_t id,
                                                              int pos,
                                                              int token) {
  const int input_tokens[] = {token};
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> embedded,
                              Embed(input_tokens));
  std::vector<float> per_layer_inputs;
  if (layout_.HasPerLayerInputs()) {
    if (per_layer_input_provider_ != nullptr) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          per_layer_inputs,
          per_layer_input_provider_->Compute(pos, input_tokens));
      const int expected_width = layout_.TotalPerLayerInputDim();
      if (expected_width <= 0 ||
          per_layer_inputs.size() != static_cast<size_t>(expected_width)) {
        return absl::InvalidArgumentError(absl::StrCat(
            "PerLayerInputProvider returned ", per_layer_inputs.size(),
            " per-layer input values for 1 token; expected "
            "TotalPerLayerInputDim() = ",
            expected_width));
      }
    } else if (per_layer_gguf_reader_.valid()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          per_layer_inputs,
          runtime_internal::EmbedTokens(
              per_layer_embedding_table_, per_layer_vocab_size_,
              layout_.TotalPerLayerInputDim(), input_tokens,
              &per_layer_gguf_reader_,
              enable_performance_reporting_ ? &host_row_io_.per_layer
                                            : nullptr));
    } else if (per_layer_embedding_table_.GetStatus().ok()) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          per_layer_inputs,
          runtime_internal::EmbedTokens(
              per_layer_embedding_table_, per_layer_vocab_size_,
              layout_.TotalPerLayerInputDim(), input_tokens,
              /*embedding_gguf_reader=*/nullptr,
              enable_performance_reporting_ ? &host_row_io_.per_layer
                                            : nullptr));
    }
  }
  return pass->ProvideStepTokenInputs(id, embedded, per_layer_inputs);
}

template <class T>
absl::StatusOr<std::vector<int>> TextDecoderRuntime<T>::RunPipelinedDecode(
    int token, int num_steps, Sampler* sampler,
    absl::FunctionRef<bool(int)> stop) {
  ForwardPass* const pass = decode_pass_.get();
  // Ends the steps in flight on errors.
  absl::Cleanup drain = [pass] {
    if (absl::Status s = pass->DrainDeferredSteps(); !s.ok()) {
      ABSL_LOG(ERROR) << "Draining the decode steps failed: " << s;
    }
  };
  // `LRT_DECODE_TIMING=1`: the host time spent waiting for the tokens and
  // preparing the steps, per 16 tokens.
  const bool timing = std::getenv("LRT_DECODE_TIMING") != nullptr;
  absl::Duration wait_time;
  absl::Duration host_time;
  int timed_steps = 0;
  double provide_sum_ms = 0.0;
  int provide_count = 0;
  pass->ResetDecodeTimingBreakdown();

  std::vector<float> top_k_logits;
  std::vector<int> top_k_tokens;
  std::vector<int> tokens;
  tokens.reserve(num_steps);
  const int start = position_;
  const int top_k = sampler != nullptr ? sampler->options().top_k : 0;
  // Validate `token` before enqueuing step 0: a failure after enqueuing would
  // drain (and so execute) the step without advancing `position_`.
  if (token < 0 || token >= layout_.vocab_size) {
    std::move(drain).Cancel();
    return absl::InvalidArgumentError(
        absl::StrCat("token ", token, " is outside the vocabulary [0, ",
                     layout_.vocab_size, ")"));
  }
  absl::Time last = absl::Now();
  LRT_TENSOR_ASSIGN_OR_RETURN(int64_t pending,
                              EnqueuePipelinedDecodeStep(pass, start, top_k));
  LRT_TENSOR_RETURN_IF_ERROR(
      ProvidePipelinedStepToken(pass, pending, start, token));
  for (int i = 0; i < num_steps; ++i) {
    const absl::Time host_start = absl::Now();
    std::optional<int64_t> next;
    if (i + 1 < num_steps) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          next, EnqueuePipelinedDecodeStep(pass, start + i + 1, top_k));
    }
    const absl::Time wait_start = absl::Now();
    int sampled = 0;
    if (sampler == nullptr) {
      LRT_TENSOR_ASSIGN_OR_RETURN(sampled, pass->WaitStepToken(pending));
    } else {
      LRT_TENSOR_RETURN_IF_ERROR(
          pass->WaitStepTopK(pending, &top_k_logits, &top_k_tokens));
      sampled = sampler->SampleTopK(top_k_logits, top_k_tokens);
    }
    const absl::Time now = absl::Now();
    if (sampled < 0 || sampled >= layout_.vocab_size) {
      return absl::InternalError(absl::StrCat("decoded token ", sampled,
                                              " is outside the vocabulary"));
    }
    ++position_;
    decode_step_durations_.push_back(now - last);
    last = now;
    tokens.push_back(sampled);
    if (stop(sampled)) {
      std::move(drain).Cancel();
      LRT_TENSOR_RETURN_IF_ERROR(pass->DrainDeferredSteps());
      last_decode_run_duration_ = decode_step_durations_.back();
      last_decode_timing_breakdown_ = pass->LastDecodeTimingBreakdown();
      if (provide_count > 0) {
        last_decode_timing_breakdown_.provide_ms =
            provide_sum_ms / static_cast<double>(provide_count);
      }
      return tokens;
    }
    if (next.has_value()) {
      const absl::Time provide_start = absl::Now();
      LRT_TENSOR_RETURN_IF_ERROR(
          ProvidePipelinedStepToken(pass, *next, start + i + 1, sampled));
      provide_sum_ms += absl::ToDoubleMilliseconds(absl::Now() - provide_start);
      ++provide_count;
      pending = *next;
    }
    if (timing) {
      wait_time += now - wait_start;
      host_time += (wait_start - host_start) + (absl::Now() - now);
      if (++timed_steps == 16) {
        ABSL_LOG(WARNING) << "LRT_DECODE_TIMING pipelined wait_ms="
                          << absl::ToDoubleMilliseconds(wait_time) / 16
                          << " host_ms="
                          << absl::ToDoubleMilliseconds(host_time) / 16;
        timed_steps = 0;
        wait_time = host_time = absl::ZeroDuration();
      }
    }
  }
  std::move(drain).Cancel();
  last_decode_run_duration_ = decode_step_durations_.back();
  last_decode_timing_breakdown_ = pass->LastDecodeTimingBreakdown();
  if (provide_count > 0) {
    last_decode_timing_breakdown_.provide_ms =
        provide_sum_ms / static_cast<double>(provide_count);
  }
  return tokens;
}

template <class T>
absl::StatusOr<ForwardPass*> TextDecoderRuntime<T>::GetOrCompileAppendPass(
    int seq_len) {
  if (auto it = append_passes_.find(seq_len); it != append_passes_.end()) {
    return it->second.get();
  }
  // Compiling may run blocking uploads on the queue of a pending speculative
  // decode step (waiting for its token inputs): drain it first.
  LRT_TENSOR_RETURN_IF_ERROR(DrainPendingDeferredStep());
  const absl::Time start = absl::Now();
  std::unique_ptr<ForwardPass> pass;
  if (UseKvOnlyPrefixInAppend()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        pass, backend_->CompileKvOnlyPrefix(config_, weights_, seq_len,
                                            /*cache_len=*/max_seq_len_));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        pass, backend_->Compile(config_, weights_, seq_len,
                                /*cache_len=*/max_seq_len_,
                                /*last_token_logits_only=*/true));
  }
  const absl::Duration duration = absl::Now() - start;
  last_prefill_compile_duration_ += duration;
  ABSL_LOG(INFO) << "Compiled the " << seq_len << "-token append pass (cache "
                 << "capacity " << max_seq_len_ << ") on " << backend_name()
                 << " in " << duration;
  RecordMemoryStage("prefill_compiled");
  ForwardPass* const raw = pass.get();
  append_passes_.emplace(seq_len, std::move(pass));
  return raw;
}

template <class T>
absl::StatusOr<ForwardPass*>
TextDecoderRuntime<T>::GetOrCompileInitialAppendPass(int seq_len) {
  if (auto it = initial_append_passes_.find(seq_len);
      it != initial_append_passes_.end()) {
    return it->second.get();
  }
  // See `GetOrCompileAppendPass`.
  LRT_TENSOR_RETURN_IF_ERROR(DrainPendingDeferredStep());
  const absl::Time start = absl::Now();
  std::unique_ptr<ForwardPass> pass;
  if (UseKvOnlyPrefixInAppend()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        pass, backend_->CompileKvOnlyPrefix(config_, weights_, seq_len,
                                            /*cache_len=*/0));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        pass, backend_->Compile(config_, weights_, seq_len, /*cache_len=*/0,
                                /*last_token_logits_only=*/true));
  }
  const absl::Duration duration = absl::Now() - start;
  last_prefill_compile_duration_ += duration;
  ABSL_LOG(INFO) << "Compiled the " << seq_len
                 << "-token initial append pass (uncached) on "
                 << backend_name() << " in " << duration;
  RecordMemoryStage("prefill_compiled");
  ForwardPass* const raw = pass.get();
  initial_append_passes_.emplace(seq_len, std::move(pass));
  return raw;
}

template <class T>
absl::Status TextDecoderRuntime<T>::CheckAppend(
    absl::Span<const int> tokens) const {
  const int num_tokens = static_cast<int>(tokens.size());
  if (num_tokens <= 0) {
    return absl::InvalidArgumentError("Append needs at least one token");
  }
  if (position_ + num_tokens > max_seq_len_) {
    return absl::ResourceExhaustedError(
        absl::StrCat("appending ", num_tokens, " tokens to a sequence of ",
                     position_, " tokens exceeds max_seq_len ", max_seq_len_));
  }
  for (const int token : tokens) {
    if (token < 0 || token >= layout_.vocab_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("token ", token, " is outside the vocabulary (",
                       layout_.vocab_size, ")"));
    }
  }
  return absl::OkStatus();
}

template <class T>
absl::StatusOr<ForwardOutputs> TextDecoderRuntime<T>::RunAppend(
    absl::Span<const int> tokens, bool sample_argmax_only, int sample_top_k) {
  const int num_tokens = static_cast<int>(tokens.size());
  if (position_ == 0) {
    // The device state of a new runtime is not zeroed until the first reset.
    LRT_TENSOR_RETURN_IF_ERROR(ResetSequence());
  }
  last_prefill_compile_duration_ = absl::ZeroDuration();
  last_prefill_run_duration_ = absl::ZeroDuration();

  ForwardOutputs last_outputs;
  const bool use_kv_only = UseKvOnlyPrefixInAppend();
  const int bucket_limit = use_kv_only ? (num_tokens - 1) : num_tokens;
  int offset = 0;
  for (const int bucket : prefill_buckets_) {
    while (bucket_limit - offset >= bucket) {
      const bool is_last = !use_kv_only && (offset + bucket == num_tokens);
      if (position_ == 0 && offset == 0 && bucket >= kMinUncachedAppendBucket) {
        LRT_TENSOR_ASSIGN_OR_RETURN(ForwardPass * pass,
                                    GetOrCompileInitialAppendPass(bucket));
        const absl::Time run_start = absl::Now();
        LRT_TENSOR_ASSIGN_OR_RETURN(
            ForwardOutputs outputs,
            runtime_internal::RunUncachedPrefillStep(
                pass, layout_, embedding_table_, max_seq_len_,
                backend_->SupportsDeviceTokenEmbedding(),
                backend_->SupportsDeviceMaskAndRope(),
                backend_->SupportsDeviceState(), tokens.subspan(0, bucket),
                /*last_token_logits_only=*/true,
                /*sample_argmax_only=*/sample_argmax_only && is_last,
                /*skip_logits=*/use_kv_only || !is_last, &position_,
                &key_caches_, &value_caches_, &conv_states_, &recurrent_states_,
                per_layer_embedding_table_, per_layer_vocab_size_,
                per_layer_gguf_reader_.valid() ? &per_layer_gguf_reader_
                                               : nullptr,
                embedding_gguf_reader_.valid() ? &embedding_gguf_reader_
                                               : nullptr,
                is_last ? sample_top_k : 0, per_layer_input_provider_.get(),
                enable_performance_reporting_ ? &host_row_io_ : nullptr));
        last_prefill_run_duration_ += absl::Now() - run_start;
        if (is_last) last_outputs = std::move(outputs);
        offset += bucket;
        continue;
      }
      LRT_TENSOR_ASSIGN_OR_RETURN(ForwardPass * pass,
                                  GetOrCompileAppendPass(bucket));
      const absl::Time run_start = absl::Now();
      LRT_TENSOR_ASSIGN_OR_RETURN(
          ForwardOutputs outputs,
          RunCachedStep(pass, tokens.subspan(offset, bucket),
                        /*last_token_logits_only=*/true,
                        /*sample_argmax_only=*/sample_argmax_only && is_last,
                        /*skip_logits=*/use_kv_only || !is_last,
                        is_last ? sample_top_k : 0));
      last_prefill_run_duration_ += absl::Now() - run_start;
      if (is_last) last_outputs = std::move(outputs);
      offset += bucket;
    }
  }
  while (offset < num_tokens) {
    if (decode_pass_ == nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
      last_prefill_compile_duration_ += last_decode_compile_duration_;
    }
    const bool is_last = offset + 1 == num_tokens;
    const absl::Time run_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        ForwardOutputs outputs,
        RunCachedStep(decode_pass_.get(), tokens.subspan(offset, 1),
                      /*last_token_logits_only=*/true,
                      /*sample_argmax_only=*/sample_argmax_only && is_last,
                      /*skip_logits=*/!is_last, is_last ? sample_top_k : 0));
    last_prefill_run_duration_ += absl::Now() - run_start;
    if (is_last) last_outputs = std::move(outputs);
    ++offset;
  }
  ReleaseLoadedWeightsIfCached();
  return last_outputs;
}

template <class T>
absl::StatusOr<std::vector<float>> TextDecoderRuntime<T>::Append(
    absl::Span<const int> tokens) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckAppend(tokens));
  if (position_ == 0 && PrefillsFirstAppend(static_cast<int>(tokens.size()))) {
    return Prefill(tokens, /*last_token_logits_only=*/true);
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(ForwardOutputs last_outputs,
                              RunAppend(tokens, /*sample_argmax_only=*/false));

  const int vocab = layout_.vocab_size;
  if (static_cast<int>(last_outputs.logits.size()) < vocab) {
    return absl::InternalError(absl::StrCat(
        "Append: the last pass returned ", last_outputs.logits.size(),
        " logits, expected at least ", vocab));
  }
  if (static_cast<int>(last_outputs.logits.size()) == vocab) {
    return std::move(last_outputs.logits);
  }
  const absl::Span<const float> last_row =
      absl::MakeConstSpan(last_outputs.logits).last(vocab);
  return std::vector<float>(last_row.begin(), last_row.end());
}

template <class T>
absl::StatusOr<int> TextDecoderRuntime<T>::AppendNextToken(
    absl::Span<const int> tokens) {
  LRT_TENSOR_RETURN_IF_ERROR(CheckAppend(tokens));
  if (position_ == 0 && PrefillsFirstAppend(static_cast<int>(tokens.size()))) {
    return PrefillNextToken(tokens);
  }
  // Time compiling `decode_pass_` for a single token, kept in
  // `last_prefill_compile_duration_` (which `RunAppend` resets) on fallback.
  absl::Duration decode_compile_duration;
  if (tokens.size() == 1 && position_ > 0) {
    last_prefill_compile_duration_ = absl::ZeroDuration();
    last_prefill_run_duration_ = absl::ZeroDuration();
    if (decode_pass_ == nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
      decode_compile_duration = last_decode_compile_duration_;
      last_prefill_compile_duration_ += decode_compile_duration;
    }
    if (CanPipelineSingleStep(/*top_k=*/0)) {
      int sampled = 0;
      LRT_TENSOR_RETURN_IF_ERROR(
          RunPipelinedSingleStep(tokens[0], /*top_k=*/0, &sampled, nullptr));
      last_prefill_run_duration_ = last_decode_run_duration_;
      ReleaseLoadedWeightsIfCached();
      return sampled;
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(ForwardOutputs last_outputs,
                              RunAppend(tokens, /*sample_argmax_only=*/true));
  last_prefill_compile_duration_ += decode_compile_duration;
  if (last_outputs.sampled_token.has_value()) {
    return *last_outputs.sampled_token;
  }
  const int vocab = layout_.vocab_size;
  if (static_cast<int>(last_outputs.logits.size()) < vocab) {
    return absl::InternalError(absl::StrCat(
        "AppendNextToken: the last pass returned ", last_outputs.logits.size(),
        " logits, expected at least ", vocab));
  }
  return ArgMax(absl::MakeConstSpan(last_outputs.logits).last(vocab));
}

template <class T>
absl::StatusOr<TopKLogits> TextDecoderRuntime<T>::AppendTopK(
    absl::Span<const int> tokens, int top_k) {
  if (top_k <= 0) {
    return absl::InvalidArgumentError("AppendTopK requires top_k > 0");
  }
  LRT_TENSOR_RETURN_IF_ERROR(CheckAppend(tokens));
  // Time compiling `decode_pass_` for a single token, kept in
  // `last_prefill_compile_duration_` (which `RunAppend` resets) on fallback.
  absl::Duration decode_compile_duration;
  if (tokens.size() == 1 && position_ > 0) {
    last_prefill_compile_duration_ = absl::ZeroDuration();
    last_prefill_run_duration_ = absl::ZeroDuration();
    if (decode_pass_ == nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
      decode_compile_duration = last_decode_compile_duration_;
      last_prefill_compile_duration_ += decode_compile_duration;
    }
    if (CanPipelineSingleStep(top_k)) {
      TopKLogits result;
      LRT_TENSOR_RETURN_IF_ERROR(
          RunPipelinedSingleStep(tokens[0], top_k, nullptr, &result));
      last_prefill_run_duration_ = last_decode_run_duration_;
      ReleaseLoadedWeightsIfCached();
      return result;
    }
  }
  ForwardOutputs last_outputs;
  if (position_ == 0 && PrefillsFirstAppend(static_cast<int>(tokens.size()))) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        last_outputs,
        RunPrefillInternal(tokens, /*last_token_logits_only=*/true,
                           /*sample_argmax_only=*/false, top_k));
  } else {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        last_outputs, RunAppend(tokens, /*sample_argmax_only=*/false, top_k));
    last_prefill_compile_duration_ += decode_compile_duration;
  }
  if (!last_outputs.top_k_logits.empty() &&
      last_outputs.top_k_logits.size() == last_outputs.top_k_tokens.size()) {
    return TopKLogits{.logits = std::move(last_outputs.top_k_logits),
                      .tokens = std::move(last_outputs.top_k_tokens)};
  }
  const int vocab = layout_.vocab_size;
  if (static_cast<int>(last_outputs.logits.size()) < vocab) {
    return absl::InternalError(absl::StrCat(
        "AppendTopK: the last pass returned ", last_outputs.logits.size(),
        " logits, expected at least ", vocab));
  }
  return ExtractTopKLogits(absl::MakeConstSpan(last_outputs.logits).last(vocab),
                           top_k);
}

template <class T>
absl::Status TextDecoderRuntime<T>::Warmup() {
  last_prefill_compile_duration_ = absl::ZeroDuration();
  last_decode_compile_duration_ = absl::ZeroDuration();
  const bool prev_defer = defer_weight_release_;
  defer_weight_release_ = !prefill_buckets_.empty();
  absl::Cleanup restore_defer = [this, prev_defer] {
    defer_weight_release_ = prev_defer;
  };

  using PassSpec = typename RuntimeBackend<Config>::CompilePassSpec;
  enum class WarmupSlotKind { kDecode, kInitialAppend, kAppend };
  struct WarmupSlot {
    WarmupSlotKind kind;
    int bucket = 0;
  };
  std::vector<PassSpec> specs;
  std::vector<WarmupSlot> slots;
  if (decode_pass_ == nullptr) {
    specs.push_back(PassSpec{.seq_len = 1,
                             .cache_len = max_seq_len_,
                             .last_token_logits_only = false,
                             .kv_only_prefix = false});
    slots.push_back(WarmupSlot{.kind = WarmupSlotKind::kDecode});
  }
  const bool use_kv_only = UseKvOnlyPrefixInAppend();
  for (const int bucket : prefill_buckets_) {
    if (bucket >= kMinUncachedAppendBucket) {
      if (!initial_append_passes_.contains(bucket)) {
        specs.push_back(PassSpec{.seq_len = bucket,
                                 .cache_len = 0,
                                 .last_token_logits_only = true,
                                 .kv_only_prefix = use_kv_only});
        slots.push_back(WarmupSlot{.kind = WarmupSlotKind::kInitialAppend,
                                   .bucket = bucket});
      }
      // A bucket covering at least half of `max_seq_len_` handles the initial
      // prefill at `position_ == 0` via the uncached pass and cannot run a
      // second full-bucket chunk while leaving room for decode. Defer its
      // cached variant to first use to save warmup latency and scratch memory.
      if (bucket * 2 >= max_seq_len_) continue;
    }
    if (!append_passes_.contains(bucket)) {
      specs.push_back(PassSpec{.seq_len = bucket,
                               .cache_len = max_seq_len_,
                               .last_token_logits_only = true,
                               .kv_only_prefix = use_kv_only});
      slots.push_back(
          WarmupSlot{.kind = WarmupSlotKind::kAppend, .bucket = bucket});
    }
  }
  if (!specs.empty()) {
    LRT_TENSOR_RETURN_IF_ERROR(DrainPendingDeferredStep());
    const absl::Time batch_start = absl::Now();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<ForwardPass>> passes,
        backend_->CompileBatch(config_, weights_, specs));
    const absl::Duration batch_duration = absl::Now() - batch_start;
    if (passes.size() != slots.size()) {
      return absl::InternalError(
          absl::StrCat("CompileBatch returned ", passes.size(), " passes for ",
                       slots.size(), " requested specs"));
    }
    for (size_t i = 0; i < slots.size(); ++i) {
      switch (slots[i].kind) {
        case WarmupSlotKind::kDecode:
          decode_pass_ = std::move(passes[i]);
          last_decode_compile_duration_ = batch_duration;
          break;
        case WarmupSlotKind::kInitialAppend:
          initial_append_passes_.emplace(slots[i].bucket, std::move(passes[i]));
          last_prefill_compile_duration_ = batch_duration;
          break;
        case WarmupSlotKind::kAppend:
          append_passes_.emplace(slots[i].bucket, std::move(passes[i]));
          last_prefill_compile_duration_ = batch_duration;
          break;
      }
    }
    ABSL_LOG(INFO) << "Warmed up " << specs.size() << " pass(es) on "
                   << backend_name() << " in " << batch_duration;
  }
  ReleaseLoadedWeightsIfCached();
  weights_.EvictReloadableCache();
  return absl::OkStatus();
}

template <class T>
absl::Status TextDecoderRuntime<T>::Truncate(int position) {
  if (position < 0 || position > position_) {
    return absl::InvalidArgumentError(
        absl::StrCat("cannot truncate a sequence of ", position_, " tokens to ",
                     position, " tokens"));
  }
  if (position == position_) {
    return absl::OkStatus();
  }
  if (position == 0) {
    return ResetSequence();
  }
  if (!SupportsTruncate()) {
    return absl::FailedPreconditionError(absl::StrCat(
        T::kName,
        " keeps conv / recurrent (or sliding-window) state that cannot be "
        "truncated in place; reset and re-append the kept tokens instead"));
  }
  LRT_TENSOR_RETURN_IF_ERROR(DrainPendingDeferredStep());
  position_ = position;
  return absl::OkStatus();
}

template <class T>
absl::StatusOr<typename TextDecoderRuntime<T>::Generation>
TextDecoderRuntime<T>::Generate(absl::Span<const int> prompt,
                                int max_new_tokens,
                                const SamplingOptions& sampling) {
  if (max_new_tokens <= 0) {
    return absl::InvalidArgumentError("max_new_tokens must be positive");
  }
  LRT_TENSOR_RETURN_IF_ERROR(sampling.Validate());

  if (sampling.IsPureGreedy()) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const int token, PrefillNextToken(prompt));
    Generation generation;
    generation.tokens.push_back(token);
    generation.ended = IsEndOfTurn(token);
    if (!generation.ended && max_new_tokens > 1 && position_ < max_seq_len_) {
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const std::vector<int> decoded,
          DecodeGreedy(token, max_new_tokens - 1,
                       [](int t) { return IsEndOfTurn(t); }));
      generation.tokens.insert(generation.tokens.end(), decoded.begin(),
                               decoded.end());
      generation.ended = !decoded.empty() && IsEndOfTurn(decoded.back());
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(generation.text, Detokenize(generation.tokens));
    return generation;
  }

  Sampler sampler(sampling);
  std::vector<int> history(prompt.begin(), prompt.end());
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> prefill_logits,
                              Prefill(prompt, /*last_token_logits_only=*/true));
  const int token = sampler.Sample(
      absl::MakeConstSpan(prefill_logits).last(layout_.vocab_size), history);

  Generation generation;
  generation.tokens.push_back(token);
  generation.ended = IsEndOfTurn(token);
  if (!generation.ended && max_new_tokens > 1 && position_ < max_seq_len_) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const std::vector<int> decoded,
        DecodeSampled(token, max_new_tokens - 1, sampler, std::move(history),
                      [](int t) { return IsEndOfTurn(t); }));
    generation.tokens.insert(generation.tokens.end(), decoded.begin(),
                             decoded.end());
    generation.ended = !decoded.empty() && IsEndOfTurn(decoded.back());
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(generation.text, Detokenize(generation.tokens));
  return generation;
}

template <class T>
absl::StatusOr<BenchmarkMetrics> TextDecoderRuntime<T>::Benchmark(
    const BenchmarkOptions& options) {
  LRT_TENSOR_RETURN_IF_ERROR(options.sampling.Validate());
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<int> prompt,
                              runtime_internal::ValidateAndBuildBenchmarkPrompt(
                                  options, max_seq_len_, layout_.vocab_size));

  double prefill_compile_ms = 0.0;
  double decode_compile_ms = 0.0;
  const bool had_decode_pass = decode_pass_ != nullptr;
  bool prefill_compiled_decode = false;
  auto note_prefill_compile = [&] {
    if (prefill_compile_ms == 0.0 &&
        last_prefill_compile_duration_ > absl::ZeroDuration()) {
      prefill_compile_ms =
          absl::ToDoubleMilliseconds(last_prefill_compile_duration_);
      prefill_compiled_decode = !had_decode_pass && decode_pass_ != nullptr &&
                                decode_compile_ms == 0.0;
    }
  };
  auto note_decode_compile = [&] {
    if (decode_compile_ms == 0.0 &&
        last_decode_compile_duration_ > absl::ZeroDuration()) {
      decode_compile_ms =
          absl::ToDoubleMilliseconds(last_decode_compile_duration_);
    }
  };

  const bool saved_release_prefill_pass = release_prefill_pass_after_run_;
  // Keep `prefill_pass_` alive across `warmup` and `num_runs` iterations so
  // multi-iteration benchmarking does not repeatedly destroy and re-compile the
  // prefill graph on every run while `decode_pass_` is already resident.
  release_prefill_pass_after_run_ = false;
  struct RestoreReleasePrefillGuard {
    TextDecoderRuntime* self;
    bool saved;
    ~RestoreReleasePrefillGuard() {
      self->release_prefill_pass_after_run_ = saved;
      if (saved && !self->backend_->SharesWeightsAcrossPasses() &&
          self->prefill_pass_ != nullptr) {
        self->ReleasePrefillPass();
      }
    }
  } restore_release_guard{this, saved_release_prefill_pass};

  if (options.warmup) {
    LRT_TENSOR_ASSIGN_OR_RETURN(int warmup_tok, PrefillNextToken(prompt));
    note_prefill_compile();
    note_decode_compile();
    if (options.decode_steps > 0 && position_ < max_seq_len_) {
      LRT_TENSOR_ASSIGN_OR_RETURN(warmup_tok, DecodeNextToken(warmup_tok));
      (void)warmup_tok;
      note_decode_compile();
    }
    // Steady state: every pass compiled, checkpoint weights released, KV
    // cache touched.
    RecordMemoryStage("warmup");
  }

  std::vector<double> prefill_ms_samples;
  std::vector<double> decode_step_ms_samples;
  std::vector<int> last_generated;

  if (enable_performance_reporting_) {
    host_row_io_.Reset();
  }
  for (int run = 0; run < options.num_runs; ++run) {
    LRT_TENSOR_ASSIGN_OR_RETURN(int token, PrefillNextToken(prompt));
    note_prefill_compile();
    note_decode_compile();
    prefill_ms_samples.push_back(
        absl::ToDoubleMilliseconds(last_prefill_run_duration_));

    std::vector<int> generated;
    generated.reserve(options.decode_steps + 1);
    generated.push_back(token);

    if (options.warmup && options.decode_steps > 0 && decode_pass_ == nullptr) {
      LRT_TENSOR_RETURN_IF_ERROR(CompileDecodePass());
      note_decode_compile();
    }

    if (options.decode_steps > 0) {
      Sampler sampler(options.sampling);
      LRT_TENSOR_ASSIGN_OR_RETURN(
          const std::vector<int> decoded,
          DecodeSampled(token, options.decode_steps, sampler));
      note_decode_compile();
      for (const absl::Duration step : decode_step_durations_) {
        decode_step_ms_samples.push_back(absl::ToDoubleMilliseconds(step));
      }
      generated.insert(generated.end(), decoded.begin(), decoded.end());
    }
    last_generated = std::move(generated);
  }
  RecordMemoryStage("benchmark_end");

  BenchmarkMetrics metrics = runtime_internal::FinalizeBenchmarkMetrics(
      options, layout_, backend_name(), is_gguf_, weight_quantization_,
      quantize_tied_head_, saved_release_prefill_pass, max_seq_len_,
      prefill_compile_ms, decode_compile_ms, prefill_ms_samples,
      decode_step_ms_samples, std::move(last_generated), is_tflite_,
      memory_stages_);
  metrics.prefill_compiled_decode = prefill_compiled_decode;
  return metrics;
}

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TEXT_DECODER_RUNTIME_H_
