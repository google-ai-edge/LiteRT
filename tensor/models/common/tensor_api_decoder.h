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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TENSOR_API_DECODER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TENSOR_API_DECODER_H_

// Type-erased text decoder on the Tensor API, and a registry of decoder
// factories keyed by the checkpoint's Hugging Face `model_type`.
//
// `TensorApiDecoder` is what integrations (such as a LiteRT-LM executor) use
// to run any model built on `TextDecoderRuntime<ModelTraits>` without
// depending on its traits. A model package registers its factory once, in a
// `.cc` file linked with `alwayslink = 1`:
//
//   LITERT_TENSOR_REGISTER_DECODER("qwen3_5", CreateQwen3_5Decoder);
//
// and an integration creates a decoder for a model directory:
//
//   ASSIGN_OR_RETURN(std::string model_type, ReadModelType(model_dir));
//   ASSIGN_OR_RETURN(
//       std::unique_ptr<TensorApiDecoder> decoder,
//       DecoderRegistry::Instance().Create(
//           model_type, {.model_dir = model_dir,
//                        .hardware = DecoderHardware::kGpu}));

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/common/text_decoder_runtime.h"
#include "tensor/models/common/weight_hooks.h"

namespace litert::tensor::models::common {

// Hardware a decoder runs on.
enum class DecoderHardware {
  // XNNPACK.
  kCpu,
  // ML Drift: Metal on Apple platforms, OpenCL elsewhere.
  kGpu,
};

absl::string_view DecoderHardwareName(DecoderHardware hardware);

// GPU API of `DecoderHardware::kGpu` (see `MlDriftBackendOptions::GpuApi`).
enum class DecoderGpuApi {
  // The platform's native API unless `LRT_GPU_API=webgpu`.
  kAuto,
  // Metal on Apple platforms, OpenCL elsewhere.
  kNative,
  // WebGPU (Dawn: D3D12 on Windows, Vulkan on Linux). Dawn picks its
  // backend before the adapter (and so the GPU vendor) is known. Measured
  // Vulkan vs. D3D12 on Windows: about 20% faster on AMD, 10% faster on
  // Intel and 10% slower on NVIDIA GPUs.
  kWebGpu,
};

struct DecoderOptions {
  // Directory holding `config.json` and the checkpoint (`*.safetensors` or a
  // `.gguf` file), plus `tokenizer.json` when `load_tokenizer` is set.
  std::string model_dir;
  // Optional `.gguf` checkpoint (see `RuntimeOptions::gguf_path`).
  std::string gguf_path;
  // Optional in-memory / mmap'd TFLite buffers (e.g. `.litertlm` sections).
  TfliteModelBuffers tflite_models;
  DecoderHardware hardware = DecoderHardware::kCpu;
  // Capacity of the sequence: prompt plus generated tokens.
  int max_seq_len = 2048;
  // Token counts of the compiled passes that extend a sequence (see
  // `RuntimeOptions::prefill_buckets`). Empty: the model's defaults for
  // `hardware` that fit `max_seq_len`.
  std::vector<int> prefill_buckets;
  WeightQuantization weight_quantization = WeightQuantization::kNone;
  bool quantize_tied_head = false;
  // Optional quantization overrides for the output projection (`lm_head`) and
  // per-layer embedding (`ple`) weights when supported by the model decoder
  // (`std::nullopt` inherits `weight_quantization`).
  std::optional<WeightQuantization> head_weight_quantization;
  std::optional<WeightQuantization> ple_weight_quantization;
  // Optional block size override for `kQ4_0` blockwise INT4 weights (0 =
  // decoder default, e.g. 32; valid overrides: 32, 64, 128, or 256).
  int q4_block_size = 0;
  // Optional `kQ4_0` block size override specifically for routed MoE expert
  // weights (0 = inherit `q4_block_size`; valid overrides: 32, 64, 128, or
  // 256).
  int moe_q4_block_size = 0;
  // Whether the decoder loads `tokenizer.json`. Integrations that tokenize
  // themselves (LiteRT-LM) leave it off to avoid a second copy.
  bool load_tokenizer = false;
  // CPU thread count (XNNPACK or YNNPACK).
  int num_threads = 4;
  // Optional separate XNNPACK thread count for 1-token decode (0 =
  // `num_threads`).
  int decode_num_threads = 0;
  // CPU: use YNNPACK instead of XNNPACK when supported by the model decoder.
  bool use_ynnpack = false;
  // Optional file path to load/save packed CPU/GPU weights across runs (""
  // disables disk caching).
  std::string weight_cache_path;
  // Optional identifier for the model weights when `weight_cache_path` is set;
  // must change whenever the checkpoint weights or quantization scheme change.
  std::string weight_cache_model_token;
  // Optional filesystem path for persisting compiled GPU programs across runs
  // (OpenCL program binaries, or the Dawn pipeline cache on WebGPU; ""
  // disables disk caching).
  std::string program_cache_path;
  // ML Drift: the GPU API.
  DecoderGpuApi gpu_api = DecoderGpuApi::kAuto;
  // ML Drift: FP16 activations and state (FP32 when false).
  bool use_fp16 = true;
  // ML Drift: pack constant quantized FullyConnected weights on the GPU instead
  // of the CPU when supported by the OpenCL device.
  bool convert_weights_on_gpu = false;
  // Testing: deterministic synthetic weights for the `config.json` in
  // `model_dir` instead of a checkpoint.
  bool synthetic_weights = false;

  RuntimeOptions ToRuntimeOptions() const;
};

struct DecoderInfo {
  // Canonical Hugging Face `model_type` family identifier, e.g. "qwen3_5"
  // (reported even when the decoder was looked up via an alias registry key
  // such as "qwen3_5_text").
  std::string model_type;
  // Display name, e.g. "Qwen3.5".
  std::string model_name;
  // Runtime backend, e.g. "xnnpack" or "ml_drift".
  std::string backend_name;
  int vocab_size = 0;
  int hidden_size = 0;
  int max_seq_len = 0;
  // Token counts of the compiled passes that extend a sequence.
  std::vector<int> prefill_buckets;
  // See `TensorApiDecoder::Truncate`.
  bool supports_truncate = false;
};

// Non-templated, type-erased interface over a `TextDecoderRuntime<ModelTraits>`
// holding one sequence.
//
// `TextDecoderRuntime<ModelTraits>` is a C++ class template parameterized on
// each model's compile-time `ModelTraits` (its `Config` struct, graph builder,
// and weight hooks). `TensorApiDecoder` erases `ModelTraits` behind a virtual
// interface so model-agnostic callers (such as LiteRT-LM's
// `TensorApiLlmExecutor`) can look up and drive any registered model at runtime
// by its `model_type` string without instantiating or depending on every
// model's C++ template types.
class TensorApiDecoder {
 public:
  virtual ~TensorApiDecoder() = default;

  virtual const DecoderInfo& info() const = 0;
  // Number of tokens in the current sequence.
  virtual int position() const = 0;
  // Appends `tokens` to the sequence and returns the logits of the last
  // appended position, [vocab_size].
  virtual absl::StatusOr<std::vector<float>> Append(
      absl::Span<const int> tokens) = 0;
  // Appends `tokens` like `Append` and returns the greedy (argmax) token of
  // the last appended position. Decoders whose backend picks the token on the
  // device override it to keep the logits there; by default it takes the
  // argmax of `Append`.
  virtual absl::StatusOr<int> AppendNextToken(absl::Span<const int> tokens);
  // Largest `top_k` supported on device by `AppendTopK` (0 if not supported).
  virtual int MaxDeviceTopK() const { return 0; }
  // Appends `tokens` like `Append` and returns the top-`top_k` logits and token
  // IDs of the last appended position in descending order (ties by smaller
  // token). Backends with device top-k override it to avoid downloading full
  // logits to the host.
  virtual absl::StatusOr<TopKLogits> AppendTopK(absl::Span<const int> tokens,
                                                int top_k);
  // Keeps the first `position` tokens of the sequence. Truncating to 0 always
  // works; truncating to another position needs `info().supports_truncate`
  // and fails with FailedPrecondition otherwise.
  virtual absl::Status Truncate(int position) = 0;
  // Compiles every pass `Append` uses.
  virtual absl::Status Warmup() = 0;
  // True for the tokens that end an assistant turn.
  virtual bool IsEndOfTurn(int token) const = 0;
};

using DecoderFactory =
    std::function<absl::StatusOr<std::unique_ptr<TensorApiDecoder>>(
        const DecoderOptions&)>;

// Decoder factories keyed by `model_type`.
//
// `model_type` values are the `"model_type"` strings defined by each
// checkpoint's Hugging Face `config.json` (standardized in Hugging Face
// `transformers` `CONFIG_MAPPING`, e.g. `"qwen3_5"`, `"qwen3_5_text"`,
// `"lfm2"`), read from the checkpoint by `ReadModelType` and registered by each
// model package (`<model>_decoder.cc`) via `LITERT_TENSOR_REGISTER_DECODER`.
class DecoderRegistry {
 public:
  static DecoderRegistry& Instance();

  // Registers `factory` for `model_type`, replacing any existing one. For
  // static registration (`LITERT_TENSOR_REGISTER_DECODER`).
  void Register(absl::string_view model_type, DecoderFactory factory)
      ABSL_LOCKS_EXCLUDED(mutex_);
  // Runtime registration: fails with AlreadyExists when `model_type` is
  // registered, and with InvalidArgument for an empty type or factory.
  absl::Status TryRegister(absl::string_view model_type, DecoderFactory factory)
      ABSL_LOCKS_EXCLUDED(mutex_);
  absl::Status Unregister(absl::string_view model_type)
      ABSL_LOCKS_EXCLUDED(mutex_);
  bool IsRegistered(absl::string_view model_type) const
      ABSL_LOCKS_EXCLUDED(mutex_);
  // Registered model types, sorted.
  std::vector<std::string> ModelTypes() const ABSL_LOCKS_EXCLUDED(mutex_);

  absl::StatusOr<std::unique_ptr<TensorApiDecoder>> Create(
      absl::string_view model_type, const DecoderOptions& options) const
      ABSL_LOCKS_EXCLUDED(mutex_);

 private:
  mutable absl::Mutex mutex_;
  absl::flat_hash_map<std::string, DecoderFactory> factories_
      ABSL_GUARDED_BY(mutex_);
};

// The `model_type` of the Hugging Face `config.json` in `model_dir`: the root
// value, or the `text_config` one when the root has none.
absl::StatusOr<std::string> ReadModelType(absl::string_view model_dir);

// Default power-of-4 prefill buckets used by `Append()` when a model or caller
// does not specify custom buckets (`{1024, 256, 64, 16}`).
inline constexpr int kDefaultCpuPrefillBuckets[] = {1024, 256, 64, 16};
inline constexpr int kDefaultGpuPrefillBuckets[] = {1024, 256, 64, 16};

// Default CPU thread count sized to the host's performance / physical cores
// (clamped to `[1, 16]` on Apple Silicon and Windows, and `[1, 8]` elsewhere).
int DefaultCpuThreads();

// Default XNNPACK thread count for prefill and warm pass compilation given
// `weight_quantization`. On iOS, blockwise `q4_0` lacks SME/SME2 microkernels
// in XNNPACK and uses up to 6 cores (`2P+4E`) instead of 2 performance cores.
int DefaultCpuPrefillThreads(WeightQuantization weight_quantization);

// True when the host CPU exposes Arm SME2 (Apple `hw.optional.arm.FEAT_SME2`
// or Linux/Android `HWCAP2_SME2`).
bool HostSupportsArmSme2();

// Default XNNPACK thread count for 1-token decode given `num_threads` and
// `weight_quantization` (returns `0` when decode should reuse `num_threads`).
int DefaultCpuDecodeThreads(int num_threads,
                            WeightQuantization weight_quantization);

namespace decoder_internal {

// Pure Apple Silicon performance-core selection exposed for host testing.
// Returns `0` when `perflevel0_cpus <= 0`.
int SelectAppleCpuThreads(int perflevel0_cpus,
                          absl::string_view perflevel1_name,
                          int perflevel1_cpus);

// Pure Windows physical-core selection exposed for host testing.
int SelectWindowsCpuThreads(int physical_cores, int logical_cpus);

// Pure platform prefill-thread selection exposed for host testing.
int SelectCpuPrefillThreads(int perf_threads,
                            WeightQuantization weight_quantization, bool is_ios,
                            int total_cpus);

// Pure platform decode-thread selection exposed for host testing.
int SelectCpuDecodeThreads(int num_threads,
                           WeightQuantization weight_quantization,
                           bool is_apple, bool is_ios, bool is_android,
                           bool has_arm_sme2, int total_cpus,
                           bool is_windows = false, int perf_cores = 0);

}  // namespace decoder_internal

// Validates option invariants (e.g. `q4_block_size` and `moe_q4_block_size` in
// `{0, 32, 64, 128, 256}`). Called automatically by `DecoderRegistry::Create`
// and `CreateTraitsBasedDecoder`.
absl::Status ValidateDecoderOptions(const DecoderOptions& options);

// `options`, with the `default_buckets` that fit `options.max_seq_len` as its
// prefill buckets when it has none. For `DecoderFactory`s.
DecoderOptions WithDefaultPrefillBuckets(DecoderOptions options,
                                         absl::Span<const int> default_buckets);
DecoderOptions WithDefaultPrefillBuckets(DecoderOptions options);

#define LITERT_TENSOR_REGISTER_DECODER_CONCAT_INNER(x, y) x##y
#define LITERT_TENSOR_REGISTER_DECODER_CONCAT(x, y) \
  LITERT_TENSOR_REGISTER_DECODER_CONCAT_INNER(x, y)

// Registers `factory` (a `DecoderFactory`) for `model_type` at load time.
#define LITERT_TENSOR_REGISTER_DECODER(model_type, factory)                 \
  [[maybe_unused]] static const bool LITERT_TENSOR_REGISTER_DECODER_CONCAT( \
      kRegisterTensorApiDecoder_, __COUNTER__) = []() {                     \
    ::litert::tensor::models::common::DecoderRegistry::Instance().Register( \
        model_type, factory);                                               \
    return true;                                                            \
  }()

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TENSOR_API_DECODER_H_
