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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_GGUF_METADATA_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_GGUF_METADATA_H_

// Synthesizes Hugging Face `config.json`, `tokenizer.json`, and chat metadata
// directly from a `.gguf` file header without sidecar JSON files on disk.
// Lives in `litert/tensor/models/common` so standalone Tensor API model
// runtimes (`TextDecoderRuntime`, `DecoderRegistry`) and LiteRT-LM's Tensor API
// executor (`TensorApiModelResources`) can share GGUF metadata extraction
// without `litert/tensor` depending upward on `litert_lm`.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::tensor::models::common {

// Chat, special-token, and context-length metadata extracted from a `.gguf`
// checkpoint header.
struct GgufChatMetadata {
  // Hugging Face `model_type` (e.g. "qwen3_5", "lfm2", "qwen3").
  std::string model_type;
  // Context length (`<arch>.context_length`), or 0 if unspecified.
  int max_position_embeddings = 0;
  // BOS token ID (`tokenizer.ggml.bos_token_id`), or -1 if unspecified.
  int bos_token_id = -1;
  // String of `bos_token_id` in `tokenizer.ggml.tokens`, if available.
  std::string bos_token_str;
  // Whether `tokenizer.ggml.add_bos_token` is enabled (true when
  // `add_bos_token` is true, or when `add_bos_token` is absent and
  // `bos_token_id >= 0`).
  bool add_bos_token = false;
  // EOS / stop token IDs (`tokenizer.ggml.eos_token_id`, `eot_token_id`, and
  // ChatML `<|im_end|>` / `<|endoftext|>` when present in
  // `tokenizer.ggml.tokens`).
  std::vector<int> eos_token_ids;
  // String of the primary EOS token, if available.
  std::string eos_token_str;
  // Jinja chat template (`tokenizer.chat_template`), if present.
  std::string chat_template;
};

// True when `path` ends with `.gguf` (case-insensitive).
bool IsGgufFile(absl::string_view path);

// Resolves a direct `.gguf` file path from standalone CLI/runtime options:
//   1. `gguf_path` if non-empty;
//   2. `model_path` if `IsGgufFile(model_path)`;
//   3. "" otherwise (directories are never scanned; callers must pass a
//      `.gguf` file path directly).
std::string ResolveGgufFile(absl::string_view model_path,
                            absl::string_view gguf_path = "");

// Synthesizes a Hugging Face `config.json` string strictly from the header
// metadata and tensor descriptors of `gguf_path` for supported Tensor API text
// decoder architectures (`qwen3_5`, `lfm2`, `qwen3`), or returns an embedded
// `general.config_json` / `huggingface.config_json` string verbatim if present.
// Returns `UnimplementedError` when `general.architecture` names an
// unsupported model family, and `InvalidArgumentError` when
// `general.architecture` or any required architectural hyperparameter is
// missing (never guesses model-size fallback defaults).
absl::StatusOr<std::string> SynthesizeHfConfigJsonFromGguf(
    absl::string_view gguf_path);

// Synthesizes a Hugging Face `tokenizer.json` string strictly from the header
// metadata of `gguf_path` (`tokenizer.huggingface.json`, or `tokenizer.ggml.*`
// GPT-2 byte-level BPE tokens, merges, token types, and pre-tokenizer tag).
// Does not probe parent directories for sidecar files; returns `NotFoundError`
// if `gguf_path` omits embedded tokenizer metadata.
// TODO(b/577601974): Unify GGUF tokenizer metadata helpers with
// `third_party/odml/litert/agent/runner/components/gguf_tokenizer`.
absl::StatusOr<std::string> SynthesizeHfTokenizerJsonFromGguf(
    absl::string_view gguf_path);

// Synthesizes a serialized `sentencepiece::ModelProto` directly from the header
// metadata of `gguf_path` for SentencePiece-style BPE checkpoints
// (`tokenizer.ggml.model == "gemma4"`) whose merge table is exactly
// representable by SentencePiece piece scores (`model_type = BPE`,
// `add_dummy_prefix = false`, `remove_extra_whitespaces = false`,
// `escape_whitespaces = true`, `byte_fallback` when all 256 `<0xXX>` byte
// tokens are present, and `USER_DEFINED` for added tokens other than the single
// `UNKNOWN` piece). Returns `UnimplementedError` for non-SentencePiece-BPE
// tokenizers, checkpoints with embedded `tokenizer.huggingface.json`, or merge
// tables whose rules cannot be reproduced identically via piece scores.
absl::StatusOr<std::string> SynthesizeSentencePieceModelFromGguf(
    absl::string_view gguf_path);

// Extracts chat template, special tokens, and context length strictly from the
// header metadata of `gguf_path`. Requires `general.architecture` in the GGUF
// header.
absl::StatusOr<GgufChatMetadata> ReadGgufChatMetadata(
    absl::string_view gguf_path);

// Read-only view over a GGUF checkpoint header (including lightweight tensor
// directories from shards 2..N for split GGUFs) passed to custom architecture
// handlers registered via `GgufArchRegistry`.
class GgufMetadataReader {
 public:
  virtual ~GgufMetadataReader() = default;

  virtual absl::string_view gguf_path() const = 0;
  virtual absl::string_view gguf_arch() const = 0;
  virtual absl::string_view hf_model_type() const = 0;

  // Architecture-prefixed KV lookups (`<gguf_arch>.<suffix>` with fallback to
  // `<hf_model_type>.<suffix>`).
  virtual std::optional<int64_t> GetArchInt(absl::string_view suffix) const = 0;
  virtual std::optional<double> GetArchFloat(
      absl::string_view suffix) const = 0;
  virtual std::optional<bool> GetArchBool(absl::string_view suffix) const = 0;
  virtual std::optional<std::string> GetArchString(
      absl::string_view suffix) const = 0;

  // Architecture-prefixed array KV lookups (`<gguf_arch>.<suffix>` with
  // fallback to `<hf_model_type>.<suffix>`). Returns `std::nullopt` when the
  // key is absent or not an array of compatible element types.
  virtual std::optional<std::vector<int64_t>> GetArchIntArray(
      absl::string_view suffix) const = 0;
  virtual std::optional<std::vector<bool>> GetArchBoolArray(
      absl::string_view suffix) const = 0;

  // Returns the 4-element `ne` dimension array for tensor `name`, or nullptr
  // if not present across the checkpoint shards.
  virtual const int64_t* FindTensorNe(const char* name) const = 0;

  // Formats a consistent missing-metadata `InvalidArgumentError`.
  virtual absl::Status MissingMetadataError(absl::string_view field) const = 0;
};

// Common architectural hyperparameters already parsed by
// `SynthesizeHfConfigJsonFromGguf` before invoking a model-specific handler.
struct GgufCommonConfig {
  int num_hidden_layers = 0;
  int hidden_size = 0;
  int head_dim = 0;
  bool attn_output_gate = false;
  // Serialized JSON object containing the base fields (`model_type`,
  // `vocab_size`, `hidden_size`, `intermediate_size`, `num_hidden_layers`,
  // `num_attention_heads`, `num_key_value_heads`, `tie_word_embeddings`,
  // `max_position_embeddings`, `bos_token_id`, `eos_token_id`).
  std::string base_config_json;
};

// Model-specific GGUF metadata handler registered by model packages outside
// `models/common`.
struct GgufArchHandler {
  // Canonical Hugging Face `model_type` (e.g., `"my_model"`).
  std::string hf_model_type;
  // GGUF `general.architecture` / `config.json` aliases mapped to
  // `hf_model_type`.
  std::vector<std::string> arch_aliases;
  // When true, `feed_forward_length` may be omitted if MoE expert metadata or
  // tensors (`expert_count`, `blk.0.ffn_gate[_up]_exps.weight`) are present.
  bool allow_missing_feed_forward_length_for_moe = false;
  // When true, defaults `GgufCommonConfig::attn_output_gate` to true before
  // inspecting `attn_q.weight` / `attn_output.weight` shapes.
  bool default_attn_output_gate = false;
  // When true, disables the `hidden_size / num_attention_heads` fallback for
  // `head_dim` so `attention.key_length` or attention tensor shapes must supply
  // it explicitly.
  bool require_explicit_head_dim = false;
  // When true, enables the NFC normalizer during BPE tokenizer synthesis when
  // `tokenizer.ggml.pre` is empty or matches `hf_model_type` / `arch_aliases`.
  bool use_nfc_tokenizer_normalizer = false;
  // Populates architecture-specific fields onto `common.base_config_json` and
  // returns the final serialized Hugging Face `config.json` string.
  std::function<absl::StatusOr<std::string>(const GgufMetadataReader&,
                                            const GgufCommonConfig&)>
      synthesize_config_json;
};

// Thread-safe registry for model-specific GGUF metadata handlers. Mirrors
// `DecoderRegistry`: model packages register their GGUF architecture metadata
// handlers locally instead of adding model-specific logic to `models/common`.
//
// Because standalone `*_main` binaries link `:<model>_runtime` rather than
// `:<model>_decoder`, model packages should register via a lightweight
// `alwayslink = 1` target depended on by `:<model>_runtime` (for example using
// `LITERT_TENSOR_REGISTER_GGUF_ARCH`).
class GgufArchRegistry {
 public:
  static GgufArchRegistry& Instance();

  // Registers `handler` for `handler.hf_model_type` and all
  // `handler.arch_aliases`, replacing any prior registration for those keys
  // (including removing aliases belonging to any replaced handler for
  // `handler.hf_model_type`).
  void Register(GgufArchHandler handler);

  // Removes the registration for `hf_model_type` and its aliases.
  void Unregister(absl::string_view hf_model_type);

 private:
  GgufArchRegistry() = default;
};

#define LITERT_TENSOR_REGISTER_GGUF_ARCH_CONCAT_INNER(x, y) x##y
#define LITERT_TENSOR_REGISTER_GGUF_ARCH_CONCAT(x, y) \
  LITERT_TENSOR_REGISTER_GGUF_ARCH_CONCAT_INNER(x, y)

// Registers a `GgufArchHandler` returned by `handler_factory` at load time.
#define LITERT_TENSOR_REGISTER_GGUF_ARCH(handler_factory)                   \
  [[maybe_unused]] static const bool LITERT_TENSOR_REGISTER_GGUF_ARCH_CONCAT( \
      kRegisterTensorApiGgufArch_, __COUNTER__) = []() {                    \
    ::litert::tensor::models::common::GgufArchRegistry::Instance()          \
        .Register(handler_factory());                                       \
    return true;                                                            \
  }()

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_GGUF_METADATA_H_
