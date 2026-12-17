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

#include "tensor/examples/gemma4/gemma4_runtime.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17)
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <system_error>  // NOLINT(build/c++11)
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/gemma3/util.h"
#include "tensor/examples/gemma4/gemma4_config.h"
#include "tensor/examples/gemma4/gemma4_graph.h"
#include "tensor/examples/gemma4/gemma4_sampler.h"
#include "tensor/examples/gemma4/gemma4_tokenizer.h"
#include "tensor/examples/gemma4/gemma4_weights.h"
#include "tensor/examples/gemma4/helpers/quantized_embedding.h"
#include "tensor/examples/gemma4/helpers/rope.h"
#include "tensor/examples/gemma4/host_kv_cache.h"
#include "tensor/examples/utils/perfetto_session.h"
#include "tensor/examples/utils/safetensor_loader.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/runners/common_nnpack/runner.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "perfetto/tracing/track_event.h"  // from @perfetto

namespace litert::tensor::examples::gemma4 {

bool IsStopToken(const int32_t token) {
  return token == Gemma4Tokenizer::kEosToken || token == kEndOfTurnToken ||
         token == kToolResponseToken;
}

void DetachOutputHandles(Gemma4Outputs<>& outputs) {
  for (TensorHandle& handle : outputs.GetAllHandles()) {
    if (handle.GetRaw().group != nullptr) {
      handle.GetRaw().group->producer.reset();
    }
  }
}

std::string FormatPrompt(const Gemma4Tokenizer& tokenizer,
                         const absl::string_view raw_prompt,
                         const bool instruction_tuned,
                         const bool empty_thought_channel) {
  const std::string start_of_turn = tokenizer.DecodeToken(kStartOfTurnToken);
  if (!instruction_tuned || absl::StrContains(raw_prompt, start_of_turn)) {
    return std::string(raw_prompt);
  }
  std::string prompt = absl::StrCat(
      start_of_turn, "user\n", raw_prompt,
      tokenizer.DecodeToken(kEndOfTurnToken), "\n", start_of_turn, "model\n");
  if (empty_thought_channel) {
    absl::StrAppend(&prompt, tokenizer.DecodeToken(kStartOfChannelToken),
                    "thought\n", tokenizer.DecodeToken(kEndOfChannelToken));
  }
  return prompt;
}

absl::Status FillAttentionMask(const Shape& shape, const absl::Span<float> mask,
                               const bool is_local,
                               const int sliding_window_size) {
  if (shape.size() < 2) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "FillAttentionMask output shape must have at least 2 dims, got %zu",
        shape.size()));
  }

  const int64_t seq_q = shape[shape.size() - 2];
  const int64_t seq_k = shape[shape.size() - 1];
  if (seq_q <= 0 || seq_k <= 0 || seq_q != seq_k) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "FillAttentionMask expects output shape [..., S, S] with S>0; got [%s]",
        absl::StrJoin(shape, ", ")));
  }
  if (std::any_of(shape.begin(), shape.end() - 2,
                  [](auto d) { return d <= 0; })) {
    return absl::InvalidArgumentError(
        absl::StrFormat("FillAttentionMask does not support non-positive "
                        "leading dims. Got shape [%s]",
                        absl::StrJoin(shape, ", ")));
  }
  const int64_t leading =
      std::accumulate(shape.begin(), shape.end() - 2, 1, std::multiplies<>());
  const int64_t matrix_size = seq_q * seq_k;
  const int64_t tensor_size = leading * matrix_size;

  if (mask.size() != tensor_size) {
    return absl::InvalidArgumentError(
        absl::StrFormat("FillAttentionMask output mask should hold %" PRIi64
                        " elements but holds %zu",
                        tensor_size, mask.size()));
  }

  const float neg_inf = std::numeric_limits<float>::lowest();

  for (int64_t b = 0; b < leading; ++b) {
    const int64_t base = b * matrix_size;
    for (int64_t i = 0; i < seq_q; ++i) {
      const int64_t I = i * seq_q;
      for (int64_t j = 0; j < seq_q; ++j) {
        const bool is_causal_masked = (j > i);
        const bool is_sliding_masked = is_local && (sliding_window_size > 0) &&
                                       (i - j >= sliding_window_size);
        mask[static_cast<size_t>(base + I + j)] =
            (is_causal_masked || is_sliding_masked) ? neg_inf : 0.0f;
      }
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<TensorHandle> AttentionMask(Shape shape, const bool is_local,
                                           const int sliding_window_size) {
  auto buffer = OwningCpuBuffer::Allocate<Type::kFP32>(shape);
  TensorHandle mask({.name = "attention_mask",
                     .type = Type::kFP32,
                     .shape = std::move(shape),
                     .buffer = buffer});
  LRT_TENSOR_RETURN_IF_ERROR(FillAttentionMask(
      mask.GetShape(), buffer->Span<float>(), is_local, sliding_window_size));
  return mask;
}

namespace {

// Returns the embedding size of the weights, read from the shape of a norm
// weight.
absl::StatusOr<int64_t> EmbedDimOfWeights(const SafetensorLoader& loader) {
  static constexpr absl::string_view kNormKeys[] = {
      "model.norm.weight",
      "model.language_model.norm.weight",
      "model.layers.0.input_layernorm.weight",
      "model.language_model.layers.0.input_layernorm.weight",
      "language_model.model.norm.weight",
      "language_model.model.layers.0.input_layernorm.weight",
  };
  for (const absl::string_view key : kNormKeys) {
    if (absl::StatusOr<const SafetensorTensorInfo&> info =
            loader.GetTensorInfo(key);
        info.ok() && !info->shape.empty()) {
      return info->shape[0];
    }
  }
  return absl::NotFoundError(
      "No Gemma 4 norm weight tensor found in safetensor metadata.");
}

}  // namespace

absl::StatusOr<ModelVariant> DeduceModelVariant(
    const SafetensorLoader& loader) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const int64_t dim, EmbedDimOfWeights(loader));
  if (dim == 1536) {
    return ModelVariant::kE2B;
  } else if (dim == 2560) {
    return ModelVariant::kE4B;
  } else if (dim == 5376) {
    return ModelVariant::k31B;
  }
  return absl::InvalidArgumentError(absl::StrCat(
      "Failed to deduce Gemma 4 model variant from safetensor metadata "
      "(hidden size ",
      dim, ")."));
}

absl::StatusOr<Config> ResolveConfig(const absl::string_view weights_path,
                                     const std::optional<ModelVariant> variant,
                                     const SafetensorLoader& loader) {
  if (variant.has_value()) {
    ABSL_LOG(INFO) << "Using the Gemma 4 " << AbslUnparseFlag(*variant)
                   << " config";
    return Config::From(*variant);
  }
  const std::filesystem::path path{std::string(weights_path)};
  std::error_code error;
  const std::filesystem::path config_path =
      (std::filesystem::is_directory(path, error) ? path : path.parent_path()) /
      "config.json";
  absl::StatusOr<Config> config =
      Config::FromHfConfigFile(config_path.string());
  if (config.ok()) {
    // Guard against a config.json that belongs to other weights in the same
    // directory.
    if (const absl::StatusOr<int64_t> embed_dim = EmbedDimOfWeights(loader);
        embed_dim.ok() && *embed_dim != config->embed_dim) {
      return absl::InvalidArgumentError(absl::StrCat(
          config_path.string(), " describes a hidden size of ",
          config->embed_dim, " but the weights have ", *embed_dim,
          ". Pass --variant to pick the config instead."));
    }
    ABSL_LOG(INFO) << "Using the Gemma 4 config of " << config_path;
    return config;
  }
  if (!absl::IsNotFound(config.status())) {
    return absl::Status(
        config.status().code(),
        absl::StrCat(config.status().message(),
                     " Pass --variant to pick the config instead."));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const ModelVariant deduced_variant,
                              DeduceModelVariant(loader));
  ABSL_LOG(INFO) << "Using the Gemma 4 " << AbslUnparseFlag(deduced_variant)
                 << " config deduced from the weights";
  return Config::From(deduced_variant);
}

namespace {

// Returns `config.num_layers * config.per_layer_input_dim`, rejecting negative
// inputs or products that exceed `int`.
absl::StatusOr<int> CheckedPerLayerInputsDim(const Config& config) {
  if (config.num_layers < 0 || config.per_layer_input_dim < 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected non-negative num_layers and per_layer_input_dim, got %d and "
        "%d.",
        config.num_layers, config.per_layer_input_dim));
  }
  const int64_t dim = int64_t{config.num_layers} * config.per_layer_input_dim;
  if (dim > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "num_layers * per_layer_input_dim overflows int: %d.", dim));
  }
  return static_cast<int>(dim);
}

// Returns `seq_len * dim`, rejecting negative dimensions or sizes whose byte
// count overflows `size_t` (e.g. long contexts on 32-bit targets).
absl::StatusOr<size_t> CheckedFloatBufferSize(const size_t seq_len,
                                              const int64_t dim) {
  if (dim < 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Expected non-negative embedding dim, got %d.", dim));
  }
  if (dim == 0 || seq_len == 0) {
    return size_t{0};
  }
  constexpr size_t kMaxFloats =
      std::numeric_limits<size_t>::max() / sizeof(float);
  const uint64_t udim = static_cast<uint64_t>(dim);
  if (udim > kMaxFloats || seq_len > kMaxFloats / static_cast<size_t>(udim)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Embedding buffer size %zu * %d overflows size_t.", seq_len, dim));
  }
  return seq_len * static_cast<size_t>(udim);
}

}  // namespace

absl::StatusOr<LoadedTensors> LoadWeightsAndPrepareTensors(
    SafetensorLoader loader, const Config& config,
    absl::FunctionRef<void(LazyTensorMapping&)> register_backend_hooks,
    const bool clamp_blockwise_scales_to_fp16) {
  TRACE_EVENT(kTensorApiCategory, "LoadWeightsAndPrepareTensors");
  const absl::flat_hash_map<std::string, std::string> name_mapping =
      GetGemma4WeightMapping(loader.GetTensorNames());
  // The embedding tables are only read on the host, one row per token, so BF16
  // tables stay BF16. A tied LM head is a separate clone of the token
  // embeddings (see `Gemma4WeightHooks`), which the hooks convert on its own.
  absl::flat_hash_set<std::string> host_only_weights = {
      "model.embed_tokens.weight", "model.embed_tokens_per_layer.weight"};
  LazyTensorMapping weights(name_mapping, std::move(loader));
  weights.Register<Gemma4WeightHooks>(config.tie_word_embeddings)
      .Register<SanitizeQuantizedScalesHooks>(clamp_blockwise_scales_to_fp16,
                                              host_only_weights)
      .Register<FallbackBF16ToFp32Hooks>(std::move(host_only_weights));
  register_backend_hooks(weights);
  LRT_TENSOR_ASSIGN_OR_RETURN(TensorHandle embed_tokens,
                              weights.Get("model.embed_tokens.weight"));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      std::unique_ptr<GemmaEmbeddingTable> token_embedding,
      GemmaEmbeddingTable::Create(embed_tokens, config.embed_dim));
  std::unique_ptr<GemmaEmbeddingTable> emb_per_layer_table;
  if (config.per_layer_input_dim > 0) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        TensorHandle embed_tokens_per_layer,
        weights.Get("model.embed_tokens_per_layer.weight"));
    LRT_TENSOR_ASSIGN_OR_RETURN(const int per_layer_inputs_dim,
                                CheckedPerLayerInputsDim(config));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        emb_per_layer_table,
        GemmaEmbeddingTable::Create(embed_tokens_per_layer,
                                    per_layer_inputs_dim));
  }

  return LoadedTensors{std::move(weights), std::move(token_embedding),
                       std::move(emb_per_layer_table)};
}

absl::StatusOr<Gemma4Inputs<>> CreateGemma4Inputs(const Config& config,
                                                  const int input_seq_len,
                                                  const int kv_cache_len) {
  if (input_seq_len <= 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CreateGemma4Inputs needs at least 1 input token, got ", input_seq_len));
  }
  if (kv_cache_len < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CreateGemma4Inputs got a negative KV cache length: ", kv_cache_len));
  }
  // The prefill is the pass without past tokens, whatever its length: a
  // 1-token prompt still needs the constant RoPE tables and masks.
  const bool is_prefill = kv_cache_len == 0;
  if (!is_prefill && input_seq_len != 1) {
    return absl::UnimplementedError(absl::StrCat(
        "CreateGemma4Inputs only supports decoding 1 token after past tokens, "
        "got ",
        input_seq_len, " tokens after ", kv_cache_len));
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(const int per_layer_inputs_dim,
                              CheckedPerLayerInputsDim(config));
  const int batch_size = 1;
  Gemma4Inputs<> inputs;

  inputs.embedded_input.Set(
      {.name = "embedded_input",
       .type = Type::kFP32,
       .shape = {batch_size, input_seq_len, config.embed_dim}});

  if (is_prefill) {
    std::tie(inputs.rope_global_cos, inputs.rope_global_sin) =
        RopeCosSin(input_seq_len, config.global_key_size,
                   config.global_base_frequency, config.global_rope_proportion);
    inputs.rope_global_cos.SetName("rope_global_cos");
    inputs.rope_global_sin.SetName("rope_global_sin");

    std::tie(inputs.rope_local_cos, inputs.rope_local_sin) =
        RopeCosSin(input_seq_len, config.head_dim, config.local_base_frequency,
                   config.local_rope_proportion);
    inputs.rope_local_cos.SetName("rope_local_cos");
    inputs.rope_local_sin.SetName("rope_local_sin");

    LRT_TENSOR_ASSIGN_OR_RETURN(
        inputs.global_attention_mask,
        AttentionMask({1, 1, input_seq_len, input_seq_len},
                      /*is_local=*/false, config.sliding_window_size));
    inputs.global_attention_mask.SetName("global_attention_mask");

    LRT_TENSOR_ASSIGN_OR_RETURN(
        inputs.sliding_attention_mask,
        AttentionMask({1, 1, input_seq_len, input_seq_len},
                      /*is_local=*/true, config.sliding_window_size));
    inputs.sliding_attention_mask.SetName("sliding_attention_mask");
  } else {
    inputs.rope_global_cos.Set({.name = "rope_global_cos",
                                .type = Type::kFP32,
                                .shape = {1, 1, 1, config.global_key_size}});
    inputs.rope_global_sin.Set({.name = "rope_global_sin",
                                .type = Type::kFP32,
                                .shape = {1, 1, 1, config.global_key_size}});
    inputs.rope_local_cos.Set({.name = "rope_local_cos",
                               .type = Type::kFP32,
                               .shape = {1, 1, 1, config.head_dim}});
    inputs.rope_local_sin.Set({.name = "rope_local_sin",
                               .type = Type::kFP32,
                               .shape = {1, 1, 1, config.head_dim}});
    // Every past token bound to the local layers is inside their sliding
    // window.
    const int sliding_kv_cache_len =
        config.SlidingWindowKvCacheLen(kv_cache_len);
    inputs.sliding_attention_mask.Set(
        {.name = "sliding_attention_mask",
         .type = Type::kFP32,
         .shape = {1, 1, 1, sliding_kv_cache_len + 1}});
    inputs.global_attention_mask.Set({.name = "global_attention_mask",
                                      .type = Type::kFP32,
                                      .shape = {1, 1, 1, kv_cache_len + 1}});
  }

  inputs.key_caches.reserve(config.num_layers);
  inputs.value_caches.reserve(config.num_layers);
  for (int i = 0; i < config.num_layers; ++i) {
    const int head_dim = config.LayerHeadDim(i);
    const int num_kv_heads = config.LayerNumKvHeads(i);
    const int layer_kv_cache_len = config.KvCacheLen(i, kv_cache_len);
    inputs.key_caches.emplace_back(TensorInit{
        .name = absl::StrCat("key_cache_", i),
        .type = Type::kFP32,
        .shape = {batch_size, num_kv_heads, layer_kv_cache_len, head_dim}});
    inputs.value_caches.emplace_back(TensorInit{
        .name = absl::StrCat("value_cache_", i),
        .type = Type::kFP32,
        .shape = {batch_size, num_kv_heads, layer_kv_cache_len, head_dim}});
  }

  if (config.per_layer_input_dim > 0) {
    inputs.per_layer_token_embeddings.Set(
        {.name = "per_layer_token_embeddings",
         .type = Type::kFP32,
         .shape = {batch_size, input_seq_len, per_layer_inputs_dim}});
  }

  return inputs;
}

// Runs the prefill graph and returns the first predicted token.
absl::StatusOr<int32_t> ExecutePrefillPass(
    NnpackRunner& runner, Gemma4Inputs<>& inputs, Gemma4Outputs<>& outputs,
    const Config& config, const std::vector<int32_t>& input_tokens,
    const GemmaEmbeddingTable& token_embedding,
    const GemmaEmbeddingTable* emb_per_layer_table,
    PrefillTiming& prefill_timing, Gemma4Sampler* sampler) {
  TRACE_EVENT(kTensorApiCategory, "Prefill");
  if (input_tokens.empty()) {
    return absl::InvalidArgumentError("The prefill needs at least 1 token.");
  }
  const bool has_per_layer_input = config.per_layer_input_dim > 0;
  if (has_per_layer_input && emb_per_layer_table == nullptr) {
    return absl::InvalidArgumentError(
        "The prefill needs the per-layer embedding table.");
  }
  Timer::LapScope lap_scope = prefill_timing.prefill.Lap();

  // `Lookup` writes the rows with the width of the table: a table narrower than
  // the graph inputs would leave them partly unwritten and misaligned.
  LRT_TENSOR_ASSIGN_OR_RETURN(const int per_layer_inputs_dim,
                              CheckedPerLayerInputsDim(config));
  if (token_embedding.EmbeddingDim() != config.embed_dim ||
      (has_per_layer_input &&
       emb_per_layer_table->EmbeddingDim() != per_layer_inputs_dim)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected embedding tables of widths embed_dim=%d and num_layers * "
        "per_layer_input_dim=%d, got %d and %d.",
        config.embed_dim, per_layer_inputs_dim, token_embedding.EmbeddingDim(),
        emb_per_layer_table != nullptr ? emb_per_layer_table->EmbeddingDim()
                                       : 0));
  }
  const size_t seq_len = input_tokens.size();
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const size_t embedded_size,
      CheckedFloatBufferSize(seq_len, config.embed_dim));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const size_t per_layer_size,
      CheckedFloatBufferSize(seq_len, per_layer_inputs_dim));
  std::vector<float> embedded_input(embedded_size);
  // The rows of the per-layer embedding table already hold the embeddings of
  // every layer, in the layout of the graph input.
  std::vector<float> per_layer_tok_embs(per_layer_size);
  {
    TRACE_EVENT(kTensorApiCategory, "CpuPrep");
    Timer::LapScope cpu_prep_scope = prefill_timing.cpu_prep.Lap();
    LRT_TENSOR_RETURN_IF_ERROR(
        token_embedding.Lookup(input_tokens, absl::MakeSpan(embedded_input)));

    if (has_per_layer_input) {
      std::vector<int32_t> per_layer_tokens(input_tokens.size());
      absl::c_transform(input_tokens, per_layer_tokens.begin(),
                        [&](int32_t token) {
                          return config.PerLayerInputToken(token);
                        });
      LRT_TENSOR_RETURN_IF_ERROR(emb_per_layer_table->Lookup(
          per_layer_tokens, absl::MakeSpan(per_layer_tok_embs)));
    }
  }

  {
    TRACE_EVENT(kTensorApiCategory, "Uploads");
    Timer::LapScope uploads_scope = prefill_timing.uploads.Lap();
    LRT_TENSOR_RETURN_IF_ERROR(
        runner.SetInput(inputs.embedded_input, embedded_input));
    if (has_per_layer_input) {
      LRT_TENSOR_RETURN_IF_ERROR(runner.SetInput(
          inputs.per_layer_token_embeddings, per_layer_tok_embs));
    }
  }

  {
    TRACE_EVENT(kTensorApiCategory, "Run");
    Timer::LapScope run_scope = prefill_timing.run.Lap();
    LRT_TENSOR_RETURN_IF_ERROR(runner.Run());
  }

  LockedBufferSpan<const float> initial_output_locked =
      LockedBufferSpan<const float>::Empty();
  {
    TRACE_EVENT(kTensorApiCategory, "Readback");
    Timer::LapScope readback_scope = prefill_timing.readback.Lap();
    LRT_TENSOR_ASSIGN_OR_RETURN(initial_output_locked,
                                runner.ReadOutputAs<float>(outputs.logits));
  }

  // The prefill graph only computes the logits of the last prompt token.
  absl::Span<const float> prefill_logits(initial_output_locked.data(),
                                         initial_output_locked.size());
  if (prefill_logits.size() != static_cast<size_t>(config.vocab_size)) {
    return absl::InternalError(absl::StrFormat(
        "Prefill logits should hold %d values (one token) but hold %zu.",
        config.vocab_size, prefill_logits.size()));
  }

  return sampler != nullptr ? sampler->Sample(prefill_logits)
                            : ArgMax(prefill_logits);
}

// Runs one decode step for `current_token` and returns the next token.
absl::StatusOr<int32_t> ExecuteDecodeStep(
    NnpackRunner& decode_runner, Gemma4Inputs<>& decode_inputs,
    Gemma4Outputs<>& decode_outputs, const Config& config,
    int32_t current_token, int cache_len,
    const GemmaEmbeddingTable& token_embedding_table,
    const GemmaEmbeddingTable* emb_per_layer_table,
    absl::Span<float> token_embedding, absl::Span<float> per_layer_embedding,
    std::vector<float>& global_cos, std::vector<float>& global_sin,
    std::vector<float>& local_cos, std::vector<float>& local_sin,
    DecodeTiming& decode_timing, Gemma4Sampler* sampler) {
  TRACE_EVENT(kTensorApiCategory, "Decode");
  const bool has_per_layer_input = config.per_layer_input_dim > 0;
  if (has_per_layer_input && emb_per_layer_table == nullptr) {
    return absl::InvalidArgumentError(
        "The decode step needs the per-layer embedding table.");
  }

  // The local layers only attend to their sliding window and every key bound to
  // them is inside it (see `UpdateKvCache`), so both masks are all zeros.
  const int32_t global_seq_k = cache_len + 1;
  const int32_t sliding_seq_k = config.SlidingWindowKvCacheLen(cache_len) + 1;
  std::vector<float> sliding_mask(static_cast<size_t>(sliding_seq_k), 0.0f);
  std::vector<float> global_mask(static_cast<size_t>(global_seq_k), 0.0f);

  {
    TRACE_EVENT(kTensorApiCategory, "CpuPrep");
    Timer::LapScope cpu_prep_scope = decode_timing.cpu_prep.Lap();

    LRT_TENSOR_RETURN_IF_ERROR(
        token_embedding_table.LookupInto(current_token, token_embedding));
    if (has_per_layer_input) {
      LRT_TENSOR_RETURN_IF_ERROR(emb_per_layer_table->LookupInto(
          config.PerLayerInputToken(current_token), per_layer_embedding));
    }

    RopeCosSin(/*start=*/cache_len, /*seq_len=*/1, config.global_key_size,
               config.global_base_frequency, config.global_rope_proportion,
               absl::Span<float>(global_cos), absl::Span<float>(global_sin));
    RopeCosSin(/*start=*/cache_len, /*seq_len=*/1, config.head_dim,
               config.local_base_frequency, config.local_rope_proportion,
               absl::Span<float>(local_cos), absl::Span<float>(local_sin));

    const std::array<int32_t, 4> sliding_mask_shape = {1, 1, 1, sliding_seq_k};
    LRT_TENSOR_RETURN_IF_ERROR(decode_runner.ReshapeInput(
        decode_inputs.sliding_attention_mask, sliding_mask_shape));

    const std::array<int32_t, 4> global_mask_shape = {1, 1, 1, global_seq_k};
    LRT_TENSOR_RETURN_IF_ERROR(decode_runner.ReshapeInput(
        decode_inputs.global_attention_mask, global_mask_shape));
  }

  {
    TRACE_EVENT(kTensorApiCategory, "Uploads");
    Timer::LapScope uploads_scope = decode_timing.uploads.Lap();
    // The runner keeps a view over the data, which the caller keeps alive.
    // `LookupInto` wrote one row of each table: `SetInput` rejects tables of
    // other widths than the graph inputs.
    const absl::Span<const float> token_embedding_view =
        token_embedding.first(token_embedding_table.EmbeddingDim());
    LRT_TENSOR_RETURN_IF_ERROR(decode_runner.SetInput(
        decode_inputs.embedded_input, token_embedding_view));

    LRT_TENSOR_RETURN_IF_ERROR(
        decode_runner.SetInput(decode_inputs.rope_global_cos, global_cos));
    LRT_TENSOR_RETURN_IF_ERROR(
        decode_runner.SetInput(decode_inputs.rope_global_sin, global_sin));
    LRT_TENSOR_RETURN_IF_ERROR(
        decode_runner.SetInput(decode_inputs.rope_local_cos, local_cos));
    LRT_TENSOR_RETURN_IF_ERROR(
        decode_runner.SetInput(decode_inputs.rope_local_sin, local_sin));

    if (has_per_layer_input) {
      const absl::Span<const float> per_layer_embedding_view =
          per_layer_embedding.first(emb_per_layer_table->EmbeddingDim());
      LRT_TENSOR_RETURN_IF_ERROR(decode_runner.SetInput(
          decode_inputs.per_layer_token_embeddings, per_layer_embedding_view));
    }

    LRT_TENSOR_RETURN_IF_ERROR(decode_runner.SetInput(
        decode_inputs.sliding_attention_mask, sliding_mask));
    LRT_TENSOR_RETURN_IF_ERROR(decode_runner.SetInput(
        decode_inputs.global_attention_mask, global_mask));
  }

  {
    TRACE_EVENT(kTensorApiCategory, "Run");
    Timer::LapScope lap(decode_timing.run);
    LRT_TENSOR_RETURN_IF_ERROR(decode_runner.Run());
  }

  LockedBufferSpan<const float> logits_locked =
      LockedBufferSpan<const float>::Empty();
  {
    TRACE_EVENT(kTensorApiCategory, "Readback");
    Timer::LapScope readback_scope = decode_timing.readback.Lap();
    LRT_TENSOR_ASSIGN_OR_RETURN(
        logits_locked,
        decode_runner.ReadOutputAs<float>(decode_outputs.logits));
  }

  TRACE_EVENT(kTensorApiCategory, "Argmax");
  Timer::LapScope argmax_scope = decode_timing.argmax.Lap();
  if (logits_locked.size() == 0) {
    return absl::InternalError("Decode logits span is empty.");
  }
  // Reads the logits in place.
  const absl::Span<const float> logits(logits_locked.data(),
                                       logits_locked.size());
  return sampler != nullptr ? sampler->Sample(logits) : ArgMax(logits);
}

namespace {

// Checks that the cache of layer `layer_idx` holds the number of tokens that
// the decode graph inputs and attention masks assume after `cache_len` tokens.
absl::Status CheckKvCacheLen(const Config& config, const int layer_idx,
                             const int cache_len, const HostKvCache& cache) {
  const int expected_len = config.KvCacheLen(layer_idx, cache_len);
  if (cache.len() != expected_len) {
    return absl::InternalError(absl::StrFormat(
        "The KV cache of layer %d holds %d tokens after %d tokens but the "
        "decode graph expects %d.",
        layer_idx, cache.len(), cache_len, expected_len));
  }
  return absl::OkStatus();
}

// Binds `cache` ([num_kv_heads, len, head_dim]) to the decode graph input
// `input` without a copy.
absl::Status BindKvCache(NnpackRunner& decode_runner, const TensorHandle& input,
                         const HostKvCache& cache, const int batch_size,
                         const int num_kv_heads, const int head_dim) {
  const std::array<int32_t, 4> shape = {batch_size, num_kv_heads, cache.len(),
                                        head_dim};
  LRT_TENSOR_RETURN_IF_ERROR(decode_runner.ReshapeInput(input, shape));
  const absl::Span<const float> data = cache.data();
  return decode_runner.SetInput(input, data);
}

}  // namespace

absl::Status CheckSlidingWindowSize(const Config& config) {
  if (config.sliding_window_size == 1) {
    // The local layers would keep no past token, which the decode graph can't
    // express.
    return absl::InvalidArgumentError(
        "sliding_window_size must be 0 (disabled) or at least 2.");
  }
  return absl::OkStatus();
}

absl::Status InitKvCacheFromPrefill(
    NnpackRunner& prefill_runner, Gemma4Outputs<>& prefill_outputs,
    NnpackRunner& decode_runner, Gemma4Inputs<>& decode_inputs,
    const Config& config, int cache_len, int max_cache_len, int batch_size,
    const std::vector<int>& sharing_patterns,
    std::vector<std::optional<HostKvCache>>& host_key_caches,
    std::vector<std::optional<HostKvCache>>& host_value_caches) {
  TRACE_EVENT(kTensorApiCategory, "InitKvCacheFromPrefill");
  LRT_TENSOR_RETURN_IF_ERROR(CheckSlidingWindowSize(config));
  for (int i = 0; i < config.num_layers; ++i) {
    if (sharing_patterns[i] != i) {
      continue;
    }
    const int head_dim = config.LayerHeadDim(i);
    const int num_kv_heads = config.LayerNumKvHeads(i);
    const int window_len = config.KvCacheWindow(i);

    LRT_TENSOR_ASSIGN_OR_RETURN(
        host_key_caches[i],
        HostKvCache::Create(num_kv_heads, head_dim, max_cache_len, window_len));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        host_value_caches[i],
        HostKvCache::Create(num_kv_heads, head_dim, max_cache_len, window_len));

    LRT_TENSOR_ASSIGN_OR_RETURN(
        LockedBufferSpan<const float> key_locked,
        prefill_runner.ReadOutputAs<float>(prefill_outputs.key_caches[i]));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        LockedBufferSpan<const float> value_locked,
        prefill_runner.ReadOutputAs<float>(prefill_outputs.value_caches[i]));
    LRT_TENSOR_RETURN_IF_ERROR(host_key_caches[i]->InitFromPrefill(
        absl::MakeConstSpan(key_locked.data(), key_locked.size()), cache_len));
    LRT_TENSOR_RETURN_IF_ERROR(host_value_caches[i]->InitFromPrefill(
        absl::MakeConstSpan(value_locked.data(), value_locked.size()),
        cache_len));
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckKvCacheLen(config, i, cache_len, *host_key_caches[i]));
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckKvCacheLen(config, i, cache_len, *host_value_caches[i]));

    LRT_TENSOR_RETURN_IF_ERROR(BindKvCache(
        decode_runner, decode_inputs.key_caches[i], *host_key_caches[i],
        batch_size, num_kv_heads, head_dim));
    LRT_TENSOR_RETURN_IF_ERROR(BindKvCache(
        decode_runner, decode_inputs.value_caches[i], *host_value_caches[i],
        batch_size, num_kv_heads, head_dim));
  }
  return absl::OkStatus();
}

absl::Status UpdateKvCache(
    NnpackRunner& decode_runner, Gemma4Inputs<>& decode_inputs,
    Gemma4Outputs<>& decode_outputs, const Config& config, int cache_len,
    int batch_size, const std::vector<int>& sharing_patterns,
    std::vector<std::optional<HostKvCache>>& host_key_caches,
    std::vector<std::optional<HostKvCache>>& host_value_caches,
    DecodeTiming& decode_timing) {
  TRACE_EVENT(kTensorApiCategory, "UpdateKvCache");
  for (int i = 0; i < config.num_layers; ++i) {
    if (sharing_patterns[i] != i) {
      continue;
    }
    if (!host_key_caches[i].has_value() || !host_value_caches[i].has_value()) {
      return absl::FailedPreconditionError(
          absl::StrFormat("The KV cache of layer %d isn't initialized.", i));
    }
    const int head_dim = config.LayerHeadDim(i);
    const int num_kv_heads = config.LayerNumKvHeads(i);

    LockedBufferSpan<const float> new_key_locked =
        LockedBufferSpan<const float>::Empty();
    LockedBufferSpan<const float> new_value_locked =
        LockedBufferSpan<const float>::Empty();

    {
      TRACE_EVENT(kTensorApiCategory, "KvCache::Readback");
      Timer::LapScope readback_scope = decode_timing.cache_readback.Lap();
      LRT_TENSOR_ASSIGN_OR_RETURN(
          new_key_locked,
          decode_runner.ReadOutputAs<float>(decode_outputs.key_caches[i]));

      LRT_TENSOR_ASSIGN_OR_RETURN(
          new_value_locked,
          decode_runner.ReadOutputAs<float>(decode_outputs.value_caches[i]));
    }

    {
      TRACE_EVENT(kTensorApiCategory, "KvCache::AppendAndUpload");
      Timer::LapScope upload_scope = decode_timing.cache_upload.Lap();
      LRT_TENSOR_RETURN_IF_ERROR(host_key_caches[i]->Push(
          absl::MakeConstSpan(new_key_locked.data(), new_key_locked.size())));
      LRT_TENSOR_RETURN_IF_ERROR(host_value_caches[i]->Push(absl::MakeConstSpan(
          new_value_locked.data(), new_value_locked.size())));
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckKvCacheLen(config, i, cache_len + 1, *host_key_caches[i]));
      LRT_TENSOR_RETURN_IF_ERROR(
          CheckKvCacheLen(config, i, cache_len + 1, *host_value_caches[i]));

      // The local layers' windows move in memory as they slide, so the caches
      // are bound again after every step. It's only a pointer update.
      LRT_TENSOR_RETURN_IF_ERROR(BindKvCache(
          decode_runner, decode_inputs.key_caches[i], *host_key_caches[i],
          batch_size, num_kv_heads, head_dim));
      LRT_TENSOR_RETURN_IF_ERROR(BindKvCache(
          decode_runner, decode_inputs.value_caches[i], *host_value_caches[i],
          batch_size, num_kv_heads, head_dim));
    }
  }
  return absl::OkStatus();
}

}  // namespace litert::tensor::examples::gemma4
