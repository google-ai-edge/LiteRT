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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_DECODER_FORWARD_PASS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_DECODER_FORWARD_PASS_H_

// Model-agnostic forward pass of a text decoder on the Tensor API.
//
// A decoder is a stack of layers that each carry per-sequence state of one of
// three kinds: a KV cache (attention), a conv + recurrent state pair (linear
// attention / SSM such as Gated DeltaNet), or a conv window alone (gated short
// convolutions such as LFM2). `DecoderLayout` describes the
// stack (sizes and the state kind of every layer); everything in this header
// is driven by it and knows nothing about a particular model.
//
// A `ForwardPass` is one compiled graph with fixed shapes: `seq_len` new
// tokens attending over a cache of `cache_len` earlier tokens (0 for a prefill
// from the start of a sequence). A `RuntimeBackend<ConfigT>` compiles passes
// for one execution backend. `BuildDecoderForwardGraph` declares the
// placeholders and output names in the order `FlattenInputs` /
// `UnflattenOutputs` use, and delegates the model body to a callable.
//
// Every pass takes an additive attention mask and RoPE tables. Models that mix
// local sliding-window and global attention layers (Gemma 3/4-style) opt into
// a second, local set of mask and RoPE tables through the `local_*` fields of
// `DecoderLayout`; the graph body then picks one set per layer.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common {

// Kind of per-sequence state a decoder layer carries.
enum class LayerStateKind {
  // Keys / values of past tokens, [1, num_kv_heads, cache_len, head_dim].
  kKvCache,
  // A conv window and a recurrent state (linear attention / SSM), with fixed
  // shapes independent of the sequence length.
  kConvRecurrent,
  // A conv window alone (short-convolution mixers), fixed shape.
  kConv,
  // No per-sequence state (e.g. a layer that shares another layer's KV cache).
  kNone,
};

struct LayerStateSpec {
  LayerStateKind kind = LayerStateKind::kKvCache;
  // kKvCache.
  int num_kv_heads = 0;
  // Optional separate head count for `value_cache_<l>` / `value_<l>` (0 =
  // same as `num_kv_heads`). Lets architectures that pack auxiliary per-token
  // state into extra key-cache heads (e.g. QSA indexer keys) avoid allocating
  // matching dummy zero heads in the value cache.
  int value_num_kv_heads = 0;
  int head_dim = 0;
  // Optional local sliding-window size for `kKvCache` layers (0 = full causal
  // attention). When > 0, each query attends to at most `sliding_window` keys
  // (itself plus up to `sliding_window - 1` cached tokens), so the layer's KV
  // cache capacity is capped at `max(1, sliding_window - 1)` and updated as a
  // circular ring buffer.
  int sliding_window = 0;
  // kKvCache: true when the model graph keeps this layer's KV cache as INT8
  // integers on backends with INT8 device caches (ML Drift): its
  // `key_cache_<l>` / `value_cache_<l>` placeholders and `key_<l>` /
  // `value_<l>` outputs are then `Type::kI8` there, and the backend allocates
  // INT8 device caches. Other backends ignore it (the graph keeps float caches
  // there).
  bool int8_kv_cache = false;
  // kKvCache with `sliding_window > 0`: one more ring slot than the window
  // needs, so that the slot a decode token writes (`RingBufferSlot`) holds a
  // token outside its window. A graph may then write the token's keys / values
  // into the cache before attending over it (`ForwardGraph::kv_write_pos`).
  // The mask hides the extra slot, so the results do not change.
  bool ring_buffer_spare_slot = false;
  // kConvRecurrent / kConv, shapes without the batch dimension (e.g.
  // `[kernel - 1, conv_dim]` and `[num_v_heads, key_head_dim, value_head_dim]`;
  // `recurrent_state_shape` is empty for kConv).
  std::vector<int> conv_state_shape;
  std::vector<int> recurrent_state_shape;

  static LayerStateSpec KvCache(int num_kv_heads, int head_dim,
                                int sliding_window = 0) {
    return {.kind = LayerStateKind::kKvCache,
            .num_kv_heads = num_kv_heads,
            .head_dim = head_dim,
            .sliding_window = sliding_window};
  }
  static LayerStateSpec ConvRecurrent(std::vector<int> conv_state_shape,
                                      std::vector<int> recurrent_state_shape) {
    return {.kind = LayerStateKind::kConvRecurrent,
            .conv_state_shape = std::move(conv_state_shape),
            .recurrent_state_shape = std::move(recurrent_state_shape)};
  }
  static LayerStateSpec Conv(std::vector<int> conv_state_shape) {
    return {.kind = LayerStateKind::kConv,
            .conv_state_shape = std::move(conv_state_shape)};
  }
  static LayerStateSpec None() { return {.kind = LayerStateKind::kNone}; }

  bool IsNone() const { return kind == LayerStateKind::kNone; }
  bool IsKvCache() const { return kind == LayerStateKind::kKvCache; }
  bool HasConvState() const {
    return kind == LayerStateKind::kConv ||
           kind == LayerStateKind::kConvRecurrent;
  }
  bool HasRecurrentState() const {
    return kind == LayerStateKind::kConvRecurrent;
  }
  // Number of state tensors the layer reads / writes per pass (2 for a KV
  // cache or a conv + recurrent pair, 1 for a conv window alone, 0 for kNone).
  int NumStateTensors() const {
    if (IsNone()) return 0;
    return HasRecurrentState() || IsKvCache() ? 2 : 1;
  }
  // Effective KV cache capacity for this layer given a sequence budget
  // `cache_len`. When `sliding_window > 0`, at most
  // `max(1, sliding_window - 1)` past tokens need to be retained for future
  // decode queries (plus one with `ring_buffer_spare_slot`).
  int EffectiveCacheLen(int cache_len) const {
    if (!IsKvCache() || cache_len <= 0) return 0;
    if (sliding_window > 0) {
      const int window_cap = (sliding_window > 1 ? sliding_window - 1 : 1) +
                             (ring_buffer_spare_slot ? 1 : 0);
      return cache_len < window_cap ? cache_len : window_cap;
    }
    return cache_len;
  }
  // Maps a logical token position `pos` to its slot in a KV cache of
  // `capacity` tokens (circular ring buffer when `sliding_window > 0`).
  int RingBufferSlot(int pos, int capacity) const {
    if (sliding_window > 0 && capacity > 0) {
      return pos % capacity;
    }
    return pos;
  }
  // Effective head count for the value cache (`num_kv_heads` unless
  // `value_num_kv_heads` is explicitly set).
  int EffectiveValueNumKvHeads() const {
    return value_num_kv_heads > 0 ? value_num_kv_heads : num_kv_heads;
  }
  // Elements of one key-cache tensor for `cache_len` tokens.
  int64_t KvCacheSize(int cache_len) const {
    return static_cast<int64_t>(num_kv_heads) * cache_len * head_dim;
  }
  // Elements of one value-cache tensor for `cache_len` tokens.
  int64_t ValueCacheSize(int cache_len) const {
    return static_cast<int64_t>(EffectiveValueNumKvHeads()) * cache_len *
           head_dim;
  }
  int64_t ConvStateSize() const;
  int64_t RecurrentStateSize() const;
};

// Sizes of a decoder that the backend-neutral runtime code needs.
struct DecoderLayout {
  int hidden_size = 0;
  int vocab_size = 0;
  // RoPE: number of rotated dims per head (0 when the model has no RoPE
  // tables as graph inputs) and the base frequency.
  int rotary_dim = 0;
  float rope_theta = 10000.0f;
  // Proportional RoPE: fraction in [0, 1] of the `rotary_dim / 2` frequency
  // pairs of `rope_cos` / `rope_sin` that rotate; the other pairs get
  // frequency 0 (cos 1, sin 0), see `RopeTables`. 1 (the default) rotates
  // every pair. Gemma 4-style global layers rotate e.g. 0.25 of the pairs of
  // a full-head table (`rotary_dim == head_dim`), which differs from partial
  // RoPE over the leading `0.25 * head_dim` channels.
  float rope_proportion = 1.0f;

  // Optional local attention inputs, for models that mix local
  // sliding-window and global attention layers with different masks and RoPE
  // tables (Gemma 3/4-style). They are enabled by `local_rotary_dim > 0`
  // (`HasLocalAttentionInputs()`); the default layout has none. When enabled,
  // every pass also takes `local_attention_mask`, `local_rope_cos` and
  // `local_rope_sin` (see `DecoderInputs`), built from the fields below like
  // the global inputs are built from `rotary_dim`, `rope_theta`,
  // `rope_proportion` and the largest KV cache. The graph body feeds the
  // local inputs to the local layers and the global ones to the others.
  //
  // Rotated dims per head of `local_rope_cos` / `local_rope_sin` (even when
  // > 0; 0 disables the local inputs).
  int local_rotary_dim = 0;
  // Base frequency and proportion (see `rope_proportion`) of the local RoPE
  // tables.
  float local_rope_theta = 10000.0f;
  float local_rope_proportion = 1.0f;
  // Sliding window of the local layers (0 = full causal attention): each local
  // query attends to itself and up to `local_sliding_window - 1` earlier
  // tokens. The `kKvCache` layers that read the local inputs must have
  // `LayerStateSpec::sliding_window == local_sliding_window`, and the other
  // `kKvCache` layers `sliding_window == 0` (see `Validate`).
  int local_sliding_window = 0;

  // Optional per-layer token embedding dimension (e.g. Gemma 4 E2B/E4B
  // `hidden_size_per_layer_input = 256`). When > 0 (`HasPerLayerInputs()`),
  // every pass takes an additional head placeholder `per_layer_inputs` of shape
  // `[1, seq_len, num_layers() * per_layer_input_dim]` looked up on the host
  // from `ModelTraits::PerLayerEmbeddingTensorName()`.
  int per_layer_input_dim = 0;
  // Optional explicit width of `per_layer_inputs` (`TotalPerLayerInputDim()`).
  // When > 0 it overrides `num_layers() * per_layer_input_dim`, for models
  // whose host-computed
  // per-layer inputs feed only a subset of the layers or whose layout carries
  // extra state-only entries (e.g. hashed n-gram Per-Layer Embeddings computed
  // by a `PerLayerInputProvider`).
  int per_layer_input_total_dim = 0;

  std::vector<LayerStateSpec> layers;

  int num_layers() const { return static_cast<int>(layers.size()); }
  bool HasKvCacheLayers() const;
  // True when any layer carries a conv window (kConvRecurrent or kConv).
  bool HasConvRecurrentLayers() const;
  // True when passes take the local attention inputs.
  bool HasLocalAttentionInputs() const { return local_rotary_dim > 0; }
  // True when passes take `per_layer_inputs`.
  bool HasPerLayerInputs() const { return TotalPerLayerInputDim() > 0; }
  int TotalPerLayerInputDim() const {
    return per_layer_input_total_dim > 0 ? per_layer_input_total_dim
                                         : num_layers() * per_layer_input_dim;
  }
  // Number of leading pass inputs that are not per-layer state, in placeholder
  // order: `embedded_input`, `attention_mask`, `rope_cos`, `rope_sin`, then
  // `local_attention_mask`, `local_rope_cos`, `local_rope_sin` when
  // `HasLocalAttentionInputs()`, then `per_layer_inputs` when
  // `HasPerLayerInputs()`.
  int NumHeadInputs() const {
    return 4 + (HasLocalAttentionInputs() ? 3 : 0) +
           (HasPerLayerInputs() ? 1 : 0);
  }
  // Maximum `EffectiveCacheLen(cache_len)` across all KV-cache layers (or
  // `cache_len` when the model has no KV-cache layers).
  int EffectiveMaxCacheLen(int cache_len) const;
  // Number of cached tokens the local attention mask spans for a sequence
  // budget `cache_len`: the `LayerStateSpec::EffectiveCacheLen(cache_len)` of
  // a local `kKvCache` layer, i.e. `min(cache_len, max(1,
  // local_sliding_window - 1))` (plus one with
  // `LayerStateSpec::ring_buffer_spare_slot`), or `cache_len` when
  // `local_sliding_window == 0`; 0 when `cache_len <= 0`.
  int LocalMaskCacheLen(int cache_len) const;
  // True when every `kKvCache` layer has the same
  // `EffectiveCacheLen(cache_len)`.
  bool HasUniformKvCacheCapacity(int cache_len) const;
  // Returns the common `sliding_window` across all `kKvCache` layers when they
  // all share the same value, or 0 otherwise.
  int UniformSlidingWindow() const;
  // Number of graph outputs of a pass: logits plus every layer's state.
  int NumOutputs() const;
  // Checks the opt-in RoPE and local attention fields: `rope_proportion` and
  // `local_rope_proportion` in [0, 1] and, when `HasLocalAttentionInputs()`,
  // an even `local_rotary_dim`, `local_sliding_window >= 0`, and every
  // `kKvCache` layer either global (`sliding_window == 0`) or local
  // (`sliding_window == local_sliding_window`). Layouts that leave these
  // fields at their defaults are always valid.
  absl::Status Validate() const;
};

// Graph placeholders of one forward pass. Entries of the per-layer vectors
// that do not apply to a layer's state kind are invalid handles; empty vectors
// mean "no cache" (prefill from the start of a sequence). Backends bind every
// declared placeholder, so the graph body must consume all of them.
template <class... Mixins>
struct DecoderInputs {
  // Token embeddings, [batch, seq_len, hidden_size] (the embedding lookup is
  // done on the host; large vocabularies are better kept off the graph).
  Tensor<Mixins...> embedded_input = TensorHandle::Invalid();
  // Additive attention mask broadcastable to
  // [batch, num_heads, seq_len, seq_len + mask_cache_len] with
  // `mask_cache_len = DecoderLayout::EffectiveMaxCacheLen(cache_len)` (the
  // largest KV cache; 0 for a prefill from the start of a sequence).
  Tensor<Mixins...> attention_mask = TensorHandle::Invalid();
  // RoPE tables for the rotated part of the head, [1, 1, seq_len, rotary_dim].
  Tensor<Mixins...> rope_cos = TensorHandle::Invalid();
  Tensor<Mixins...> rope_sin = TensorHandle::Invalid();
  // Local attention inputs for the local sliding-window layers, declared only
  // when `DecoderLayout::HasLocalAttentionInputs()` (invalid handles
  // otherwise): the additive mask [1, 1, seq_len, local_mask_cache_len +
  // seq_len] with `local_mask_cache_len =
  // DecoderLayout::LocalMaskCacheLen(cache_len)` (0 for a prefill from the
  // start of a sequence), and the RoPE tables [1, 1, seq_len,
  // local_rotary_dim].
  Tensor<Mixins...> local_attention_mask = TensorHandle::Invalid();
  Tensor<Mixins...> local_rope_cos = TensorHandle::Invalid();
  Tensor<Mixins...> local_rope_sin = TensorHandle::Invalid();
  // Optional per-layer token embeddings, [batch, seq_len,
  // layout.TotalPerLayerInputDim()], declared only when
  // `DecoderLayout::HasPerLayerInputs()`.
  Tensor<Mixins...> per_layer_inputs = TensorHandle::Invalid();
  // Per-layer KV caches, [batch, num_kv_heads, cache_len, head_dim].
  std::vector<Tensor<Mixins...>> key_caches;
  std::vector<Tensor<Mixins...>> value_caches;
  // Per-layer conv / recurrent states (kConvRecurrent layers only), with a
  // leading batch dimension; an invalid entry means "start of sequence".
  std::vector<Tensor<Mixins...>> conv_states;
  std::vector<Tensor<Mixins...>> recurrent_states;
};

// Graph outputs of one forward pass.
template <class... Mixins>
struct DecoderOutputs {
  // [batch, seq_len, vocab_size].
  Tensor<Mixins...> logits;
  // Keys and values of the *current* tokens, one entry per layer (invalid for
  // kConvRecurrent layers). The runtime appends them to the caches.
  std::vector<Tensor<Mixins...>> key_caches;
  std::vector<Tensor<Mixins...>> value_caches;
  // States after the current tokens, one entry per layer (invalid for
  // kKvCache layers); same shapes as the inputs, fed back as-is.
  std::vector<Tensor<Mixins...>> conv_states;
  std::vector<Tensor<Mixins...>> recurrent_states;

  std::vector<TensorHandle> GetAllHandles() const {
    std::vector<TensorHandle> handles;
    handles.push_back(logits);
    for (const auto* list :
         {&key_caches, &value_caches, &conv_states, &recurrent_states}) {
      for (const Tensor<Mixins...>& t : *list) {
        if (t.GetStatus().ok()) handles.push_back(t);
      }
    }
    return handles;
  }
};

// Host data fed to one forward pass. The spans must stay valid until `Run`
// returns (backends may keep views rather than copies).
//
// When a backend supports device-resident sequence state
// (`RuntimeBackend::SupportsDeviceState() == true`), the per-layer state
// vectors may be left empty on decode passes (`cache_len > 0`): the backend
// reads and updates the state directly on the device (in its native device
// dtype, e.g. FP16 on ML Drift GPU). Likewise, when
// `SupportsDeviceMaskAndRope()` / `SupportsDeviceTokenEmbedding()` are true,
// the mask, RoPE, and embedding spans below may be left empty and computed on
// device (except `per_layer_inputs` computed by a host `PerLayerInputProvider`,
// which are always passed). Non-empty mask and RoPE spans override the device-
// computed defaults only when `SupportsHostMaskAndRopeOverride()` is true;
// callers that supply explicit host masks or RoPE tables (such as custom
// attention masks) should check `SupportsHostMaskAndRopeOverride()`.
// TODO(b/577601974): Replace host `absl::Span<const float>` fields with typed
// `Buffer` handles so host-staged FP16 backends can pass native-dtype buffers
// without an intermediate FP32 span.
struct ForwardInputs {
  absl::Span<const int> token_ids;         // [seq_len], for device embedding
  absl::Span<const float> embedded_input;  // [1, seq_len, hidden_size]
  // [1, 1, seq_len, EffectiveMaxCacheLen(cache_len) + seq_len], additive
  // (0 = attend, -1e9 = don't).
  absl::Span<const float> attention_mask;
  absl::Span<const float> rope_cos;  // [1, 1, seq_len, rotary_dim]
  absl::Span<const float> rope_sin;
  // Local attention inputs: required when the layout
  // `HasLocalAttentionInputs()`, empty otherwise.
  //   [1, 1, seq_len, LocalMaskCacheLen(cache_len) + seq_len], additive.
  absl::Span<const float> local_attention_mask;
  absl::Span<const float> local_rope_cos;  // [1, 1, seq_len, local_rotary_dim]
  absl::Span<const float> local_rope_sin;
  // Per-layer token embeddings: required when the layout
  // `HasPerLayerInputs()`, empty otherwise.
  //   [1, seq_len, TotalPerLayerInputDim()]
  absl::Span<const float> per_layer_inputs;
  // Position in the cache where the `seq_len` new tokens start (`0` for
  // prefill); used by backends with device-resident state.
  int start_pos = 0;
  // When true, the caller only needs the logits of the final token position,
  // allowing backends to return `[1, vocab_size]` instead of
  // `[seq_len, vocab_size]`.
  bool last_token_logits_only = false;
  // When true, the caller only needs greedy argmax token IDs rather than full
  // logits, allowing backends with an on-device `argmax` to skip the logits
  // download. Populates `sampled_token` with the final position's argmax, and
  // when `last_token_logits_only` is false also populates `sampled_tokens` for
  // every position in the batch. Callers must not rely on it when
  // `sample_argmax_prefix_channels` is positive: prefix argmax then takes
  // precedence, and backends without prefix argmax return the full output
  // tensor in `outputs.logits` instead.
  bool sample_argmax_only = false;
  // When > 0 and `< output_channels`, backends with on-device argmax compute
  // greedy argmax over channels `[0, sample_argmax_prefix_channels)`
  // (populating `sampled_token` and, when `!last_token_logits_only`,
  // `sampled_tokens`) and copy only the tail channels
  // `[sample_argmax_prefix_channels, output_channels)` into `outputs.logits`.
  // Backends that do not implement this fast path ignore the field (and
  // `sample_argmax_only`) and return the full output tensor in
  // `outputs.logits`.
  int sample_argmax_prefix_channels = 0;
  // When true (e.g. non-final chunks in chunked prefill), the caller does not
  // read `logits` or `sampled_token` at all (only the updated sequence state),
  // allowing device-state backends to skip downloading logits.
  bool skip_logits = false;
  // Deferred steps (`ForwardPass::EnqueueDeferredStep`): when > 0, the step
  // returns its `sample_top_k` highest logits (`WaitStepTopK`) instead of its
  // argmax token.
  int sample_top_k = 0;
  // Per layer, indexed by layer index; only read when cache_len > 0 and only
  // for the layers of the matching state kind.
  //   kKvCache:       [1, num_kv_heads, cache_len, head_dim]
  std::vector<absl::Span<const float>> key_caches;
  std::vector<absl::Span<const float>> value_caches;
  //   kConvRecurrent: [1] + conv_state_shape and [1] + recurrent_state_shape
  std::vector<absl::Span<const float>> conv_states;
  std::vector<absl::Span<const float>> recurrent_states;
};

// Host data produced by one forward pass. When the backend manages state on
// device, only `logits` (or `sampled_token`) is populated.
struct ForwardOutputs {
  std::vector<float> logits;  // [seq_len, vocab_size] or [1, vocab_size]
  std::optional<int> sampled_token;
  // Argmax token ID per input position `[seq_len]` when `sample_argmax_only`
  // is true and `last_token_logits_only` is false; empty otherwise.
  std::vector<int> sampled_tokens;
  // Top-k logits and token IDs of the last position in descending order (ties
  // by smaller token) when `ForwardInputs::sample_top_k > 0` was executed on
  // device; empty when full `logits` were returned instead.
  std::vector<float> top_k_logits;
  std::vector<int> top_k_tokens;
  // Per layer, indexed by layer index; empty for the other state kind (or when
  // state is kept on device).
  //   kKvCache: keys / values of the new tokens,
  //             [num_kv_heads, seq_len, head_dim]
  std::vector<std::vector<float>> keys;
  std::vector<std::vector<float>> values;
  //   kConvRecurrent: states after the new tokens (input shapes).
  std::vector<std::vector<float>> conv_states;
  std::vector<std::vector<float>> recurrent_states;
};

// Computes the host `per_layer_inputs` of a pass for layouts with
// `HasPerLayerInputs()` whose per-layer inputs are not a plain per-token table
// lookup (e.g. hashed n-gram Per-Layer Embeddings that depend on the preceding
// tokens of the sequence). Implementations may keep the token history of the
// current sequence; `Compute` is called with non-decreasing `start_pos` within
// a sequence, and a `start_pos` at or before an earlier call (new sequence,
// truncation, or speculative-decoding rollback) discards the history from
// `start_pos` on. The runtime never passes a `start_pos` beyond the tokens
// seen so far; implementations may reject one with an error.
class PerLayerInputProvider {
 public:
  virtual ~PerLayerInputProvider() = default;
  // Returns `[tokens.size(), TotalPerLayerInputDim()]` row-major FP32
  // per-layer inputs (the width of the `DecoderLayout` the provider was created
  // for) for `tokens` at sequence positions `start_pos ..`.
  virtual absl::StatusOr<std::vector<float>> Compute(
      int start_pos, absl::Span<const int> tokens) = 0;
};

// One compiled forward graph. Reusable across calls with the same shapes.
//
// Single-token passes of backends with device state may also run pipelined
// decoding (`SupportsDeferredSteps()`), for both greedy argmax
// (`WaitStepToken`) and top-k sampling (`sample_top_k` / `WaitStepTopK`): the
// host enqueues step t + 1 before the token of step t is known, and supplies
// the inputs that depend on that token once it is. The device then runs the
// steps back to back while the host prepares the next one. Usage:
//
//   EnqueueDeferredStep(inputs of step 0)   -> id0
//   ProvideStepTokenInputs(id0, ...)
//   EnqueueDeferredStep(inputs of step 1)   -> id1  (runs after step 0)
//   WaitStepToken(id0)                      -> token of step 0
//   ProvideStepTokenInputs(id1, inputs from that token)
//   ...
//
// Every enqueued step gets its token inputs and is then waited for, in order
// (`Run` and the destruction of the pass drain the remaining ones, see
// `DrainDeferredSteps`).
class ForwardPass {
 public:
  // Maximum number of deferred steps enqueued and not yet waited for.
  static constexpr int kMaxDeferredSteps = 2;

  virtual ~ForwardPass() = default;
  virtual absl::StatusOr<ForwardOutputs> Run(const ForwardInputs& inputs) = 0;

  // Snapshot of this compiled pass, without replaying work. Return a single
  // JSON object with no input text, token IDs or paths, or empty if
  // unavailable.
  virtual std::string PerformanceReportJson() const { return {}; }

  // True when the pass supports the deferred steps below.
  virtual bool SupportsDeferredSteps() const { return false; }
  // Enqueues a step of one token at `inputs.start_pos` that samples its greedy
  // argmax token (or its top-k logits) on the device. `inputs` holds everything
  // but the inputs that depend on the token (`embedded_input`,
  // `per_layer_inputs`), which are consumed here (the spans need not outlive
  // the call). The device starts the step once `ProvideStepTokenInputs`
  // supplied the token inputs. Returns the id of the step. On errors, the
  // earlier steps still in flight may be drained (see `DrainDeferredSteps`).
  virtual absl::StatusOr<int64_t> EnqueueDeferredStep(
      const ForwardInputs& inputs) {
    return absl::UnimplementedError("deferred steps are not supported");
  }
  // Supplies the token inputs of step `id` (`[1, 1, hidden_size]` and, for
  // layouts with per-layer inputs, `[1, 1, TotalPerLayerInputDim()]`), after
  // every earlier step got its own.
  virtual absl::Status ProvideStepTokenInputs(
      int64_t id, absl::Span<const float> embedded_input,
      absl::Span<const float> per_layer_inputs) {
    return absl::UnimplementedError("deferred steps are not supported");
  }
  // Waits for step `id` (the oldest one not waited for) and returns its
  // greedy argmax token.
  virtual absl::StatusOr<int> WaitStepToken(int64_t id) {
    return absl::UnimplementedError("deferred steps are not supported");
  }
  // Largest `ForwardInputs::sample_top_k` supported on device in `Run()`
  // (0: not supported; callers fall back to host top-k over full `logits`).
  virtual int MaxDeviceTopK() const { return 0; }
  // Largest `ForwardInputs::sample_top_k` of deferred steps (0: none).
  virtual int MaxDeferredTopK() const { return 0; }
  // Waits for step `id` (the oldest one not waited for), enqueued with
  // `sample_top_k > 0`, and returns its `sample_top_k` highest logits in
  // descending order (ties by smaller token) in `logits` and their tokens in
  // `tokens`.
  virtual absl::Status WaitStepTopK(int64_t id, std::vector<float>* logits,
                                    std::vector<int>* tokens) {
    return absl::UnimplementedError("deferred steps are not supported");
  }
  // Ends every deferred step that was not waited for, e.g. after an error:
  // the ones without token inputs run on stale ones, and their tokens are
  // dropped. Their keys / values land in the cache slots of their positions.
  virtual absl::Status DrainDeferredSteps() { return absl::OkStatus(); }

  // Optional zero-overhead per-token hardware timing breakdown collected across
  // steady-state pipelined decode steps (populated on Metal from command buffer
  // hardware `GPUStartTime` / `GPUEndTime` timestamps).
  struct DecodeTimingBreakdown {
    int steps = 0;
    double gpu_sum_ms = 0.0;
    double gpu_span_ms = 0.0;
    double cb0_ms = 0.0;
    double cb_last_ms = 0.0;
    double intra_cb_gap_ms = 0.0;
    double inter_step_gap_ms = 0.0;
    double wakeup_ms = 0.0;
    double provide_ms = 0.0;
    double enqueue_ms = 0.0;
    double num_cbs = 0.0;
  };
  virtual DecodeTimingBreakdown LastDecodeTimingBreakdown() const { return {}; }
  virtual void ResetDecodeTimingBreakdown() {}
};

// Opaque reference to a `RuntimeBackend`'s preloaded read-only weight store,
// tagged with the backend kind so receiving backends can validate it before
// casting `handle`.
struct SharedWeightStoreRef {
  // Backend identifier (empty when the backend does not share weights).
  absl::string_view kind;
  // Backend-specific store; only meaningful to backends of the same `kind`.
  const void* handle = nullptr;

  bool valid() const { return !kind.empty() && handle != nullptr; }
};

// Compiles forward passes of a model (described by `ConfigT`) for one
// execution backend.
template <class ConfigT>
class RuntimeBackend {
 public:
  virtual ~RuntimeBackend() = default;
  virtual absl::string_view Name() const = 0;

  // Opt in before compiling any passes. Unsupported backends need not collect
  // additional data: the CLI still reports host measurements.
  virtual void SetPerformanceReporting(bool /*enabled*/) {}
  // True when the backend keeps the per-layer sequence state on device across
  // `Prefill` and `Decode` with zero host <-> device copies.
  virtual bool SupportsDeviceState() const { return false; }
  // True when the backend computes causal attention masks and RoPE tables on
  // device from `ForwardInputs::start_pos` and `seq_len` (for a layout with
  // `HasLocalAttentionInputs()`, the local ones as well); the runtime may then
  // leave the mask and RoPE spans of `ForwardInputs` empty.
  virtual bool SupportsDeviceMaskAndRope() const { return false; }
  // True when the backend honors non-empty host attention mask and RoPE spans
  // passed in `ForwardInputs` verbatim instead of ignoring or rewriting them in
  // favor of device-computed defaults. Defaults to `false` (explicit opt-in)
  // because backends with dynamic KV reshape or delegating wrappers may ignore
  // or replace caller-supplied masks or RoPE tables even when
  // `SupportsDeviceMaskAndRope()` is `false`.
  virtual bool SupportsHostMaskAndRopeOverride() const { return false; }
  // True when the backend performs the token embedding lookup on device from
  // `ForwardInputs::token_ids`.
  virtual bool SupportsDeviceTokenEmbedding() const { return false; }
  // True when compiling a pass is expensive (e.g. GPU kernel compilation and
  // tuning), so that runtimes should prefill through a few fixed shapes rather
  // than compile a pass for every prompt length.
  virtual bool PrefersFixedPrefillShapes() const { return false; }
  // True when compiled `ForwardPass` instances share a single packed/device
  // weight store so keeping `prefill_pass_` resident alongside `decode_pass_`
  // adds negligible memory overhead.
  virtual bool SharesWeightsAcrossPasses() const { return false; }
  // True when the backend supports blockwise (`block_size = 32`) `Type::kI2`
  // weights with per-block `float_zero_points` (e.g. ML Drift and YNNPACK).
  virtual bool SupportsBlockwiseInt2() const { return false; }
  // True when the backend supports `Type::kI2` and `block_size = 16` blockwise
  // weights, enabling lossless GGUF `Q2_K`, `Q3_K`, `Q5_0`, `Q5_1`, `Q6_K`,
  // `IQ4_NL`, and `IQ4_XS` unpacking without re-quantizing to `block_size = 32`
  // `Type::kI4`/`kI8` (e.g. YNNPACK and ML Drift).
  virtual bool SupportsNativeSubblockQuantization() const { return false; }
  // True when stacked 3-D MoE expert matrices (`*_exps.weight`) also support
  // unclamped native sub-block weights (`Type::kI2`, `block_size = 16`, and
  // FP32 scale/zero-point promotion). Backends whose fused MoE kernels lack
  // those paths (e.g. ML Drift) return `false` so dense projections stay
  // lossless while stacked experts fall back to `block_size = 32` `Type::kI4`
  // (`Q2_K`/`Q3_K`/`IQ4_NL`/`IQ4_XS`), paired `Type::kI8` (`Q6_K`), or
  // per-channel `Type::kI8` (`Q5_0`/`Q5_1`).
  virtual bool SupportsNativeSubblockStackedExperts() const {
    return SupportsNativeSubblockQuantization();
  }
  // Opens any persistent on-disk weight cache before graph construction so
  // `HasPreloadedWeight` can skip redundant checkpoint unpacking and load-time
  // re-quantization on warm starts.
  virtual void PreloadWeightCache() {}
  // True when `name` (or a fused projection containing it) is already backed by
  // a loaded on-disk weight cache and needs only tensor metadata (not payload
  // bytes) during graph construction.
  virtual bool HasPreloadedWeight(absl::string_view /*name*/) const {
    return false;
  }
  // Kind-tagged opaque handle for sharing preloaded read-only weight cache
  // entries (e.g. shared `lm_head.weight`) across sibling backends of the same
  // concrete type without duplicating on-disk or unified-memory weight
  // buffers. `SharePreloadedWeightsFrom` ignores stores of another kind.
  virtual SharedWeightStoreRef SharedWeightStore() const { return {}; }
  virtual void SharePreloadedWeightsFrom(SharedWeightStoreRef /*src_store*/,
                                         absl::string_view /*weight_name*/) {}
  // Resets (zeroes) the device-resident sequence state for a new sequence.
  virtual absl::Status ResetState(const ConfigT& /*config*/,
                                  int /*max_seq_len*/) {
    return absl::OkStatus();
  }
  // Copies device-resident conv/recurrent state tensors from `src_layer` to
  // `dst_layer` for every `(src_layer, dst_layer)` pair when the backend keeps
  // sequence state on device and each pair has identical tensor shapes. An
  // empty span probes whether the backend supports this fast path. Returns
  // false when the caller should fall back to a compiled graph pass.
  virtual absl::StatusOr<bool> TryCopyDeviceConvRecurrentStates(
      absl::Span<const std::pair<int, int>> /*src_to_dst_layers*/) {
    return false;
  }
  // Builds the graph for `seq_len` new tokens over `cache_len` cached ones
  // (`cache_len == 0`: prefill from the start of a sequence, no state inputs)
  // and compiles it. Weights are read from `weights` at build time. When
  // `last_token_logits_only` is true and `seq_len > 1`, the model graph may
  // slice the final hidden state to the last token position before computing
  // `final_norm` and `lm_head`.
  virtual absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const ConfigT& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only) = 0;
  // `Compile` returning the logits of every position.
  absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const ConfigT& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len) {
    return Compile(config, weights, seq_len, cache_len,
                   /*last_token_logits_only=*/false);
  }
  // Compiles a KV-only prefix pass that updates per-layer caches without
  // executing KV-shared upper layers or `lm_head`. Backends default to
  // `Compile(..., /*last_token_logits_only=*/true)`.
  virtual absl::StatusOr<std::unique_ptr<ForwardPass>> CompileKvOnlyPrefix(
      const ConfigT& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len) {
    return Compile(config, weights, seq_len, cache_len,
                   /*last_token_logits_only=*/true);
  }
  // Specification of one forward pass compiled as part of `CompileBatch()`.
  struct CompilePassSpec {
    int seq_len = 0;
    int cache_len = 0;
    bool last_token_logits_only = false;
    bool kv_only_prefix = false;
  };
  // Compiles multiple passes in one batch (used by `Warmup()`). Backends whose
  // per-pass GPU model build and shader compilation are thread-safe (e.g.
  // Metal) may prepare graphs sequentially and finalize them in parallel.
  virtual absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>>
  CompileBatch(const ConfigT& config,
               ::litert::tensor::examples::TensorMapping& weights,
               absl::Span<const CompilePassSpec> specs) {
    std::vector<std::unique_ptr<ForwardPass>> passes;
    passes.reserve(specs.size());
    for (const CompilePassSpec& spec : specs) {
      absl::StatusOr<std::unique_ptr<ForwardPass>> pass =
          spec.kv_only_prefix
              ? CompileKvOnlyPrefix(config, weights, spec.seq_len,
                                    spec.cache_len)
              : Compile(config, weights, spec.seq_len, spec.cache_len,
                        spec.last_token_logits_only);
      if (!pass.ok()) return pass.status();
      passes.push_back(std::move(*pass));
    }
    return passes;
  }
  // Number of weight-cache lookup hits and newly inserted packed/device weight
  // buffers across `Compile` calls on this backend instance.
  virtual size_t weights_cache_look_up_hits() const { return 0; }
  virtual size_t weights_cache_inserts() const { return 0; }
};

// Additive attention mask [1, 1, q_len, kv_len] for queries at positions
// kv_len - q_len .. kv_len - 1 attending causally over kv_len keys. When
// `sliding_window > 0`, keys with `query_pos - key_pos >= sliding_window` are
// also masked out (`-1e9f`).
std::vector<float> CausalMask(int q_len, int kv_len, int sliding_window = 0);

// Additive attention mask [1, 1, q_len, cache_capacity + q_len] for `q_len`
// queries starting at sequence position `start_pos` attending over a KV cache
// of `cache_capacity` slots (populated with `min(start_pos, cache_capacity)`
// tokens via `LayerStateSpec::RingBufferSlot`) followed by the `q_len` new
// tokens.
std::vector<float> CausalRingBufferMask(int start_pos, int q_len,
                                        int cache_capacity,
                                        int sliding_window = 0);

// Split-half RoPE tables [1, 1, seq_len, rotary_dim] for positions
// start_pos .. start_pos + seq_len - 1 (transformers' `rotate_half` layout),
// shared across all decoder model families (`qwen3`, `qwen3_5`, `lfm2`,
// `lfm2_moe`, and `gemma4`): both halves of a row hold the cos / sin of
// `pos * inv_freq[i]` for the `rotary_dim / 2` frequency pairs `i`. Only the
// first `int(proportion * (rotary_dim / 2))` pairs rotate, with
// `inv_freq[i] = theta^(-2i / rotary_dim)`; the remaining pairs get
// `inv_freq = 0` (cos 1, sin 0). The default `proportion` of 1 rotates every
// pair; smaller values give proportional RoPE (e.g. 0.25 on Gemma 4-style
// global layers). `proportion` is clamped to [0, 1].
void RopeTables(int start_pos, int seq_len, int rotary_dim, float theta,
                std::vector<float>& cos, std::vector<float>& sin,
                float proportion = 1.0f);

// Host-built attention masks and RoPE tables of one pass, laid out like the
// matching `ForwardInputs` spans. The local tables are empty unless the
// layout `HasLocalAttentionInputs()`.
// TODO(b/577601974): Back these tables with typed `OwningCpuBuffer` / `Buffer`
// handles matching the backend execution dtype instead of `std::vector<float>`.
struct MaskAndRopeTables {
  std::vector<float> attention_mask;
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  std::vector<float> local_attention_mask;
  std::vector<float> local_rope_cos;
  std::vector<float> local_rope_sin;

  // Points the mask and RoPE spans of `inputs` at these tables, which must
  // outlive every use of `inputs`.
  void BindTo(ForwardInputs* inputs) const;
};

// Shared helper across all decoder model families (`qwen3`, `qwen3_5`, `lfm2`,
// `lfm2_moe`, and `gemma4`) that builds the host masks and RoPE tables of a
// pass of `seq_len` tokens at positions `start_pos ..` over `cache_len` cached
// ones (matching the shapes of the `BuildDecoderForwardGraph` placeholders),
// for KV caches that hold token `p` in slot
// `LayerStateSpec::RingBufferSlot(p, capacity)`:
//   * `cache_len == 0` (prefill from the start of a sequence):
//     `CausalMask(seq_len, seq_len, window)`;
//   * `cache_len > 0`: `CausalRingBufferMask(start_pos, seq_len, capacity,
//     window)`.
// The global mask uses `capacity = layout.EffectiveMaxCacheLen(cache_len)` and
// `window = layout.UniformSlidingWindow()`. When
// `layout.HasLocalAttentionInputs()` is true (hybrid local+global attention
// models), the local mask and local RoPE tables are also populated using
// `layout.LocalMaskCacheLen(cache_len)` and `layout.local_sliding_window`.
MaskAndRopeTables MakeMaskAndRopeTables(const DecoderLayout& layout,
                                        int start_pos, int seq_len,
                                        int cache_len);
// Populates `tables` in place, reusing existing vector capacities so host
// buffer pointers remain stable across consecutive decode steps.
void FillMaskAndRopeTables(const DecoderLayout& layout, int start_pos,
                           int seq_len, int cache_len,
                           MaskAndRopeTables* tables);

// Maps `inputs` to the placeholder order of `BuildDecoderForwardGraph`
// (embedded input, mask, cos, sin, then the local mask, cos and sin when
// `layout.HasLocalAttentionInputs()`, then `per_layer_inputs` when
// `layout.HasPerLayerInputs()`, then per layer the cache or state pair when
// `cache_len > 0`), checking every span has the expected element count.
absl::StatusOr<std::vector<absl::Span<const float>>> FlattenInputs(
    const DecoderLayout& layout, int seq_len, int cache_len,
    const ForwardInputs& inputs);

// Inverse of the output order of `BuildDecoderForwardGraph` (logits, then per
// layer keys / values or conv / recurrent states).
absl::StatusOr<ForwardOutputs> UnflattenOutputs(
    const DecoderLayout& layout, std::vector<std::vector<float>> results);

// Breaks `TensorGroup::producer` links reachable from `outputs` after a
// compiled runner has lowered the graph. Preserves `TensorGroup` identity on
// `outputs` so runner handle lookups continue to work, while allowing all
// intermediate `Operation`s and fused weight buffers to be freed immediately.
void DetachCompiledGraphProducers(absl::Span<const TensorHandle> outputs);

// Placeholders and outputs of one forward graph, with the flat handle lists
// in the order `FlattenInputs` / `UnflattenOutputs` use. Every handle is named
// (ML Drift binds by name).
template <class Tag>
struct ForwardGraph {
  int seq_len = 0;
  int cache_len = 0;
  DecoderInputs<Tag> inputs;
  DecoderOutputs<Tag> outputs;
  std::vector<TensorHandle> input_handles;
  std::vector<TensorHandle> output_handles;
  // Optional in-graph KV cache writes of a decode pass (`seq_len == 1`,
  // `cache_len > 0`), for backends with device state (ML Drift OpenCL): an
  // INT32 `[1, 1, 1, 4]` placeholder named `kv_write_pos` whose first element
  // the backend sets to `ForwardInputs::start_pos`, and per layer (invalid
  // handles on the layers without them) outputs named `key_cache_write_<l>` /
  // `value_cache_write_<l>` of the shapes and types of `key_cache_<l>` /
  // `value_cache_<l>`, into which the graph writes the new token's keys /
  // values at `LayerStateSpec::RingBufferSlot(start_pos, capacity)` (rings need
  // `LayerStateSpec::ring_buffer_spare_slot`). A backend that binds them to
  // its device caches skips appending `key_<l>` / `value_<l>`; otherwise the
  // writes go to scratch tensors and change nothing. They are not part of
  // `input_handles` / `output_handles`.
  TensorHandle kv_write_pos = TensorHandle::Invalid();
  std::vector<TensorHandle> key_cache_writes;
  std::vector<TensorHandle> value_cache_writes;
};

// Options that a backend passes to `ModelTraits::BuildForwardGraph` when the
// model supports them (an overload taking `const ForwardGraphOptions&` in
// place of `bool last_token_logits_only`).
struct ForwardGraphOptions {
  // See `RuntimeBackend::Compile`.
  bool last_token_logits_only = false;
  // See `RuntimeBackend::CompileKvOnlyPrefix`.
  bool kv_only_prefix = false;
  // Decode passes: declare `ForwardGraph::kv_write_pos` and write the new
  // keys / values into the KV caches in the graph (models may ignore it).
  bool kv_cache_writes = false;
};

// Model-agnostic scaffold that declares the named symbolic input placeholders
// for `seq_len` new tokens over `cache_len` cached ones per `layout`, invokes
// the model-specific graph builder callback `build(inputs) ->
// StatusOr<DecoderOutputs>` (from `<model>_graph.h` / `<model>_forward_pass.cc`),
// and names the output handles.
//
// Each `Tensor::Set({...})` call below creates a symbolic graph input
// placeholder (`buffer == nullptr`) and appends its `TensorHandle` to
// `graph.input_handles`. Masks and RoPE tables use 4-D `{1, 1, seq_len, width}`
// shapes and logical `Type::kFP32` so both XNNPACK and ML Drift lower them
// uniformly (ML Drift maps 4-D shapes to `BHWC` GPU tensor descriptors and
// converts to FP16 on device when `use_fp16` is enabled). At execution time,
// `FlattenInputs(layout, seq_len, cache_len, inputs)` (or the backend's
// device-resident state/RoPE binder) binds the concrete per-step buffers to
// `graph.input_handles` in the exact same order.
//
// Placeholder / output names:
// `embedded_input`, `attention_mask`, `rope_cos`, `rope_sin`,
// `local_attention_mask`, `local_rope_cos`, `local_rope_sin` (when
// `layout.HasLocalAttentionInputs()`), `per_layer_inputs` (when
// `layout.HasPerLayerInputs()`), `key_cache_<l>` / `value_cache_<l>`,
// `conv_state_in_<l>` / `recurrent_state_in_<l>` (no recurrent entry for kConv
// layers, no state entries for kNone layers); `logits`, `key_<l>` /
// `value_<l>`, `conv_state_<l>` / `recurrent_state_<l>`.
template <class Tag, class BuildFn>
absl::StatusOr<ForwardGraph<Tag>> BuildDecoderForwardGraph(
    const DecoderLayout& layout, int seq_len, int cache_len, BuildFn&& build) {
  if (seq_len <= 0 || cache_len < 0) {
    return absl::InvalidArgumentError(absl::StrCat(
        "BuildDecoderForwardGraph: seq_len (", seq_len,
        ") must be positive and cache_len (", cache_len, ") non-negative"));
  }
  LRT_TENSOR_RETURN_IF_ERROR(layout.Validate());
  ForwardGraph<Tag> graph;
  graph.seq_len = seq_len;
  graph.cache_len = cache_len;
  DecoderInputs<Tag>& in = graph.inputs;
  const int mask_cache_len =
      cache_len > 0 ? layout.EffectiveMaxCacheLen(cache_len) : 0;
  in.embedded_input.Set({.name = "embedded_input",
                         .type = Type::kFP32,
                         .shape = {1, seq_len, layout.hidden_size}});
  in.attention_mask.Set({.name = "attention_mask",
                         .type = Type::kFP32,
                         .shape = {1, 1, seq_len, mask_cache_len + seq_len}});
  in.rope_cos.Set({.name = "rope_cos",
                   .type = Type::kFP32,
                   .shape = {1, 1, seq_len, layout.rotary_dim}});
  in.rope_sin.Set({.name = "rope_sin",
                   .type = Type::kFP32,
                   .shape = {1, 1, seq_len, layout.rotary_dim}});
  graph.input_handles = {in.embedded_input, in.attention_mask, in.rope_cos,
                         in.rope_sin};
  if (layout.HasLocalAttentionInputs()) {
    const int local_mask_cache_len = layout.LocalMaskCacheLen(cache_len);
    in.local_attention_mask.Set(
        {.name = "local_attention_mask",
         .type = Type::kFP32,
         .shape = {1, 1, seq_len, local_mask_cache_len + seq_len}});
    in.local_rope_cos.Set({.name = "local_rope_cos",
                           .type = Type::kFP32,
                           .shape = {1, 1, seq_len, layout.local_rotary_dim}});
    in.local_rope_sin.Set({.name = "local_rope_sin",
                           .type = Type::kFP32,
                           .shape = {1, 1, seq_len, layout.local_rotary_dim}});
    graph.input_handles.push_back(in.local_attention_mask);
    graph.input_handles.push_back(in.local_rope_cos);
    graph.input_handles.push_back(in.local_rope_sin);
  }
  if (layout.HasPerLayerInputs()) {
    in.per_layer_inputs.Set(
        {.name = "per_layer_inputs",
         .type = Type::kFP32,
         .shape = {1, seq_len, layout.TotalPerLayerInputDim()}});
    graph.input_handles.push_back(in.per_layer_inputs);
  }

  if (cache_len > 0) {
    for (int l = 0; l < layout.num_layers(); ++l) {
      const LayerStateSpec& spec = layout.layers[l];
      for (auto* list : {&in.key_caches, &in.value_caches, &in.conv_states,
                         &in.recurrent_states}) {
        list->push_back(Tensor<Tag>(TensorHandle::Invalid()));
      }
      if (spec.IsNone()) {
        continue;
      }
      if (spec.IsKvCache()) {
        const int layer_cache_len = spec.EffectiveCacheLen(cache_len);
        const std::vector<int> key_cache_shape = {
            1, spec.num_kv_heads, layer_cache_len, spec.head_dim};
        const std::vector<int> value_cache_shape = {
            1, spec.EffectiveValueNumKvHeads(), layer_cache_len, spec.head_dim};
        in.key_caches[l].Set({.name = absl::StrCat("key_cache_", l),
                              .type = Type::kFP32,
                              .shape = key_cache_shape});
        in.value_caches[l].Set({.name = absl::StrCat("value_cache_", l),
                                .type = Type::kFP32,
                                .shape = value_cache_shape});
        graph.input_handles.push_back(in.key_caches[l]);
        graph.input_handles.push_back(in.value_caches[l]);
      } else {
        std::vector<int> conv_shape = {1};
        conv_shape.insert(conv_shape.end(), spec.conv_state_shape.begin(),
                          spec.conv_state_shape.end());
        in.conv_states[l].Set({.name = absl::StrCat("conv_state_in_", l),
                               .type = Type::kFP32,
                               .shape = std::move(conv_shape)});
        graph.input_handles.push_back(in.conv_states[l]);
        if (spec.HasRecurrentState()) {
          std::vector<int> rec_shape = {1};
          rec_shape.insert(rec_shape.end(), spec.recurrent_state_shape.begin(),
                           spec.recurrent_state_shape.end());
          in.recurrent_states[l].Set(
              {.name = absl::StrCat("recurrent_state_in_", l),
               .type = Type::kFP32,
               .shape = std::move(rec_shape)});
          graph.input_handles.push_back(in.recurrent_states[l]);
        }
      }
    }
  }

  LRT_TENSOR_ASSIGN_OR_RETURN(graph.outputs, build(in));
  DecoderOutputs<Tag>& out = graph.outputs;
  const size_t num_layers = static_cast<size_t>(layout.num_layers());
  if (!out.logits.GetStatus().ok()) {
    return absl::InvalidArgumentError(
        absl::StrCat("BuildDecoderForwardGraph: invalid logits output: ",
                     out.logits.GetStatus().message()));
  }
  if (out.key_caches.size() != num_layers ||
      out.value_caches.size() != num_layers ||
      out.conv_states.size() != num_layers ||
      out.recurrent_states.size() != num_layers) {
    return absl::InvalidArgumentError(
        absl::StrCat("BuildDecoderForwardGraph: output state vector sizes (",
                     out.key_caches.size(), ", ", out.value_caches.size(), ", ",
                     out.conv_states.size(), ", ", out.recurrent_states.size(),
                     ") must all equal num_layers (", num_layers, ")"));
  }
  out.logits.SetName("logits");
  graph.output_handles = {out.logits};
  for (int l = 0; l < layout.num_layers(); ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (spec.IsNone()) {
      continue;
    }
    if (spec.IsKvCache()) {
      if (!out.key_caches[l].GetStatus().ok() ||
          !out.value_caches[l].GetStatus().ok()) {
        return absl::InvalidArgumentError(absl::StrCat(
            "BuildDecoderForwardGraph: invalid key/value output at layer ", l));
      }
      out.key_caches[l].SetName(absl::StrCat("key_", l));
      out.value_caches[l].SetName(absl::StrCat("value_", l));
      graph.output_handles.push_back(out.key_caches[l]);
      graph.output_handles.push_back(out.value_caches[l]);
    } else {
      if (!out.conv_states[l].GetStatus().ok() ||
          (spec.HasRecurrentState() &&
           !out.recurrent_states[l].GetStatus().ok())) {
        return absl::InvalidArgumentError(absl::StrCat(
            "BuildDecoderForwardGraph: invalid conv/recurrent output at layer ",
            l));
      }
      out.conv_states[l].SetName(absl::StrCat("conv_state_", l));
      graph.output_handles.push_back(out.conv_states[l]);
      if (spec.HasRecurrentState()) {
        out.recurrent_states[l].SetName(absl::StrCat("recurrent_state_", l));
        graph.output_handles.push_back(out.recurrent_states[l]);
      }
    }
  }
  return graph;
}

}  // namespace litert::tensor::models::common

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_DECODER_FORWARD_PASS_H_
