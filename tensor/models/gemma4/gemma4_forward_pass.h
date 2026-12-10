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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_FORWARD_PASS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_FORWARD_PASS_H_

// Backend-neutral forward pass of the Gemma 4 graph, binding
// `models/common/decoder_forward_pass.h` to `gemma4::Config` and
// `BuildGemma4Graph`.

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::gemma4 {

using common::ForwardInputs;
using common::ForwardOutputs;
using common::ForwardPass;
using RuntimeBackend = common::RuntimeBackend<Config>;
template <class Tag>
using ForwardGraph = common::ForwardGraph<Tag>;

// Per-layer state and dual-RoPE/mask/PLE layout of `config`:
//   - non-shared layers (`l < FirstKvSharedLayerIdx()`) own a KV cache with
//     `LayerNumKvHeads(l)`, `LayerHeadDim(l)`, and `LayerSlidingWindow(l)`;
//   - KV-shared layers (`l >= FirstKvSharedLayerIdx()`) have
//     `LayerStateSpec::None()`.
common::DecoderLayout DecoderLayoutOf(const Config& config);

template <class Tag>
absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
    const Config& config, ::litert::tensor::examples::TensorMapping& weights,
    int seq_len, int cache_len, const common::ForwardGraphOptions& options) {
  const bool kv_cache_writes =
      common::kHasMlDriftMixin<Tag> && options.kv_cache_writes &&
      !options.kv_only_prefix && seq_len == 1 && cache_len > 0;
  Gemma4GraphKvWrites<Tag> kv_writes;
  LRT_TENSOR_ASSIGN_OR_RETURN(
      ForwardGraph<Tag> graph,
      common::BuildDecoderForwardGraph<Tag>(
          DecoderLayoutOf(config), seq_len, cache_len,
          [&](const Gemma4Inputs<Tag>& in) {
            if (kv_cache_writes) {
              kv_writes.pos.Set({.name = "kv_write_pos",
                                 .type = Type::kI32,
                                 .shape = {1, 1, 1, 4}});
            }
            return BuildGemma4Graph(
                in, weights, config, options.last_token_logits_only,
                options.kv_only_prefix, kv_cache_writes ? &kv_writes : nullptr);
          }));
  if (kv_cache_writes) {
    const int num_layers = static_cast<int>(kv_writes.key_caches.size());
    graph.key_cache_writes.assign(num_layers, TensorHandle::Invalid());
    graph.value_cache_writes.assign(num_layers, TensorHandle::Invalid());
    bool any_kv_write = false;
    for (int l = 0; l < num_layers; ++l) {
      if (!kv_writes.key_caches[l].GetStatus().ok() ||
          !kv_writes.value_caches[l].GetStatus().ok()) {
        continue;
      }
      kv_writes.key_caches[l].SetName(absl::StrCat("key_cache_write_", l));
      kv_writes.value_caches[l].SetName(absl::StrCat("value_cache_write_", l));
      graph.key_cache_writes[l] = kv_writes.key_caches[l];
      graph.value_cache_writes[l] = kv_writes.value_caches[l];
      any_kv_write = true;
    }
    // Layers that `common::GqaAttention` lowers without the fused path (e.g.
    // unsupported head / rotary dims) don't consume `kv_write_pos`: only
    // declare it when some layer writes its KV cache in the graph.
    if (any_kv_write) graph.kv_write_pos = kv_writes.pos;
  }
  return graph;
}

template <class Tag>
absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
    const Config& config, ::litert::tensor::examples::TensorMapping& weights,
    int seq_len, int cache_len, bool last_token_logits_only = false,
    bool kv_only_prefix = false) {
  return BuildForwardGraph<Tag>(
      config, weights, seq_len, cache_len,
      common::ForwardGraphOptions{
          .last_token_logits_only = last_token_logits_only,
          .kv_only_prefix = kv_only_prefix});
}

struct Gemma4ModelTraits {
  using Config = gemma4::Config;
  static common::DecoderLayout Layout(const Config& config) {
    return DecoderLayoutOf(config);
  }
  static bool SupportsKvOnlyPrefix(const Config& config) {
    return config.num_kv_shared_layers > 0 &&
           config.FirstKvSharedLayerIdx() > 0;
  }
  // `BuildGemma4Graph(..., last_token_logits_only=true)` slices `hidden` to
  // the last token before the first KV-shared layer, so bucketed append passes
  // already skip `seq_len - 1` tokens in KV-shared layers without splitting
  // exact-bucket prompts at `num_tokens - 1`.
  static bool EarlySlicesKvSharedLogits(const Config& config) {
    return config.num_kv_shared_layers > 0 &&
           config.FirstKvSharedLayerIdx() > 0;
  }
  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, const common::ForwardGraphOptions& options) {
    return gemma4::BuildForwardGraph<Tag>(config, weights, seq_len, cache_len,
                                          options);
  }
  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only = false,
      bool kv_only_prefix = false) {
    return gemma4::BuildForwardGraph<Tag>(config, weights, seq_len, cache_len,
                                          last_token_logits_only,
                                          kv_only_prefix);
  }
};

}  // namespace litert::tensor::models::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_GEMMA4_FORWARD_PASS_H_
