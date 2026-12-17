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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_FORWARD_PASS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_FORWARD_PASS_H_

// Backend-neutral forward pass of the Qwen3.5 graph, for the runtime.
//
// The model-agnostic machinery (per-layer state layout, `ForwardPass` /
// `RuntimeBackend`, host <-> graph I/O mapping, masks and RoPE tables) lives in
// `models/common/decoder_forward_pass.h`; this header binds it to the Qwen3.5
// `Config` and graph (`BuildQwen3_5Graph`) and keeps the Qwen3.5-namespaced
// names used throughout `models/qwen3_5/`.

#include <memory>
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/models/qwen3_5/qwen3_5_graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3_5 {

using common::CausalMask;
using common::ForwardInputs;
using common::ForwardOutputs;
using common::ForwardPass;
using common::RopeTables;
using RuntimeBackend = common::RuntimeBackend<Config>;
template <class Tag>
using ForwardGraph = common::ForwardGraph<Tag>;

// Per-layer state layout of `config`: a KV cache for every full_attention
// layer, a conv + recurrent state pair for every linear_attention layer.
common::DecoderLayout DecoderLayoutOf(const Config& config);

// Maps `inputs` to the placeholder order of `BuildForwardGraph` (embedded
// input, mask, cos, sin, then per layer the cache or state pair when
// `cache_len > 0`), checking every span has the expected element count.
//
// Convenience wrapper for tests; per-step backend `Run()` methods should cache
// `DecoderLayoutOf(config)` at `Compile()` and call `common::FlattenInputs`
// directly to avoid rebuilding `DecoderLayout` on every step.
inline absl::StatusOr<std::vector<absl::Span<const float>>> FlattenInputs(
    const Config& config, int seq_len, int cache_len,
    const ForwardInputs& inputs) {
  return common::FlattenInputs(DecoderLayoutOf(config), seq_len, cache_len,
                               inputs);
}

// Inverse of the output order of `BuildForwardGraph` (logits, then per layer
// keys / values or conv / recurrent states). Convenience wrapper for tests;
// per-step backend `Run()` methods should cache `DecoderLayoutOf(config)` at
// `Compile()` and call `common::UnflattenOutputs` directly.
inline absl::StatusOr<ForwardOutputs> UnflattenOutputs(
    const Config& config, std::vector<std::vector<float>> results) {
  return common::UnflattenOutputs(DecoderLayoutOf(config), std::move(results));
}

// Declares the named placeholders for `seq_len` new tokens over `cache_len`
// cached ones, builds the Qwen3.5 graph on them and names the outputs.
template <class Tag>
absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
    const Config& config, ::litert::tensor::examples::TensorMapping& weights,
    int seq_len, int cache_len, bool last_token_logits_only = false) {
  return common::BuildDecoderForwardGraph<Tag>(
      DecoderLayoutOf(config), seq_len, cache_len,
      [&](const Qwen3_5Inputs<Tag>& in) {
        return BuildQwen3_5Graph(in, weights, config, last_token_logits_only);
      });
}

// `ModelTraits` binding for the generic backends in `models/common/`.
struct Qwen3_5ModelTraits {
  using Config = qwen3_5::Config;
  static common::DecoderLayout Layout(const Config& config) {
    return DecoderLayoutOf(config);
  }
  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only = false) {
    return qwen3_5::BuildForwardGraph<Tag>(config, weights, seq_len, cache_len,
                                           last_token_logits_only);
  }
};

}  // namespace litert::tensor::models::qwen3_5

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_5_QWEN3_5_FORWARD_PASS_H_
