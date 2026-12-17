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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_FORWARD_PASS_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_FORWARD_PASS_H_

// Backend-neutral forward pass of the Qwen3 graph, for the runtime: binds the
// model-agnostic machinery of `models/common/decoder_forward_pass.h` to the
// Qwen3 `Config` and graph (`BuildQwen3Graph`).

#include "absl/status/statusor.h"  // from @com_google_absl
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/models/qwen3/qwen3_graph.h"

namespace litert::tensor::models::qwen3 {

using common::ForwardInputs;
using common::ForwardOutputs;
using common::ForwardPass;
using RuntimeBackend = common::RuntimeBackend<Config>;
template <class Tag>
using ForwardGraph = common::ForwardGraph<Tag>;

// Per-layer state layout of `config`: a full-attention KV cache
// (`[num_key_value_heads, cache_len, head_dim]`) in every layer.
common::DecoderLayout DecoderLayoutOf(const Config& config);

// Declares the named placeholders for `seq_len` new tokens over `cache_len`
// cached ones, builds the Qwen3 graph on them and names the outputs.
template <class Tag>
absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
    const Config& config, ::litert::tensor::examples::TensorMapping& weights,
    int seq_len, int cache_len, bool last_token_logits_only = false) {
  return common::BuildDecoderForwardGraph<Tag>(
      DecoderLayoutOf(config), seq_len, cache_len,
      [&](const Qwen3Inputs<Tag>& in) {
        return BuildQwen3Graph(in, weights, config, last_token_logits_only);
      });
}

// `ModelTraits` binding for the generic backends in `models/common/`.
struct Qwen3ModelTraits {
  using Config = qwen3::Config;
  static common::DecoderLayout Layout(const Config& config) {
    return DecoderLayoutOf(config);
  }
  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& config, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len, bool last_token_logits_only = false) {
    return qwen3::BuildForwardGraph<Tag>(config, weights, seq_len, cache_len,
                                         last_token_logits_only);
  }
};

}  // namespace litert::tensor::models::qwen3

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_QWEN3_QWEN3_FORWARD_PASS_H_
