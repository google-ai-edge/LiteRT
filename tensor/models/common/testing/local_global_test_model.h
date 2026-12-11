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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_LOCAL_GLOBAL_TEST_MODEL_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_LOCAL_GLOBAL_TEST_MODEL_H_

// A tiny synthetic decoder that mixes local sliding-window and global
// attention layers (Gemma 3/4-style) through the local attention inputs of
// `DecoderLayout`, built only from `models/common` blocks.
// `LocalGlobalTestTraits` is a complete `TextDecoderRuntime` traits type
// (synthetic weights only, no checkpoint or tokenizer) for backend-independent
// tests. The layers are:
//   * 0: local KV producer: sliding-window KV cache, local mask and RoPE
//     tables, Q/K RMSNorm, no value RMSNorm (ML Drift takes the fused
//     attention path here), Swish `Mlp`;
//   * 1: global KV producer: full KV cache, wider heads, proportional RoPE,
//     Q/K RMSNorm, scaled value RMSNorm, SwiGLU `GatedMlp`;
//   * 2: local KV-sharing layer (`LayerStateSpec::None()`) attending over
//     layer 0's keys / values, GELU `Mlp`;
//   * 3: global KV-sharing layer attending over layer 1's keys / values,
//     Swish `Mlp`;
//   * 4: local KV producer with a scale-free value RMSNorm (Gemma 4-style),
//     Swish `Mlp`.
// The logits use the embedding table as a tied head.

#include <cmath>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/datatypes.h"
#include "tensor/examples/ops/transformer/transformer_ops.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/transformer_blocks.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common::testing {

struct LocalGlobalTestConfig {
  static constexpr int kNumLayers = 5;
  // The local KV producer with a scale-free value RMSNorm.
  static constexpr int kScaleFreeValueNormLayer = 4;

  int vocab_size = 16;
  int hidden_size = 8;
  int intermediate_size = 16;
  int num_heads = 2;
  int num_kv_heads = 1;
  // Head size of the local layers (and size of the local RoPE tables).
  int head_dim = 4;
  // Head size of the global layers (and size of the global RoPE tables).
  int global_head_dim = 8;
  // Local layers attend to themselves and `sliding_window - 1` earlier tokens.
  int sliding_window = 3;
  float local_rope_theta = 10000.0f;
  float global_rope_theta = 1000000.0f;
  // Fraction of the global RoPE frequency pairs that rotate.
  float global_rope_proportion = 0.5f;
  float norm_eps = 1e-6f;

  // Even layers are local, odd layers global.
  static bool IsLocalLayer(int layer) { return layer % 2 == 0; }
  // The layer whose keys / values `layer` attends over: itself for the KV
  // producers (layers 0, 1 and 4), the first producer of its type for the
  // others.
  static int KvSourceLayer(int layer) {
    return layer == kScaleFreeValueNormLayer ? layer : layer % 2;
  }
  int HeadDim(int layer) const {
    return IsLocalLayer(layer) ? head_dim : global_head_dim;
  }
};

// Graph-convention name of the weight `name` of `layer`.
inline std::string LocalGlobalTestWeightName(int layer,
                                             absl::string_view name) {
  return absl::StrCat("layers.", layer, ".", name);
}

// Builds the model body on the placeholders of `BuildDecoderForwardGraph`.
template <class Tag>
absl::StatusOr<DecoderOutputs<Tag>> BuildLocalGlobalTestGraph(
    const DecoderInputs<Tag>& in,
    ::litert::tensor::examples::TensorMapping& weights,
    const LocalGlobalTestConfig& c) {
  constexpr int kNumLayers = LocalGlobalTestConfig::kNumLayers;
  const auto get = [&](int layer, absl::string_view name) {
    return weights.Get(LocalGlobalTestWeightName(layer, name));
  };
  const Tensor<Tag> eps({.name = "local_global_test_norm_eps",
                         .type = Type::kFP32,
                         .shape = {1},
                         .buffer = c.norm_eps});
  const Tensor<Tag> no_tensor = TensorHandle::Invalid();
  DecoderOutputs<Tag> out;
  out.key_caches.resize(kNumLayers, no_tensor);
  out.value_caches.resize(kNumLayers, no_tensor);
  out.conv_states.resize(kNumLayers, no_tensor);
  out.recurrent_states.resize(kNumLayers, no_tensor);

  std::vector<GqaAttentionOutput<Tag>> attention(kNumLayers);
  Tensor<Tag> x = in.embedded_input;
  for (int l = 0; l < kNumLayers; ++l) {
    const bool local = LocalGlobalTestConfig::IsLocalLayer(l);
    const int source = LocalGlobalTestConfig::KvSourceLayer(l);
    GqaAttentionWeights<Tag> w;
    LRT_TENSOR_ASSIGN_OR_RETURN(w.q_proj, get(l, "q_proj"));
    LRT_TENSOR_ASSIGN_OR_RETURN(w.o_proj, get(l, "o_proj"));
    LRT_TENSOR_ASSIGN_OR_RETURN(w.q_norm, get(l, "q_norm"));
    Tensor<Tag> key_cache = no_tensor;
    Tensor<Tag> value_cache = no_tensor;
    Tensor<Tag> shared_key = no_tensor;
    Tensor<Tag> shared_value = no_tensor;
    if (source == l) {
      LRT_TENSOR_ASSIGN_OR_RETURN(w.k_proj, get(l, "k_proj"));
      LRT_TENSOR_ASSIGN_OR_RETURN(w.v_proj, get(l, "v_proj"));
      LRT_TENSOR_ASSIGN_OR_RETURN(w.k_norm, get(l, "k_norm"));
      if (!local) {
        LRT_TENSOR_ASSIGN_OR_RETURN(w.v_norm, get(l, "v_norm"));
      }
      if (!in.key_caches.empty()) {
        key_cache = in.key_caches[l];
        value_cache = in.value_caches[l];
      }
    } else {
      shared_key = attention[source].key_all;
      shared_value = attention[source].value_all;
    }
    LRT_TENSOR_ASSIGN_OR_RETURN(
        attention[l],
        GqaAttention(x, local ? in.local_attention_mask : in.attention_mask,
                     local ? in.local_rope_cos : in.rope_cos,
                     local ? in.local_rope_sin : in.rope_sin, key_cache,
                     value_cache,
                     GqaAttentionConfig{.num_attention_heads = c.num_heads,
                                        .num_key_value_heads = c.num_kv_heads,
                                        .head_dim = c.HeadDim(l),
                                        // Off on local layer 0 so that ML
                                        // Drift takes the fused path there and
                                        // layer 2 shares the fused producer's
                                        // KV (`key_all` / `value_all`); local
                                        // layer 4 has no `v_norm` weight, so
                                        // its value RMSNorm is scale-free.
                                        .value_rms_norm = l != 0},
                     w, eps, shared_key, shared_value));
    x = Add(x, attention[l].output);

    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> up, get(l, "up_proj"));
    LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> down, get(l, "down_proj"));
    if (l == 1) {
      LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> gate, get(l, "gate_proj"));
      x = Add(x, GatedMlp(x, gate, up, down, FFNActivation::kSwish));
    } else {
      x = Add(x, Mlp(x, up, down,
                     l == 2 ? FFNActivation::kGeluApproximate
                            : FFNActivation::kSwish));
    }
    if (source == l) {
      out.key_caches[l] = attention[l].key;
      out.value_caches[l] = attention[l].value;
    }
  }
  LRT_TENSOR_ASSIGN_OR_RETURN(Tensor<Tag> embed, weights.Get("embed"));
  out.logits = FullyConnected(x, embed);
  return out;
}

struct LocalGlobalTestTraits {
  using Config = LocalGlobalTestConfig;
  static constexpr absl::string_view kName = "LocalGlobalTestModel";

  // Every weight but the norm scales is a `FullyConnected` projection.
  static bool IsLinearWeight(absl::string_view name) {
    return !absl::EndsWith(name, "_norm");
  }

  static absl::StatusOr<Config> ParseConfig(absl::string_view /*json*/) {
    return absl::UnimplementedError(
        "LocalGlobalTestModel has no config.json; use CreateSynthetic");
  }
  static absl::Status ValidateConfig(const Config& /*config*/) {
    return absl::OkStatus();
  }

  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout;
    layout.hidden_size = c.hidden_size;
    layout.vocab_size = c.vocab_size;
    layout.rotary_dim = c.global_head_dim;
    layout.rope_theta = c.global_rope_theta;
    layout.rope_proportion = c.global_rope_proportion;
    layout.local_rotary_dim = c.head_dim;
    layout.local_rope_theta = c.local_rope_theta;
    layout.local_sliding_window = c.sliding_window;
    layout.layers = {
        LayerStateSpec::KvCache(c.num_kv_heads, c.head_dim, c.sliding_window),
        LayerStateSpec::KvCache(c.num_kv_heads, c.global_head_dim),
        LayerStateSpec::None(),
        LayerStateSpec::None(),
        LayerStateSpec::KvCache(c.num_kv_heads, c.head_dim, c.sliding_window),
    };
    return layout;
  }

  template <class Tag>
  static absl::StatusOr<ForwardGraph<Tag>> BuildForwardGraph(
      const Config& c, ::litert::tensor::examples::TensorMapping& weights,
      int seq_len, int cache_len) {
    return BuildDecoderForwardGraph<Tag>(
        Layout(c), seq_len, cache_len, [&](const DecoderInputs<Tag>& in) {
          return BuildLocalGlobalTestGraph(in, weights, c);
        });
  }

  static WeightMap DeclareWeights(const Config& c) {
    // Projections scaled by 1 / sqrt(fan_in) and norm scales around 1 keep the
    // synthetic logits O(1).
    const auto projection_scale = [](int fan_in) {
      return 1.0f / std::sqrt(static_cast<float>(fan_in));
    };
    constexpr float kNormScale = 0.25f;
    constexpr float kNormOffset = 1.0f;
    WeightMap map;
    map.Add("embed", {c.vocab_size, c.hidden_size});
    for (int l = 0; l < Config::kNumLayers; ++l) {
      const auto name = [l](absl::string_view weight) {
        return LocalGlobalTestWeightName(l, weight);
      };
      const int head_dim = c.HeadDim(l);
      const int q_dim = c.num_heads * head_dim;
      const int kv_dim = c.num_kv_heads * head_dim;
      map.Add(name("q_proj"), {q_dim, c.hidden_size},
              projection_scale(c.hidden_size));
      map.Add(name("o_proj"), {c.hidden_size, q_dim}, projection_scale(q_dim));
      map.Add(name("q_norm"), {head_dim}, kNormScale, kNormOffset);
      if (Config::KvSourceLayer(l) == l) {
        map.Add(name("k_proj"), {kv_dim, c.hidden_size},
                projection_scale(c.hidden_size));
        map.Add(name("v_proj"), {kv_dim, c.hidden_size},
                projection_scale(c.hidden_size));
        map.Add(name("k_norm"), {head_dim}, kNormScale, kNormOffset);
        if (!Config::IsLocalLayer(l)) {
          map.Add(name("v_norm"), {head_dim}, kNormScale, kNormOffset);
        }
      }
      if (l == 1) {
        map.Add(name("gate_proj"), {c.intermediate_size, c.hidden_size},
                projection_scale(c.hidden_size));
      }
      map.Add(name("up_proj"), {c.intermediate_size, c.hidden_size},
              projection_scale(c.hidden_size));
      map.Add(name("down_proj"), {c.hidden_size, c.intermediate_size},
              projection_scale(c.intermediate_size));
    }
    return map;
  }

  static absl::string_view EmbeddingTensorName() { return "embed"; }
  static bool HasTiedLmHead(const Config& /*config*/) { return true; }
  static absl::flat_hash_map<std::string, std::string> CheckpointNameMapping(
      absl::Span<const std::string> names) {
    absl::flat_hash_map<std::string, std::string> mapping;
    for (const std::string& name : names) mapping[name] = name;
    return mapping;
  }
  static absl::flat_hash_map<std::string, std::string> GgufNameMapping(
      absl::Span<const std::string> names) {
    return CheckpointNameMapping(names);
  }
  static void RegisterCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& mapping,
      WeightQuantization scheme) {
    if (scheme != WeightQuantization::kNone) {
      mapping.Register<LinearWeightQuantizationHooks>(scheme, &IsLinearWeight);
    }
  }
  static void RegisterGgufCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& /*mapping*/,
      const Config& /*config*/) {}
  static std::string FormatUserTurn(absl::string_view message) {
    return std::string(message);
  }
  static bool IsEndOfTurn(int /*token*/) { return false; }
};

}  // namespace litert::tensor::models::common::testing

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_COMMON_TESTING_LOCAL_GLOBAL_TEST_MODEL_H_
