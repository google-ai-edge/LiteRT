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

#include "tensor/models/gemma4/gemma4_tflite.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/graph.h"
#include "tensor/models/common/tflite_weight_source.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/gemma4/gemma4_config.h"
#include "tensor/models/gemma4/gemma4_weights.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::gemma4 {
namespace {

using common::SignatureLookupMode;
using common::TfliteConsumerInfo;
using common::TfliteModelRole;
using common::TfliteSubgraphInfo;
using common::TfliteTensorMeta;
using common::TfliteTensorRef;
using common::TfliteWeightMapping;
using common::TfliteWeightSource;
using common::TfliteWeightSpec;

// Extracts an integer `<N>` from a standalone `layer_<N>` token in `text`.
std::optional<int> ExtractLayerIndex(absl::string_view text) {
  constexpr absl::string_view kPrefix = "layer_";
  size_t pos = 0;
  std::optional<int> found;
  while ((pos = text.find(kPrefix, pos)) != absl::string_view::npos) {
    const bool left_ok = pos == 0 || (!absl::ascii_isalnum(text[pos - 1]) &&
                                      text[pos - 1] != '_');
    const size_t digits_start = pos + kPrefix.size();
    size_t digits_end = digits_start;
    while (digits_end < text.size() && absl::ascii_isdigit(text[digits_end])) {
      ++digits_end;
    }
    const bool right_ok =
        digits_end > digits_start &&
        (digits_end == text.size() || !absl::ascii_isalnum(text[digits_end]));
    if (left_ok && right_ok) {
      int layer = -1;
      if (absl::SimpleAtoi(text.substr(digits_start, digits_end - digits_start),
                           &layer) &&
          layer >= 0) {
        if (found.has_value() && *found != layer) {
          return std::nullopt;
        }
        found = layer;
      }
    }
    pos += kPrefix.size();
  }
  return found;
}

std::optional<int> ExtractConsumerLayerIndex(const TfliteTensorMeta& meta,
                                             const TfliteConsumerInfo& c) {
  if (!c.output_names.empty()) {
    if (auto l = ExtractLayerIndex(c.output_names[0]); l.has_value()) {
      return l;
    }
  }
  return ExtractLayerIndex(meta.name);
}

bool IsIntegerMaskOrIndexType(Type type) {
  return type == Type::kI32 || type == Type::kI64 || type == Type::kBOOL;
}

bool IsFiniteFloatClose(float a, float b, float tol = 1e-4f) {
  return std::isfinite(a) && std::abs(a - b) <= tol;
}

struct PleTablesInfo {
  std::vector<TfliteTensorRef> refs;
  int vocab_size = 0;
  int ple_dim = 0;
};

absl::StatusOr<PleTablesInfo> CollectPleTables(
    const TfliteWeightSource& source) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int sg,
      source.FindSignatureSubgraph(TfliteModelRole::kPerLayerEmbedder,
                                   "per_layer_embedder",
                                   SignatureLookupMode::kAllowFallback));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const TfliteSubgraphInfo info,
      source.InspectSubgraph(TfliteModelRole::kPerLayerEmbedder, sg));

  std::vector<std::pair<int, TfliteTensorRef>> ordered_tables;
  std::optional<int> vocab_size;
  std::optional<int> ple_dim;
  for (const TfliteTensorMeta& meta : info.tensors) {
    if (!meta.has_data || IsIntegerMaskOrIndexType(meta.type)) {
      continue;
    }
    bool is_table = false;
    int op_order = -1;
    for (const TfliteConsumerInfo& c : meta.consumers) {
      if (c.op_name == "EMBEDDING_LOOKUP" && c.input_slot == 1) {
        if (is_table) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Ambiguous multiple EMBEDDING_LOOKUP consumers on PLE tensor '",
              meta.name, "'"));
        }
        is_table = true;
        op_order = c.op_index;
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Unexpected consumer '", c.op_name,
                         "' on PLE tensor '", meta.name, "'"));
      }
    }
    if (!is_table) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unmapped non-integer constant tensor '", meta.name,
                       "' in per_layer_embedder"));
    }
    if (meta.shape.size() != 2) {
      return absl::InvalidArgumentError("PLE table must be 2-D");
    }
    if (!vocab_size.has_value()) {
      vocab_size = meta.shape[0];
      ple_dim = meta.shape[1];
    } else if (meta.shape[0] != *vocab_size || meta.shape[1] != *ple_dim) {
      return absl::InvalidArgumentError(absl::StrCat(
          "PLE table '", meta.name, "' shape [", meta.shape[0], ", ",
          meta.shape[1], "] mismatches expected [", *vocab_size, ", ", *ple_dim,
          "]"));
    }
    ordered_tables.emplace_back(op_order, meta.ref);
  }
  if (ordered_tables.empty() || !vocab_size.has_value() ||
      !ple_dim.has_value()) {
    return absl::NotFoundError(
        "per_layer_embedder has no EMBEDDING_LOOKUP weight tables");
  }
  std::sort(ordered_tables.begin(), ordered_tables.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  PleTablesInfo out;
  out.vocab_size = *vocab_size;
  out.ple_dim = *ple_dim;
  out.refs.reserve(ordered_tables.size());
  for (const auto& [unused_op, ref] : ordered_tables) {
    out.refs.push_back(ref);
  }
  return out;
}

absl::StatusOr<TfliteTensorRef> FindSingleEmbedderTable(
    const TfliteWeightSource& source) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int sg,
      source.FindSignatureSubgraph(TfliteModelRole::kEmbedder, "embedder",
                                   SignatureLookupMode::kAllowFallback));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const TfliteSubgraphInfo info,
      source.InspectSubgraph(TfliteModelRole::kEmbedder, sg));

  std::optional<TfliteTensorRef> found;
  std::optional<int> hidden_size;
  std::optional<float> embed_scale;
  for (const TfliteTensorMeta& meta : info.tensors) {
    if (!meta.has_data || IsIntegerMaskOrIndexType(meta.type)) {
      continue;
    }
    bool is_lookup = false;
    bool is_embed_scale = false;
    for (const TfliteConsumerInfo& c : meta.consumers) {
      if (c.op_name == "EMBEDDING_LOOKUP" && c.input_slot == 1) {
        is_lookup = true;
      } else if (c.op_name == "MUL" && c.input_slot == 1 &&
                 absl::StrContains(meta.name, "lookup_embedding_table/mul")) {
        is_embed_scale = true;
      }
    }
    if (is_lookup) {
      if (found.has_value() || meta.shape.size() != 2) {
        return absl::InvalidArgumentError(
            "Ambiguous or invalid EMBEDDING_LOOKUP table in embedder");
      }
      found = meta.ref;
      hidden_size = meta.shape[1];
      continue;
    }
    if (is_embed_scale) {
      LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> vals,
                                  source.ReadTensorAsFloatVector(meta.ref));
      if (vals.size() != 1) {
        return absl::InvalidArgumentError(
            "Unexpected embedder MUL vector size");
      }
      embed_scale = vals[0];
      continue;
    }
    return absl::InvalidArgumentError(absl::StrCat(
        "Unmapped non-integer constant tensor '", meta.name, "' in embedder"));
  }
  if (!found.has_value() || !hidden_size.has_value()) {
    return absl::NotFoundError(
        "embedder subgraph has no EMBEDDING_LOOKUP table");
  }
  // Verify the embed_scale scalar equals sqrt(hidden_size) when present.
  if (embed_scale.has_value()) {
    const float expected_scale = std::sqrt(static_cast<float>(*hidden_size));
    if (!IsFiniteFloatClose(*embed_scale, expected_scale, 1e-2f)) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Unexpected embedder scale ", *embed_scale, " (expected sqrt(",
          *hidden_size, ")=", expected_scale, ")"));
    }
  }
  return *found;
}

absl::Status InsertMappedWeight(TfliteWeightMapping& mapping,
                                absl::string_view graph_name,
                                const TfliteTensorRef& ref,
                                std::optional<Shape> reshape = std::nullopt) {
  const std::string key(graph_name);
  auto [it, inserted] = mapping.graph_to_tflite.try_emplace(
      key, TfliteWeightSpec{.single = ref, .reshape = std::move(reshape)});
  if (!inserted) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Duplicate TFLite mapping for Gemma 4 weight '", graph_name, "'"));
  }
  return absl::OkStatus();
}

std::optional<StaticClampRange> ExtractFcInputStaticRange(
    const TfliteSubgraphInfo& info, const TfliteConsumerInfo& c) {
  if (c.input_tensor_indices.empty()) return std::nullopt;
  const int act_idx = c.input_tensor_indices[0];
  if (act_idx < 0 || act_idx >= static_cast<int>(info.tensors.size())) {
    return std::nullopt;
  }
  const std::optional<common::TfliteStaticRange>& sr =
      info.tensors[act_idx].static_range;
  if (!sr.has_value()) return std::nullopt;
  return StaticClampRange{sr->min, sr->max};
}

absl::Status AssignSharedStaticRange(std::optional<StaticClampRange>& slot,
                                     std::optional<StaticClampRange> cand,
                                     absl::string_view label) {
  if (!cand.has_value()) return absl::OkStatus();
  if (!slot.has_value()) {
    slot = cand;
    return absl::OkStatus();
  }
  if (std::abs(slot->min - cand->min) > 1e-6f ||
      std::abs(slot->max - cand->max) > 1e-6f) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Mismatched static activation clamp range for ", label, ": [",
        slot->min, ", ", slot->max, "] vs [", cand->min, ", ", cand->max, "]"));
  }
  return absl::OkStatus();
}

absl::StatusOr<Config> InferGemma4ConfigFromSubgraph(
    const TfliteWeightSource& source, const TfliteSubgraphInfo& info,
    const PleTablesInfo* ple_info) {
  int max_layer = -1;
  std::optional<int> vocab_size;
  std::optional<int> hidden_size;
  std::optional<int> ple_proj_rows;
  std::optional<StaticClampRange> ple_model_proj_in_clamp;
  std::optional<float> softcap;

  struct LayerDims {
    int q_out = -1;
    int k_out = -1;
    int v_out = -1;
    int o_in = -1;
    int ffn_out = -1;
    std::optional<int> rope_len;
    std::optional<int> rope_nz;
    std::optional<float> rope_second_val;
    LayerActivationClamps clamps;
  };
  std::map<int, LayerDims> layers;

  for (const TfliteTensorMeta& meta : info.tensors) {
    if (!meta.has_data || IsIntegerMaskOrIndexType(meta.type)) {
      continue;
    }
    for (const TfliteConsumerInfo& c : meta.consumers) {
      const std::optional<int> layer = ExtractConsumerLayerIndex(meta, c);
      if (layer.has_value()) {
        max_layer = std::max(max_layer, *layer);
      }
      if (c.op_name == "FULLY_CONNECTED" && c.input_slot == 1) {
        if (meta.shape.size() != 2) {
          return absl::InvalidArgumentError(
              absl::StrCat("Expected 2-D FC weight for '", meta.name, "'"));
        }
        const int out_dim = meta.shape[0];
        const int in_dim = meta.shape[1];
        if (!layer.has_value()) {
          if (absl::StrContains(meta.name, "embedder.decode")) {
            vocab_size = out_dim;
            hidden_size = in_dim;
          } else if (absl::StrContains(meta.name,
                                       "per_layer_model_projection")) {
            ple_proj_rows = out_dim;
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                ple_model_proj_in_clamp, ExtractFcInputStaticRange(info, c),
                "per_layer_model_projection"));
          }
        } else {
          LayerDims& d = layers[*layer];
          const std::optional<StaticClampRange> in_clamp =
              ExtractFcInputStaticRange(info, c);
          if (absl::StrContains(meta.name, "/q_einsum/")) {
            d.q_out = out_dim;
            if (!hidden_size.has_value()) hidden_size = in_dim;
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.qkv_input, in_clamp,
                absl::StrCat("layer_", *layer, ".qkv_input")));
          } else if (absl::StrContains(meta.name, "/k_einsum/")) {
            d.k_out = out_dim;
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.qkv_input, in_clamp,
                absl::StrCat("layer_", *layer, ".qkv_input")));
          } else if (absl::StrContains(meta.name, "/v_einsum/")) {
            d.v_out = out_dim;
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.qkv_input, in_clamp,
                absl::StrCat("layer_", *layer, ".qkv_input")));
          } else if (absl::StrContains(meta.name, "/attn_vec_einsum/")) {
            d.o_in = in_dim;
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.o_input, in_clamp,
                absl::StrCat("layer_", *layer, ".o_input")));
          } else if (absl::StrContains(meta.name, "/mlp/gating_einsum1/")) {
            d.ffn_out = out_dim;
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.mlp_gate_up_input, in_clamp,
                absl::StrCat("layer_", *layer, ".mlp_gate_up_input")));
          } else if (absl::StrContains(meta.name, "/mlp/gating_einsum2/")) {
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.mlp_gate_up_input, in_clamp,
                absl::StrCat("layer_", *layer, ".mlp_gate_up_input")));
          } else if (absl::StrContains(meta.name, "/mlp/linear/")) {
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.mlp_down_input, in_clamp,
                absl::StrCat("layer_", *layer, ".mlp_down_input")));
          } else if (absl::StrContains(meta.name,
                                       "/per_layer_embedding_gate/")) {
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.ple_gate_input, in_clamp,
                absl::StrCat("layer_", *layer, ".ple_gate_input")));
          } else if (absl::StrContains(meta.name,
                                       "/per_layer_embedding_projection/")) {
            LRT_TENSOR_RETURN_IF_ERROR(AssignSharedStaticRange(
                d.clamps.ple_proj_input, in_clamp,
                absl::StrCat("layer_", *layer, ".ple_proj_input")));
          }
        }
      } else if (c.op_name == "MUL" && c.input_slot == 1) {
        if (absl::StrContains(meta.name, "_post_process_decoding/div1")) {
          LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> vals,
                                      source.ReadTensorAsFloatVector(meta.ref));
          if (vals.size() == 1) {
            softcap = vals[0];
          }
        } else if (absl::StrContains(meta.name, "maybe_rope/div;") &&
                   layer.has_value()) {
          LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> vals,
                                      source.ReadTensorAsFloatVector(meta.ref));
          if (vals.empty()) {
            return absl::InvalidArgumentError(
                absl::StrCat("Empty RoPE constant '", meta.name, "'"));
          }
          int nz = 0;
          for (float v : vals) {
            if (std::abs(v) > 1e-12f) ++nz;
          }
          LayerDims& d = layers[*layer];
          d.rope_len = static_cast<int>(vals.size());
          d.rope_nz = nz;
          if (vals.size() >= 2 && std::abs(vals[1]) > 1e-12f) {
            d.rope_second_val = vals[1];
          }
        }
      }
    }
  }

  if (max_layer < 0 || !vocab_size.has_value() || !hidden_size.has_value()) {
    return absl::InvalidArgumentError(
        "Failed to infer Gemma 4 vocab_size/hidden_size/layers from TFLite "
        "decode subgraph");
  }
  const int num_layers = max_layer + 1;
  for (int l = 0; l < num_layers; ++l) {
    if (layers.find(l) == layers.end() || layers[l].q_out <= 0 ||
        layers[l].ffn_out <= 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Missing layer ", l, " geometry in TFLite decode subgraph"));
    }
  }

  // Count leading KV-owner layers and verify all trailing layers share KV.
  int first_shared = 0;
  while (first_shared < num_layers && layers[first_shared].k_out > 0) {
    ++first_shared;
  }
  if (first_shared == 0) {
    return absl::InvalidArgumentError(
        "TFLite decode subgraph has no layer with k_einsum projection");
  }
  for (int l = first_shared; l < num_layers; ++l) {
    if (layers[l].k_out > 0 || layers[l].v_out > 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("Non-contiguous KV sharing at layer ", l,
                       " after unshared prefix ending at ", first_shared));
    }
  }
  const int num_kv_shared_layers = num_layers - first_shared;

  // Determine local vs global q_out and head_dim from RoPE inv_freq tensors.
  std::optional<int> local_head_dim;
  std::optional<int> global_head_dim;
  std::optional<float> local_rope_theta;
  std::optional<float> global_rope_theta;
  std::optional<float> global_partial_rotary_factor;
  int min_q_out = layers[0].q_out;
  int max_q_out = layers[0].q_out;
  for (int l = 0; l < num_layers; ++l) {
    const LayerDims& d = layers[l];
    min_q_out = std::min(min_q_out, d.q_out);
    max_q_out = std::max(max_q_out, d.q_out);
    if (d.rope_len.has_value()) {
      const int hdim = (*d.rope_len) * 2;
      const bool is_partial = d.rope_nz.has_value() && *d.rope_nz < *d.rope_len;
      if (is_partial) {
        global_head_dim = hdim;
        global_partial_rotary_factor =
            static_cast<float>(*d.rope_nz) / static_cast<float>(*d.rope_len);
        if (d.rope_second_val.has_value()) {
          global_rope_theta =
              std::round(std::pow(*d.rope_second_val, -0.5f * hdim));
        }
      } else {
        local_head_dim = hdim;
        if (d.rope_second_val.has_value()) {
          local_rope_theta =
              std::round(std::pow(*d.rope_second_val, -0.5f * hdim));
        }
      }
    }
  }
  if (!local_head_dim.has_value()) {
    // Fallback if local RoPE constant is absent (e.g. minimal single-type
    // synthetic model): default Gemma 4 local head_dim or divisor of min_q_out.
    if (min_q_out % 256 == 0 &&
        (max_q_out == min_q_out || max_q_out % 512 == 0)) {
      local_head_dim = 256;
    } else if (global_head_dim.has_value() && max_q_out != min_q_out &&
               max_q_out % *global_head_dim == 0) {
      const int nh = max_q_out / *global_head_dim;
      if (min_q_out % nh == 0) {
        local_head_dim = min_q_out / nh;
      }
    }
  }
  if (!local_head_dim.has_value()) {
    return absl::InvalidArgumentError(
        "Cannot infer local head_dim from TFLite RoPE or attention geometry");
  }
  const int head_dim = *local_head_dim;
  if (head_dim <= 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Invalid inferred local head_dim ", head_dim));
  }
  if (min_q_out % head_dim != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("Local q_einsum rows ", min_q_out,
                     " not divisible by head_dim ", head_dim));
  }
  const int num_attention_heads = min_q_out / head_dim;
  if (!global_head_dim.has_value()) {
    if (max_q_out % num_attention_heads != 0) {
      return absl::InvalidArgumentError(
          "Global q_einsum rows not divisible by num_attention_heads");
    }
    global_head_dim = max_q_out / num_attention_heads;
  }

  std::vector<LayerType> layer_types;
  layer_types.reserve(num_layers);
  int num_kv_heads = -1;
  int num_global_kv_heads = -1;
  bool seen_global_without_v = false;
  bool seen_global_with_v = false;
  for (int l = 0; l < num_layers; ++l) {
    const LayerDims& d = layers[l];
    const bool is_global =
        (max_q_out > min_q_out)
            ? (d.q_out == num_attention_heads * (*global_head_dim))
            : (d.rope_nz.has_value() && d.rope_len.has_value() &&
               *d.rope_nz < *d.rope_len);
    layer_types.push_back(is_global ? LayerType::kFullAttention
                                    : LayerType::kLocalAttention);
    if (l < first_shared) {
      if (is_global) {
        if (d.k_out % *global_head_dim != 0) {
          return absl::InvalidArgumentError(
              "Global k_einsum rows not divisible by global_head_dim");
        }
        const int gkv = d.k_out / *global_head_dim;
        if (num_global_kv_heads < 0) {
          num_global_kv_heads = gkv;
        } else if (num_global_kv_heads != gkv) {
          return absl::InvalidArgumentError(
              "Inconsistent global KV head count across layers");
        }
        if (d.v_out > 0) {
          seen_global_with_v = true;
        } else {
          seen_global_without_v = true;
        }
      } else {
        if (d.k_out % head_dim != 0 || d.v_out <= 0 || d.v_out != d.k_out) {
          return absl::InvalidArgumentError(
              absl::StrCat("Invalid local KV projection dims at layer ", l));
        }
        const int lkv = d.k_out / head_dim;
        if (num_kv_heads < 0) {
          num_kv_heads = lkv;
        } else if (num_kv_heads != lkv) {
          return absl::InvalidArgumentError(
              "Inconsistent local KV head count across layers");
        }
      }
    }
  }
  if (seen_global_with_v && seen_global_without_v) {
    return absl::InvalidArgumentError(
        "Mixed v_einsum presence across unshared global layers");
  }
  if (num_kv_heads < 0) num_kv_heads = num_global_kv_heads;
  if (num_global_kv_heads < 0) num_global_kv_heads = num_kv_heads;

  // Infer intermediate_size and use_double_wide_mlp.
  const int intermediate_size = layers[0].ffn_out;
  bool use_double_wide_mlp = false;
  for (int l = 0; l < first_shared; ++l) {
    if (layers[l].ffn_out != intermediate_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Inconsistent unshared MLP width at layer ", l));
    }
  }
  if (num_kv_shared_layers > 0) {
    const int shared_ffn = layers[first_shared].ffn_out;
    for (int l = first_shared; l < num_layers; ++l) {
      if (layers[l].ffn_out != shared_ffn) {
        return absl::InvalidArgumentError(
            absl::StrCat("Inconsistent shared-layer MLP width at layer ", l));
      }
    }
    if (shared_ffn == intermediate_size * 2) {
      use_double_wide_mlp = true;
    } else if (shared_ffn != intermediate_size) {
      return absl::InvalidArgumentError(
          absl::StrCat("Unexpected shared-layer MLP width ", shared_ffn,
                       " vs intermediate_size ", intermediate_size));
    }
  }

  // Infer PLE parameters when per_layer_embedder is present.
  int vocab_ple = 0;
  int ple_dim = 0;
  std::optional<PleTablesInfo> owned_ple_info;
  if (source.HasModel(TfliteModelRole::kPerLayerEmbedder)) {
    if (ple_info == nullptr) {
      LRT_TENSOR_ASSIGN_OR_RETURN(owned_ple_info, CollectPleTables(source));
      ple_info = &*owned_ple_info;
    }
    if (static_cast<int>(ple_info->refs.size()) != num_layers) {
      return absl::InvalidArgumentError(
          absl::StrCat("per_layer_embedder table count ", ple_info->refs.size(),
                       " does not match num_hidden_layers ", num_layers));
    }
    vocab_ple = ple_info->vocab_size;
    ple_dim = ple_info->ple_dim;
    if (!ple_proj_rows.has_value() || *ple_proj_rows != num_layers * ple_dim) {
      return absl::InvalidArgumentError(
          absl::StrCat("per_layer_model_projection rows do not match PLE dim ",
                       num_layers * ple_dim));
    }
  } else if (ple_proj_rows.has_value()) {
    return absl::InvalidArgumentError(
        "decode graph expects PLE (per_layer_model_projection present), but "
        "TfliteModelBuffers.per_layer_embedder is empty");
  }

  Config config;
  config.vocab_size = *vocab_size;
  config.hidden_size = *hidden_size;
  config.intermediate_size = intermediate_size;
  config.num_hidden_layers = num_layers;
  config.rms_norm_eps = 1e-6f;
  config.tie_word_embeddings = true;
  config.final_logit_softcapping = softcap.value_or(0.0f);
  config.num_attention_heads = num_attention_heads;
  config.num_key_value_heads = num_kv_heads;
  config.num_global_key_value_heads = num_global_kv_heads;
  config.head_dim = head_dim;
  config.global_head_dim = *global_head_dim;
  config.sliding_window = 512;
  config.attention_bias = false;
  config.attention_k_eq_v = seen_global_without_v;
  config.num_kv_shared_layers = num_kv_shared_layers;
  config.local_rope_theta = local_rope_theta.value_or(10000.0f);
  config.global_rope_theta = global_rope_theta.value_or(1000000.0f);
  config.global_partial_rotary_factor =
      global_partial_rotary_factor.value_or(0.25f);
  config.vocab_size_per_layer_input = vocab_ple;
  config.hidden_size_per_layer_input = ple_dim;
  config.use_double_wide_mlp = use_double_wide_mlp;
  config.enable_moe_block = false;
  config.layer_types = std::move(layer_types);
  config.per_layer_model_projection_input_clamp = ple_model_proj_in_clamp;
  bool any_layer_clamp = false;
  int clamped_fc_count = ple_model_proj_in_clamp.has_value() ? 1 : 0;
  std::vector<LayerActivationClamps> layer_clamps;
  layer_clamps.reserve(num_layers);
  for (int l = 0; l < num_layers; ++l) {
    const LayerActivationClamps& lc = layers[l].clamps;
    const int count = (lc.qkv_input.has_value() ? 1 : 0) +
                      (lc.o_input.has_value() ? 1 : 0) +
                      (lc.mlp_gate_up_input.has_value() ? 1 : 0) +
                      (lc.mlp_down_input.has_value() ? 1 : 0) +
                      (lc.ple_gate_input.has_value() ? 1 : 0) +
                      (lc.ple_proj_input.has_value() ? 1 : 0);
    if (count > 0) {
      any_layer_clamp = true;
      clamped_fc_count += count;
    }
    layer_clamps.push_back(lc);
  }
  if (any_layer_clamp) {
    config.layer_activation_clamps = std::move(layer_clamps);
  }
  if (clamped_fc_count > 0) {
    ABSL_LOG(INFO) << "Inferred Gemma 4 TFLite config with " << clamped_fc_count
                   << " static FC input activation clamp ranges across "
                   << num_layers << " layers.";
  }
  return config;
}

absl::StatusOr<TfliteWeightMapping> MapGemma4TfliteWeightsFromSubgraph(
    const Config& config, const TfliteWeightSource& source,
    const TfliteSubgraphInfo& info, const PleTablesInfo* ple_info) {
  TfliteWeightMapping mapping;
  std::optional<TfliteTensorRef> lm_head_ref;

  // Diagnostic counters per #237.1 & #240.1.
  absl::flat_hash_map<std::string, int> dtype_counts;
  float global_min_fc_scale = std::numeric_limits<float>::infinity();
  std::vector<std::pair<float, std::string>> fc_min_scales;

  auto record_fc_diagnostics = [&](absl::string_view graph_name,
                                   const TfliteTensorMeta& meta) {
    ++dtype_counts[ToString(meta.type)];
    if (meta.has_quantization) {
      global_min_fc_scale = std::min(global_min_fc_scale, meta.min_abs_scale);
      fc_min_scales.emplace_back(meta.min_abs_scale, std::string(graph_name));
    }
  };

  for (const TfliteTensorMeta& meta : info.tensors) {
    if (!meta.has_data || IsIntegerMaskOrIndexType(meta.type)) {
      continue;
    }
    if (meta.consumers.empty()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Orphan non-integer constant tensor '", meta.name,
                       "' in TFLite decode subgraph"));
    }

    // Check FC weights, RMSNorm weights, skip scalars, or known structural
    // constants across the tensor's consumers.
    bool mapped_fc_or_scalar = false;
    bool mapped_norm = false;
    bool recognized_structural = false;
    std::string assigned_graph_name;

    for (const TfliteConsumerInfo& c : meta.consumers) {
      if (c.op_name == "FULLY_CONNECTED" && c.input_slot == 1) {
        if (mapped_fc_or_scalar || mapped_norm) {
          return absl::InvalidArgumentError(absl::StrCat(
              "TFLite FC tensor '", meta.name, "' consumed by multiple ops"));
        }
        const std::optional<int> layer = ExtractConsumerLayerIndex(meta, c);
        if (!layer.has_value()) {
          if (absl::StrContains(meta.name, "embedder.decode")) {
            assigned_graph_name = std::string(weights::kEmbedTokens);
            lm_head_ref = meta.ref;
          } else if (absl::StrContains(meta.name,
                                       "per_layer_model_projection")) {
            assigned_graph_name =
                std::string(weights::kPerLayerModelProjection);
          } else {
            return absl::InvalidArgumentError(absl::StrCat(
                "Unrecognized root FULLY_CONNECTED weight '", meta.name, "'"));
          }
        } else {
          const int l = *layer;
          if (l < 0 || l >= config.num_hidden_layers) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Out-of-range layer ", l, " on FC tensor '", meta.name, "'"));
          }
          if (absl::StrContains(meta.name, "/q_einsum/")) {
            assigned_graph_name = weights::AttnQProj(l);
          } else if (absl::StrContains(meta.name, "/k_einsum/")) {
            assigned_graph_name = weights::AttnKProj(l);
          } else if (absl::StrContains(meta.name, "/v_einsum/")) {
            assigned_graph_name = weights::AttnVProj(l);
          } else if (absl::StrContains(meta.name, "/attn_vec_einsum/")) {
            assigned_graph_name = weights::AttnOProj(l);
          } else if (absl::StrContains(meta.name, "/mlp/gating_einsum1/")) {
            assigned_graph_name = weights::MlpGateProj(l);
          } else if (absl::StrContains(meta.name, "/mlp/gating_einsum2/")) {
            assigned_graph_name = weights::MlpUpProj(l);
          } else if (absl::StrContains(meta.name, "/mlp/linear/")) {
            assigned_graph_name = weights::MlpDownProj(l);
          } else if (absl::StrContains(meta.name,
                                       "/per_layer_embedding_gate/")) {
            assigned_graph_name = weights::PerLayerInputGate(l);
          } else if (absl::StrContains(meta.name,
                                       "/per_layer_embedding_projection/")) {
            assigned_graph_name = weights::PerLayerProjection(l);
          } else {
            return absl::InvalidArgumentError(
                absl::StrCat("Unrecognized per-layer FULLY_CONNECTED weight '",
                             meta.name, "' at layer ", l));
          }
        }
        LRT_TENSOR_RETURN_IF_ERROR(
            InsertMappedWeight(mapping, assigned_graph_name, meta.ref));
        record_fc_diagnostics(assigned_graph_name, meta);
        mapped_fc_or_scalar = true;
      } else if (c.op_name == "STABLEHLO_COMPOSITE:odml.rms_norm" &&
                 c.input_slot == 1) {
        // Deduplicated norm constants (e.g. CSE-folded query_norm across
        // layers) can have multiple odml.rms_norm consumers.
        if (mapped_fc_or_scalar || c.output_names.empty()) {
          return absl::InvalidArgumentError(
              absl::StrCat("Ambiguous or outputless odml.rms_norm weight '",
                           meta.name, "'"));
        }
        const absl::string_view out_name = c.output_names[0];
        if (absl::StrContains(out_name, "/value_norm/composite")) {
          // Gemma 4 uses scale-free V norm; verify unit constant before
          // ignoring.
          LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> vals,
                                      source.ReadTensorAsFloatVector(meta.ref));
          for (const float v : vals) {
            if (!IsFiniteFloatClose(v, 1.0f, 1e-4f)) {
              return absl::InvalidArgumentError(absl::StrCat(
                  "Non-unit value_norm weight ", v, " in '", out_name, "'"));
            }
          }
          recognized_structural = true;
          continue;
        }
        const std::optional<int> layer = ExtractConsumerLayerIndex(meta, c);
        if (layer.has_value()) {
          const int l = *layer;
          if (l < 0 || l >= config.num_hidden_layers) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Out-of-range layer ", l, " on norm '", out_name, "'"));
          }
          if (absl::StrContains(out_name, "/pre_attention_norm/composite")) {
            assigned_graph_name = weights::InputLayerNorm(l);
          } else if (absl::StrContains(out_name, "/query_norm/composite")) {
            assigned_graph_name = weights::AttnQNorm(l);
          } else if (absl::StrContains(out_name, "/key_norm/composite")) {
            assigned_graph_name = weights::AttnKNorm(l);
          } else if (absl::StrContains(out_name,
                                       "/post_attention_norm/composite")) {
            assigned_graph_name = weights::PostAttentionLayerNorm(l);
          } else if (absl::StrContains(out_name, "/pre_ffw_norm/composite")) {
            assigned_graph_name = weights::PreFeedforwardLayerNorm(l);
          } else if (absl::StrContains(out_name, "/post_ffw_norm/composite")) {
            assigned_graph_name = weights::PostFeedforwardLayerNorm(l);
          } else if (absl::StrContains(
                         out_name, "/post_per_layer_input_norm/composite")) {
            assigned_graph_name = weights::PostPerLayerInputNorm(l);
          } else {
            return absl::InvalidArgumentError(
                absl::StrCat("Unrecognized per-layer RMSNorm consumer output '",
                             out_name, "'"));
          }
        } else if (absl::StrContains(
                       out_name,
                       "/per_layer_embedding_projection_norm/composite")) {
          assigned_graph_name = std::string(weights::kPerLayerProjectionNorm);
        } else if (out_name == "StatefulPartitionedCall:0" ||
                   absl::StrContains(out_name, "final_norm")) {
          if (meta.shape != std::vector<int>{config.hidden_size}) {
            return absl::InvalidArgumentError(absl::StrCat(
                "Unexpected root RMSNorm shape for '", out_name, "'"));
          }
          assigned_graph_name = std::string(weights::kFinalNorm);
        } else {
          return absl::InvalidArgumentError(absl::StrCat(
              "Unrecognized root RMSNorm consumer output '", out_name, "'"));
        }
        LRT_TENSOR_RETURN_IF_ERROR(
            InsertMappedWeight(mapping, assigned_graph_name, meta.ref));
        ++dtype_counts[ToString(meta.type)];
        mapped_norm = true;
      } else if (c.op_name == "MUL" && c.input_slot == 1 &&
                 absl::StrContains(meta.name, "_maybe_apply_skip_scale")) {
        if (mapped_fc_or_scalar || mapped_norm) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Multiple MUL consumers on layer_scalar '", meta.name, "'"));
        }
        const std::optional<int> layer = ExtractConsumerLayerIndex(meta, c);
        if (!layer.has_value() || *layer < 0 ||
            *layer >= config.num_hidden_layers) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Invalid layer index on skip scale '", meta.name, "'"));
        }
        assigned_graph_name = weights::LayerScalar(*layer);
        LRT_TENSOR_RETURN_IF_ERROR(InsertMappedWeight(
            mapping, assigned_graph_name, meta.ref, Shape{1}));
        ++dtype_counts[ToString(meta.type)];
        mapped_fc_or_scalar = true;
      } else if (absl::StrContains(meta.name, "maybe_rope/div;") ||
                 absl::StrContains(meta.name, "_post_process_decoding/div") ||
                 absl::StrContains(meta.name,
                                   "per_layer_embedder.encode/mul") ||
                 absl::StrContains(
                     meta.name, "maybe_preprocess_per_layer_embeddings/mul")) {
        recognized_structural = true;
      } else if (c.op_name == "SELECT_V2" || c.op_name == "CAST" ||
                 c.op_name == "CONCATENATION" || c.op_name == "BROADCAST_TO" ||
                 c.op_name == "FILL" || c.op_name == "NOT_EQUAL") {
        // Structural mask/padding constants: verify elements are only 0.0 or
        // large negative mask fill values (<= -1e20) so real weights cannot
        // slip through silently.
        LRT_TENSOR_ASSIGN_OR_RETURN(const std::vector<float> vals,
                                    source.ReadTensorAsFloatVector(meta.ref));
        for (const float v : vals) {
          if (v != 0.0f && v > -1e20f) {
            return absl::InvalidArgumentError(
                absl::StrCat("Unexpected non-mask constant ", v, " in '",
                             meta.name, "' consumed by ", c.op_name));
          }
        }
        recognized_structural = true;
      } else {
        return absl::InvalidArgumentError(
            absl::StrCat("Unmapped TFLite constant tensor '", meta.name,
                         "' (type=", ToString(meta.type), ") consumed by op ",
                         c.op_name, " at slot ", c.input_slot));
      }
    }

    if (!mapped_fc_or_scalar && !mapped_norm && !recognized_structural) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Constant tensor '", meta.name, "' was neither mapped nor skipped"));
    }
  }

  if (!lm_head_ref.has_value()) {
    return absl::NotFoundError(
        "Missing embedder.decode FC tensor in decode subgraph");
  }

  // Verify standalone embedder table (when provided) matches `lm_head_ref`
  // bit-for-bit and scale-for-scale.
  if (source.HasModel(TfliteModelRole::kEmbedder)) {
    LRT_TENSOR_ASSIGN_OR_RETURN(const TfliteTensorRef emb_ref,
                                FindSingleEmbedderTable(source));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const bool identical,
        source.BuffersHaveIdenticalContent(emb_ref, *lm_head_ref));
    if (!identical) {
      return absl::FailedPreconditionError(
          "tf_lite_embedder and decode embedder.decode differ; untied TFLite "
          "token embeddings are not supported");
    }
    source.ReleaseTensorPages(emb_ref).IgnoreError();
  }

  // Wire multi-table PLE host row reader when PLE is configured.
  if (config.HasPle()) {
    std::optional<PleTablesInfo> owned_ple_info;
    if (ple_info == nullptr) {
      LRT_TENSOR_ASSIGN_OR_RETURN(owned_ple_info, CollectPleTables(source));
      ple_info = &*owned_ple_info;
    }
    if (static_cast<int>(ple_info->refs.size()) != config.num_hidden_layers) {
      return absl::InvalidArgumentError(
          absl::StrCat("Expected ", config.num_hidden_layers,
                       " PLE tables, got ", ple_info->refs.size()));
    }
    if (!mapping.graph_to_tflite
             .try_emplace(weights::kEmbedTokensPerLayer,
                          TfliteWeightSpec{.multi_table_rows = ple_info->refs})
             .second) {
      return absl::InvalidArgumentError(
          "Duplicate mapping for embed_tokens_per_layer");
    }
    dtype_counts["PLE_MULTI_TABLE"] += config.num_hidden_layers;
  }

  // Sort dtype counts and smallest FC scales for deterministic logging.
  std::vector<std::string> dtype_summary;
  for (const auto& [dt, count] : dtype_counts) {
    dtype_summary.push_back(absl::StrCat(dt, ":", count));
  }
  std::sort(dtype_summary.begin(), dtype_summary.end());
  std::sort(fc_min_scales.begin(), fc_min_scales.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  std::string min_fc_str = "none";
  if (!fc_min_scales.empty()) {
    min_fc_str.clear();
    const size_t limit = std::min<size_t>(fc_min_scales.size(), 3);
    for (size_t i = 0; i < limit; ++i) {
      if (i > 0) absl::StrAppend(&min_fc_str, ", ");
      absl::StrAppendFormat(&min_fc_str, "%s=%.3e", fc_min_scales[i].second,
                            fc_min_scales[i].first);
    }
  }
  ABSL_LOG(INFO) << "Gemma4 TFLite mapped " << mapping.graph_to_tflite.size()
                 << " graph tensors [" << absl::StrJoin(dtype_summary, ", ")
                 << "], min |scale| across FCs: "
                 << (std::isfinite(global_min_fc_scale)
                         ? absl::StrFormat("%.3e", global_min_fc_scale)
                         : std::string("n/a"))
                 << " (lowest: " << min_fc_str << ")";
  return mapping;
}

constexpr uint32_t kGemma4ConfigCacheMagic = 0x46433447u;  // "G4CF"
constexpr uint32_t kGemma4ConfigCacheVersion = 1;

template <typename T>
void AppendPod(std::string& dst, const T& v) {
  static_assert(std::is_trivially_copyable_v<T>);
  dst.append(reinterpret_cast<const char*>(&v), sizeof(T));
}

void AppendBool(std::string& dst, bool v) {
  AppendPod<uint8_t>(dst, v ? 1 : 0);
}

void AppendOptClamp(std::string& dst,
                    const std::optional<StaticClampRange>& r) {
  AppendBool(dst, r.has_value());
  if (r.has_value()) {
    AppendPod<float>(dst, r->min);
    AppendPod<float>(dst, r->max);
  }
}

template <typename T>
bool ReadPod(const char*& cur, const char* end, T* out) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (static_cast<size_t>(end - cur) < sizeof(T)) return false;
  std::memcpy(out, cur, sizeof(T));
  cur += sizeof(T);
  return true;
}

// Reads an `int` field that `EncodeGemma4ConfigForCache` wrote as `int32_t`.
bool ReadInt32(const char*& cur, const char* end, int* out) {
  int32_t v = 0;
  if (!ReadPod(cur, end, &v)) return false;
  *out = v;
  return true;
}

bool ReadBool(const char*& cur, const char* end, bool* out) {
  uint8_t b = 0;
  if (!ReadPod(cur, end, &b)) return false;
  *out = b != 0;
  return true;
}

bool ReadOptClamp(const char*& cur, const char* end,
                  std::optional<StaticClampRange>* out) {
  bool has = false;
  if (!ReadBool(cur, end, &has)) return false;
  if (!has) {
    out->reset();
    return true;
  }
  StaticClampRange r;
  if (!ReadPod(cur, end, &r.min) || !ReadPod(cur, end, &r.max)) return false;
  *out = r;
  return true;
}

}  // namespace

absl::StatusOr<Config> InferGemma4ConfigFromTflite(
    const TfliteWeightSource& source) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int decode_sg,
      source.FindSignatureSubgraph(TfliteModelRole::kPrefillDecode, "decode",
                                   SignatureLookupMode::kAllowFallback));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const TfliteSubgraphInfo info,
      source.InspectSubgraph(TfliteModelRole::kPrefillDecode, decode_sg));
  std::optional<PleTablesInfo> ple_info;
  if (source.HasModel(TfliteModelRole::kPerLayerEmbedder)) {
    LRT_TENSOR_ASSIGN_OR_RETURN(ple_info, CollectPleTables(source));
  }
  return InferGemma4ConfigFromSubgraph(
      source, info, ple_info.has_value() ? &*ple_info : nullptr);
}

absl::StatusOr<TfliteWeightMapping> MapGemma4TfliteWeights(
    const Config& config, const TfliteWeightSource& source) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int decode_sg,
      source.FindSignatureSubgraph(TfliteModelRole::kPrefillDecode, "decode",
                                   SignatureLookupMode::kAllowFallback));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const TfliteSubgraphInfo info,
      source.InspectSubgraph(TfliteModelRole::kPrefillDecode, decode_sg));
  return MapGemma4TfliteWeightsFromSubgraph(config, source, info,
                                            /*ple_info=*/nullptr);
}

absl::StatusOr<std::pair<Config, TfliteWeightMapping>>
InferGemma4ConfigAndMapWeights(const TfliteWeightSource& source) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int decode_sg,
      source.FindSignatureSubgraph(TfliteModelRole::kPrefillDecode, "decode",
                                   SignatureLookupMode::kAllowFallback));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const TfliteSubgraphInfo info,
      source.InspectSubgraph(TfliteModelRole::kPrefillDecode, decode_sg));
  std::optional<PleTablesInfo> ple_info;
  if (source.HasModel(TfliteModelRole::kPerLayerEmbedder)) {
    LRT_TENSOR_ASSIGN_OR_RETURN(ple_info, CollectPleTables(source));
  }
  const PleTablesInfo* ple_ptr = ple_info.has_value() ? &*ple_info : nullptr;
  LRT_TENSOR_ASSIGN_OR_RETURN(
      Config config, InferGemma4ConfigFromSubgraph(source, info, ple_ptr));
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  LRT_TENSOR_ASSIGN_OR_RETURN(
      TfliteWeightMapping mapping,
      MapGemma4TfliteWeightsFromSubgraph(config, source, info, ple_ptr));
  return std::make_pair(std::move(config), std::move(mapping));
}

std::string EncodeGemma4ConfigForCache(const Config& config) {
  std::string out;
  out.reserve(256 + config.layer_types.size() +
              config.layer_activation_clamps.size() * 64);
  AppendPod<uint32_t>(out, kGemma4ConfigCacheMagic);
  AppendPod<uint32_t>(out, kGemma4ConfigCacheVersion);
  AppendPod<int32_t>(out, config.vocab_size);
  AppendPod<int32_t>(out, config.hidden_size);
  AppendPod<int32_t>(out, config.intermediate_size);
  AppendPod<int32_t>(out, config.num_hidden_layers);
  AppendPod<float>(out, config.rms_norm_eps);
  AppendBool(out, config.tie_word_embeddings);
  AppendPod<float>(out, config.final_logit_softcapping);
  AppendPod<int32_t>(out, config.num_attention_heads);
  AppendPod<int32_t>(out, config.num_key_value_heads);
  AppendPod<int32_t>(out, config.num_global_key_value_heads);
  AppendPod<int32_t>(out, config.head_dim);
  AppendPod<int32_t>(out, config.global_head_dim);
  AppendPod<int32_t>(out, config.sliding_window);
  AppendBool(out, config.attention_bias);
  AppendBool(out, config.attention_k_eq_v);
  AppendPod<int32_t>(out, config.num_kv_shared_layers);
  AppendPod<float>(out, config.local_rope_theta);
  AppendPod<float>(out, config.global_rope_theta);
  AppendPod<float>(out, config.global_partial_rotary_factor);
  AppendPod<int32_t>(out, config.vocab_size_per_layer_input);
  AppendPod<int32_t>(out, config.hidden_size_per_layer_input);
  AppendBool(out, config.use_double_wide_mlp);
  AppendBool(out, config.enable_moe_block);
  AppendPod<int32_t>(out, config.num_experts);
  AppendPod<int32_t>(out, config.top_k_experts);
  AppendPod<int32_t>(out, config.moe_intermediate_size);

  AppendPod<uint32_t>(out, static_cast<uint32_t>(config.layer_types.size()));
  for (const LayerType t : config.layer_types) {
    AppendPod<uint8_t>(out, static_cast<uint8_t>(t));
  }
  AppendOptClamp(out, config.per_layer_model_projection_input_clamp);
  AppendPod<uint32_t>(
      out, static_cast<uint32_t>(config.layer_activation_clamps.size()));
  for (const LayerActivationClamps& lc : config.layer_activation_clamps) {
    AppendOptClamp(out, lc.qkv_input);
    AppendOptClamp(out, lc.o_input);
    AppendOptClamp(out, lc.mlp_gate_up_input);
    AppendOptClamp(out, lc.mlp_down_input);
    AppendOptClamp(out, lc.ple_gate_input);
    AppendOptClamp(out, lc.ple_proj_input);
  }
  return out;
}

absl::StatusOr<Config> DecodeGemma4ConfigFromCache(absl::string_view blob) {
  const char* cur = blob.data();
  const char* end = blob.data() + blob.size();
  uint32_t magic = 0;
  uint32_t version = 0;
  if (!ReadPod(cur, end, &magic) || !ReadPod(cur, end, &version) ||
      magic != kGemma4ConfigCacheMagic ||
      version != kGemma4ConfigCacheVersion) {
    return absl::InvalidArgumentError(
        "Invalid Gemma4 TFLite config cache header");
  }
  Config cfg;
  if (!ReadInt32(cur, end, &cfg.vocab_size) ||
      !ReadInt32(cur, end, &cfg.hidden_size) ||
      !ReadInt32(cur, end, &cfg.intermediate_size) ||
      !ReadInt32(cur, end, &cfg.num_hidden_layers) ||
      !ReadPod(cur, end, &cfg.rms_norm_eps) ||
      !ReadBool(cur, end, &cfg.tie_word_embeddings) ||
      !ReadPod(cur, end, &cfg.final_logit_softcapping) ||
      !ReadInt32(cur, end, &cfg.num_attention_heads) ||
      !ReadInt32(cur, end, &cfg.num_key_value_heads) ||
      !ReadInt32(cur, end, &cfg.num_global_key_value_heads) ||
      !ReadInt32(cur, end, &cfg.head_dim) ||
      !ReadInt32(cur, end, &cfg.global_head_dim) ||
      !ReadInt32(cur, end, &cfg.sliding_window) ||
      !ReadBool(cur, end, &cfg.attention_bias) ||
      !ReadBool(cur, end, &cfg.attention_k_eq_v) ||
      !ReadInt32(cur, end, &cfg.num_kv_shared_layers) ||
      !ReadPod(cur, end, &cfg.local_rope_theta) ||
      !ReadPod(cur, end, &cfg.global_rope_theta) ||
      !ReadPod(cur, end, &cfg.global_partial_rotary_factor) ||
      !ReadInt32(cur, end, &cfg.vocab_size_per_layer_input) ||
      !ReadInt32(cur, end, &cfg.hidden_size_per_layer_input) ||
      !ReadBool(cur, end, &cfg.use_double_wide_mlp) ||
      !ReadBool(cur, end, &cfg.enable_moe_block) ||
      !ReadInt32(cur, end, &cfg.num_experts) ||
      !ReadInt32(cur, end, &cfg.top_k_experts) ||
      !ReadInt32(cur, end, &cfg.moe_intermediate_size)) {
    return absl::InvalidArgumentError("Truncated Gemma4 config cache payload");
  }

  uint32_t num_layer_types = 0;
  if (!ReadPod(cur, end, &num_layer_types) || num_layer_types > 1024) {
    return absl::InvalidArgumentError(
        "Invalid Gemma4 layer_types count in cache");
  }
  cfg.layer_types.reserve(num_layer_types);
  for (uint32_t i = 0; i < num_layer_types; ++i) {
    uint8_t lt = 0;
    if (!ReadPod(cur, end, &lt) ||
        lt > static_cast<uint8_t>(LayerType::kFullAttention)) {
      return absl::InvalidArgumentError("Invalid LayerType in config cache");
    }
    cfg.layer_types.push_back(static_cast<LayerType>(lt));
  }
  if (!ReadOptClamp(cur, end, &cfg.per_layer_model_projection_input_clamp)) {
    return absl::InvalidArgumentError(
        "Truncated Gemma4 projection clamp in cache");
  }
  uint32_t num_clamps = 0;
  if (!ReadPod(cur, end, &num_clamps) || num_clamps > 1024) {
    return absl::InvalidArgumentError(
        "Invalid Gemma4 clamp layer count in cache");
  }
  cfg.layer_activation_clamps.resize(num_clamps);
  for (uint32_t i = 0; i < num_clamps; ++i) {
    LayerActivationClamps& lc = cfg.layer_activation_clamps[i];
    if (!ReadOptClamp(cur, end, &lc.qkv_input) ||
        !ReadOptClamp(cur, end, &lc.o_input) ||
        !ReadOptClamp(cur, end, &lc.mlp_gate_up_input) ||
        !ReadOptClamp(cur, end, &lc.mlp_down_input) ||
        !ReadOptClamp(cur, end, &lc.ple_gate_input) ||
        !ReadOptClamp(cur, end, &lc.ple_proj_input)) {
      return absl::InvalidArgumentError(
          "Truncated Gemma4 layer clamps in cache");
    }
  }
  if (cur != end) {
    return absl::InvalidArgumentError(
        "Trailing bytes in Gemma4 config cache payload");
  }
  LRT_TENSOR_RETURN_IF_ERROR(cfg.Validate());
  return cfg;
}

// TFLite Gemma 4 exports fold `1 / sqrt(hidden_size)` into
// `model.per_layer_model_projection.weight`, whereas `BuildGemma4Graph()`
// divides `per_layer_model_projection(h)` by `sqrt(hidden_size)` before
// `per_layer_embedding_projection_norm` (driving `x^2` below `rms_norm_eps` if
// scaled twice). Undo that pre-folded factor once on load so `RmsNorm` sees the
// true pre-norm magnitude and the `INT8` scales rise above FP16 subnormal.
class TflitePerLayerModelProjectionHooks final
    : public ::litert::tensor::examples::TensorMappingHooks {
 public:
  explicit TflitePerLayerModelProjectionHooks(int hidden_size)
      : hidden_size_(hidden_size) {}

  absl::Status OnLoaded(absl::string_view model_name,
                        TensorHandle& weight) override {
    if (model_name != weights::kPerLayerModelProjection || hidden_size_ <= 0) {
      return absl::OkStatus();
    }
    const float mult = std::sqrt(static_cast<float>(hidden_size_));
    if (std::shared_ptr<const Quantization> quant = weight.GetQuantization();
        quant != nullptr) {
      auto pcq = quant->As<PerChannelAffineQuantization>();
      if (!pcq.ok()) {
        return absl::UnimplementedError(
            "Unsupported quantization on TFLite per_layer_model_projection");
      }
      std::vector<float> scales = pcq->scales;
      for (float& s : scales) {
        s *= mult;
      }
      weight.SetQuantization(std::make_shared<PerChannelAffineQuantization>(
          std::move(scales), pcq->zero_points, pcq->quantized_dimension));
      return absl::OkStatus();
    }
    if (weight.GetType() == Type::kFP32) {
      if (std::shared_ptr<Buffer> src_buf = weight.GetBufferPtr();
          src_buf != nullptr) {
        const LockedBufferSpan<const float> src =
            src_buf->Lock().As<const float>();
        std::shared_ptr<OwningCpuBuffer> dst =
            OwningCpuBuffer::Allocate<Type::kFP32>(src.size());
        absl::Span<float> out = dst->Span<float>();
        const float* src_ptr = src.data();
        for (size_t i = 0; i < src.size(); ++i) {
          out[i] = src_ptr[i] * mult;
        }
        weight.SetBuffer(std::move(dst));
      }
      return absl::OkStatus();
    }
    return absl::UnimplementedError(
        "Unsupported unquantized dtype on TFLite per_layer_model_projection");
  }

 private:
  int hidden_size_;
};

void RegisterGemma4TfliteCheckpointHooks(
    ::litert::tensor::examples::LazyTensorMapping& mapping,
    const Config& config) {
  mapping.Register<TflitePerLayerModelProjectionHooks>(config.hidden_size);
  mapping.Register<common::QuantizedScaleHooks>();
}

}  // namespace litert::tensor::models::gemma4
