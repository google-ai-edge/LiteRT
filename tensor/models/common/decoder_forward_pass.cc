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

#include "tensor/models/common/decoder_forward_pass.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::common {
namespace {

int64_t Product(absl::Span<const int> dims) {
  int64_t n = 1;
  for (int d : dims) n *= d;
  return n;
}

absl::Status CheckSize(absl::string_view what, int layer,
                       absl::Span<const float> data, int64_t expected) {
  if (static_cast<int64_t>(data.size()) == expected) return absl::OkStatus();
  return absl::InvalidArgumentError(
      absl::StrCat(what, (layer >= 0 ? absl::StrCat(" of layer ", layer) : ""),
                   " holds ", data.size(), " values, expected ", expected));
}

}  // namespace

int64_t LayerStateSpec::ConvStateSize() const {
  return Product(conv_state_shape);
}

int64_t LayerStateSpec::RecurrentStateSize() const {
  return Product(recurrent_state_shape);
}

bool DecoderLayout::HasKvCacheLayers() const {
  return std::any_of(layers.begin(), layers.end(),
                     [](const LayerStateSpec& s) { return s.IsKvCache(); });
}

bool DecoderLayout::HasConvRecurrentLayers() const {
  return std::any_of(layers.begin(), layers.end(),
                     [](const LayerStateSpec& s) { return s.HasConvState(); });
}

int DecoderLayout::EffectiveMaxCacheLen(int cache_len) const {
  if (cache_len <= 0) return 0;
  int max_cap = 0;
  bool found_kv = false;
  for (const LayerStateSpec& s : layers) {
    if (!s.IsKvCache()) continue;
    found_kv = true;
    max_cap = std::max(max_cap, s.EffectiveCacheLen(cache_len));
  }
  return found_kv ? max_cap : cache_len;
}

int DecoderLayout::LocalMaskCacheLen(int cache_len) const {
  // The capacity of a local layer's KV cache, so both always agree.
  LayerStateSpec local = LayerStateSpec::KvCache(
      /*num_kv_heads=*/1, /*head_dim=*/1, local_sliding_window);
  for (const LayerStateSpec& s : layers) {
    if (s.IsKvCache() && s.sliding_window > 0 &&
        s.sliding_window == local_sliding_window) {
      local.ring_buffer_spare_slot = s.ring_buffer_spare_slot;
      break;
    }
  }
  return local.EffectiveCacheLen(cache_len);
}

bool DecoderLayout::HasUniformKvCacheCapacity(int cache_len) const {
  int expected = -1;
  for (const LayerStateSpec& s : layers) {
    if (!s.IsKvCache()) continue;
    const int cap = s.EffectiveCacheLen(cache_len);
    if (expected < 0) {
      expected = cap;
    } else if (cap != expected) {
      return false;
    }
  }
  return true;
}

int DecoderLayout::UniformSlidingWindow() const {
  int expected = -1;
  for (const LayerStateSpec& s : layers) {
    if (!s.IsKvCache()) continue;
    if (expected < 0) {
      expected = s.sliding_window;
    } else if (s.sliding_window != expected) {
      return 0;
    }
  }
  return expected > 0 ? expected : 0;
}

int DecoderLayout::NumOutputs() const {
  int n = 1;
  for (const LayerStateSpec& s : layers) n += s.NumStateTensors();
  return n;
}

absl::Status DecoderLayout::Validate() const {
  const auto valid_proportion = [](float p) { return p >= 0.0f && p <= 1.0f; };
  if (!valid_proportion(rope_proportion)) {
    return absl::InvalidArgumentError(
        absl::StrCat("DecoderLayout: rope_proportion (", rope_proportion,
                     ") must be in [0, 1]"));
  }
  if (per_layer_input_dim < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("DecoderLayout: per_layer_input_dim (",
                     per_layer_input_dim, ") must be non-negative"));
  }
  if (per_layer_input_total_dim < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("DecoderLayout: per_layer_input_total_dim (",
                     per_layer_input_total_dim, ") must be non-negative"));
  }
  for (int l = 0; l < num_layers(); ++l) {
    if (layers[l].value_num_kv_heads < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "DecoderLayout: layer ", l, " value_num_kv_heads (",
          layers[l].value_num_kv_heads, ") must be non-negative"));
    }
  }
  if (!HasLocalAttentionInputs()) return absl::OkStatus();
  if (local_rotary_dim % 2 != 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("DecoderLayout: local_rotary_dim (", local_rotary_dim,
                     ") must be even"));
  }
  if (!valid_proportion(local_rope_proportion)) {
    return absl::InvalidArgumentError(
        absl::StrCat("DecoderLayout: local_rope_proportion (",
                     local_rope_proportion, ") must be in [0, 1]"));
  }
  if (local_sliding_window < 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("DecoderLayout: local_sliding_window (",
                     local_sliding_window, ") must be non-negative"));
  }
  // `ring_buffer_spare_slot` of the local layers, which must agree.
  std::optional<bool> spare_slot;
  for (int l = 0; l < num_layers(); ++l) {
    const LayerStateSpec& spec = layers[l];
    if (spec.IsKvCache() && spec.sliding_window > 0 &&
        spec.sliding_window == local_sliding_window) {
      if (spare_slot.has_value() &&
          *spare_slot != spec.ring_buffer_spare_slot) {
        return absl::InvalidArgumentError(absl::StrCat(
            "DecoderLayout: local KV cache layer ", l,
            " has another ring_buffer_spare_slot than the previous ones"));
      }
      spare_slot = spec.ring_buffer_spare_slot;
    }
    if (!spec.IsKvCache() || spec.sliding_window == 0 ||
        spec.sliding_window == local_sliding_window) {
      continue;
    }
    return absl::InvalidArgumentError(absl::StrCat(
        "DecoderLayout: KV cache layer ", l, " has sliding_window ",
        spec.sliding_window,
        "; with local attention inputs every KV cache "
        "layer must be global (0) or local (local_sliding_window = ",
        local_sliding_window, ")"));
  }
  return absl::OkStatus();
}

namespace {

void FillCausalMask(int q_len, int kv_len, int sliding_window,
                    std::vector<float>* mask) {
  if (q_len <= 0 || kv_len <= 0) {
    mask->clear();
    return;
  }
  mask->resize(static_cast<size_t>(q_len) * kv_len);
  float* data = mask->data();
  const int first_query_pos = kv_len - q_len;
  for (int q = 0; q < q_len; ++q) {
    const int q_pos = first_query_pos + q;
    float* row = data + static_cast<size_t>(q) * kv_len;
    // In 64 bits: `q_pos - sliding_window` can overflow `int`.
    const int valid_begin =
        sliding_window > 0
            ? static_cast<int>(std::clamp<int64_t>(
                  int64_t{q_pos} - sliding_window + 1, 0, kv_len))
            : 0;
    const int valid_end = std::clamp(q_pos + 1, valid_begin, kv_len);
    std::fill_n(row, valid_begin, -1e9f);
    std::fill_n(row + valid_begin, valid_end - valid_begin, 0.0f);
    std::fill_n(row + valid_end, kv_len - valid_end, -1e9f);
  }
}

void FillCausalRingBufferMask(int start_pos, int q_len, int cache_capacity,
                              int sliding_window, std::vector<float>* mask) {
  if (q_len <= 0 || cache_capacity < 0) {
    mask->clear();
    return;
  }
  const int64_t kv_len_64 = int64_t{cache_capacity} + q_len;
  if (kv_len_64 > std::numeric_limits<int>::max() ||
      static_cast<uint64_t>(q_len) >
          (std::numeric_limits<size_t>::max() / sizeof(float)) /
              static_cast<uint64_t>(kv_len_64)) {
    mask->clear();
    return;
  }
  const int kv_len = static_cast<int>(kv_len_64);
  mask->assign(static_cast<size_t>(q_len) * static_cast<size_t>(kv_len), 0.0f);
  float* data = mask->data();
  for (int q = 0; q < q_len; ++q) {
    const int64_t q_pos = int64_t{start_pos} + q;
    float* row = data + static_cast<size_t>(q) * static_cast<size_t>(kv_len);
    if (start_pos <= cache_capacity) {
      // A negative `start_pos` has no valid cache slots.
      const int clamped_start = std::max(0, start_pos);
      const int valid_begin =
          sliding_window > 0
              ? static_cast<int>(std::clamp<int64_t>(
                    q_pos - int64_t{sliding_window} + 1, 0, clamped_start))
              : 0;
      const int valid_end =
          std::clamp(clamped_start, valid_begin, cache_capacity);
      std::fill_n(row, valid_begin, -1e9f);
      std::fill_n(row + valid_end, cache_capacity - valid_end, -1e9f);
    } else if (sliding_window > 0 && cache_capacity > 0) {
      const int64_t cap64 = cache_capacity;
      const int64_t oldest_slot = int64_t{start_pos} % cap64;
      for (int s = 0; s < cache_capacity; ++s) {
        const int64_t age_offset = (int64_t{s} - oldest_slot + cap64) % cap64;
        const int64_t k_pos = int64_t{start_pos} - cap64 + age_offset;
        if (q_pos - k_pos >= int64_t{sliding_window}) {
          row[s] = -1e9f;
        }
      }
    }
    float* q_row = row + cache_capacity;
    const int c_begin =
        sliding_window > 0
            ? static_cast<int>(std::clamp<int64_t>(
                  int64_t{q} - int64_t{sliding_window} + 1, 0, q_len))
            : 0;
    const int c_end = std::clamp(q + 1, c_begin, q_len);
    std::fill_n(q_row, c_begin, -1e9f);
    std::fill_n(q_row + c_end, q_len - c_end, -1e9f);
  }
}

}  // namespace

std::vector<float> CausalMask(int q_len, int kv_len, int sliding_window) {
  std::vector<float> mask;
  FillCausalMask(q_len, kv_len, sliding_window, &mask);
  return mask;
}

std::vector<float> CausalRingBufferMask(int start_pos, int q_len,
                                        int cache_capacity,
                                        int sliding_window) {
  std::vector<float> mask;
  FillCausalRingBufferMask(start_pos, q_len, cache_capacity, sliding_window,
                           &mask);
  return mask;
}

void RopeTables(int start_pos, int seq_len, int rotary_dim, float theta,
                std::vector<float>& cos, std::vector<float>& sin,
                float proportion) {
  cos.assign(static_cast<size_t>(seq_len) * rotary_dim, 1.0f);
  sin.assign(static_cast<size_t>(seq_len) * rotary_dim, 0.0f);
  const int half = rotary_dim / 2;
  // `int(proportion * (rotary_dim / 2))` rotating pairs, clamped to
  // [0, half] (a NaN `proportion` rotates none); the others get frequency 0
  // (`cos = 1`, `sin = 0`, already initialized above).
  int rope_angles = 0;
  if (proportion >= 1.0f) {
    rope_angles = half;
  } else if (proportion > 0.0f) {
    rope_angles = static_cast<int>(proportion * static_cast<float>(half));
  }
  if (rope_angles <= 0 || seq_len <= 0) return;

  // Hoist `1.0f / std::pow(theta, 2*i / rotary_dim)` out of the token loop.
  thread_local std::vector<float> inv_freqs;
  inv_freqs.resize(static_cast<size_t>(rope_angles));
  const float inv_rotary_dim = 1.0f / static_cast<float>(rotary_dim);
  for (int i = 0; i < rope_angles; ++i) {
    inv_freqs[i] =
        1.0f / std::pow(theta, static_cast<float>(2 * i) * inv_rotary_dim);
  }
  for (int t = 0; t < seq_len; ++t) {
    const float pos = static_cast<float>(start_pos + t);
    float* cos_row = cos.data() + static_cast<size_t>(t) * rotary_dim;
    float* sin_row = sin.data() + static_cast<size_t>(t) * rotary_dim;
    for (int i = 0; i < rope_angles; ++i) {
      const float angle = pos * inv_freqs[i];
      const float c = std::cos(angle);
      const float s = std::sin(angle);
      cos_row[i] = cos_row[half + i] = c;
      sin_row[i] = sin_row[half + i] = s;
    }
  }
}

void MaskAndRopeTables::BindTo(ForwardInputs* inputs) const {
  inputs->attention_mask = attention_mask;
  inputs->rope_cos = rope_cos;
  inputs->rope_sin = rope_sin;
  inputs->local_attention_mask = local_attention_mask;
  inputs->local_rope_cos = local_rope_cos;
  inputs->local_rope_sin = local_rope_sin;
}

void FillMaskAndRopeTables(const DecoderLayout& layout, int start_pos,
                           int seq_len, int cache_len,
                           MaskAndRopeTables* tables) {
  const auto fill_mask = [&](int capacity, int window,
                             std::vector<float>* out) {
    if (cache_len > 0) {
      FillCausalRingBufferMask(start_pos, seq_len, capacity, window, out);
    } else {
      FillCausalMask(seq_len, seq_len, window, out);
    }
  };
  fill_mask(layout.EffectiveMaxCacheLen(cache_len),
            layout.UniformSlidingWindow(), &tables->attention_mask);
  RopeTables(start_pos, seq_len, layout.rotary_dim, layout.rope_theta,
             tables->rope_cos, tables->rope_sin, layout.rope_proportion);
  if (layout.HasLocalAttentionInputs()) {
    fill_mask(layout.LocalMaskCacheLen(cache_len), layout.local_sliding_window,
              &tables->local_attention_mask);
    RopeTables(start_pos, seq_len, layout.local_rotary_dim,
               layout.local_rope_theta, tables->local_rope_cos,
               tables->local_rope_sin, layout.local_rope_proportion);
  } else {
    tables->local_attention_mask.clear();
    tables->local_rope_cos.clear();
    tables->local_rope_sin.clear();
  }
}

MaskAndRopeTables MakeMaskAndRopeTables(const DecoderLayout& layout,
                                        int start_pos, int seq_len,
                                        int cache_len) {
  MaskAndRopeTables tables;
  FillMaskAndRopeTables(layout, start_pos, seq_len, cache_len, &tables);
  return tables;
}

absl::StatusOr<std::vector<absl::Span<const float>>> FlattenInputs(
    const DecoderLayout& layout, int seq_len, int cache_len,
    const ForwardInputs& inputs) {
  std::vector<absl::Span<const float>> flat;
  const int mask_cache_len =
      cache_len > 0 ? layout.EffectiveMaxCacheLen(cache_len) : 0;
  LRT_TENSOR_RETURN_IF_ERROR(
      CheckSize("embedded_input", -1, inputs.embedded_input,
                static_cast<int64_t>(seq_len) * layout.hidden_size));
  LRT_TENSOR_RETURN_IF_ERROR(
      CheckSize("attention_mask", -1, inputs.attention_mask,
                static_cast<int64_t>(seq_len) * (mask_cache_len + seq_len)));
  LRT_TENSOR_RETURN_IF_ERROR(
      CheckSize("rope_cos", -1, inputs.rope_cos,
                static_cast<int64_t>(seq_len) * layout.rotary_dim));
  LRT_TENSOR_RETURN_IF_ERROR(
      CheckSize("rope_sin", -1, inputs.rope_sin,
                static_cast<int64_t>(seq_len) * layout.rotary_dim));
  flat = {inputs.embedded_input, inputs.attention_mask, inputs.rope_cos,
          inputs.rope_sin};
  if (layout.HasLocalAttentionInputs()) {
    const int local_mask_cache_len = layout.LocalMaskCacheLen(cache_len);
    LRT_TENSOR_RETURN_IF_ERROR(CheckSize(
        "local_attention_mask", -1, inputs.local_attention_mask,
        static_cast<int64_t>(seq_len) * (local_mask_cache_len + seq_len)));
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckSize("local_rope_cos", -1, inputs.local_rope_cos,
                  static_cast<int64_t>(seq_len) * layout.local_rotary_dim));
    LRT_TENSOR_RETURN_IF_ERROR(
        CheckSize("local_rope_sin", -1, inputs.local_rope_sin,
                  static_cast<int64_t>(seq_len) * layout.local_rotary_dim));
    flat.push_back(inputs.local_attention_mask);
    flat.push_back(inputs.local_rope_cos);
    flat.push_back(inputs.local_rope_sin);
  } else if (!inputs.local_attention_mask.empty() ||
             !inputs.local_rope_cos.empty() || !inputs.local_rope_sin.empty()) {
    return absl::InvalidArgumentError(
        "local attention inputs given for a layout without local attention "
        "inputs (local_rotary_dim == 0)");
  }
  if (layout.HasPerLayerInputs()) {
    LRT_TENSOR_RETURN_IF_ERROR(CheckSize(
        "per_layer_inputs", -1, inputs.per_layer_inputs,
        static_cast<int64_t>(seq_len) * layout.TotalPerLayerInputDim()));
    flat.push_back(inputs.per_layer_inputs);
  } else if (!inputs.per_layer_inputs.empty()) {
    return absl::InvalidArgumentError(
        "per_layer_inputs given for a layout without per-layer inputs "
        "(TotalPerLayerInputDim() == 0)");
  }
  if (cache_len == 0) return flat;
  if (inputs.key_caches.empty() && inputs.value_caches.empty() &&
      inputs.conv_states.empty() && inputs.recurrent_states.empty()) {
    return flat;
  }

  const int num_layers = layout.num_layers();
  for (const auto* list : {&inputs.key_caches, &inputs.value_caches,
                           &inputs.conv_states, &inputs.recurrent_states}) {
    if (static_cast<int>(list->size()) != num_layers) {
      return absl::InvalidArgumentError(
          absl::StrCat("per-layer inputs must have one entry per layer (",
                       num_layers, "), got ", list->size()));
    }
  }
  for (int l = 0; l < num_layers; ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (spec.IsNone()) {
      continue;
    }
    if (spec.IsKvCache()) {
      const int eff_len = spec.EffectiveCacheLen(cache_len);
      LRT_TENSOR_RETURN_IF_ERROR(CheckSize("key_cache", l, inputs.key_caches[l],
                                           spec.KvCacheSize(eff_len)));
      LRT_TENSOR_RETURN_IF_ERROR(CheckSize("value_cache", l,
                                           inputs.value_caches[l],
                                           spec.ValueCacheSize(eff_len)));
      flat.push_back(inputs.key_caches[l]);
      flat.push_back(inputs.value_caches[l]);
    } else {
      LRT_TENSOR_RETURN_IF_ERROR(CheckSize(
          "conv_state", l, inputs.conv_states[l], spec.ConvStateSize()));
      flat.push_back(inputs.conv_states[l]);
      if (spec.HasRecurrentState()) {
        LRT_TENSOR_RETURN_IF_ERROR(CheckSize("recurrent_state", l,
                                             inputs.recurrent_states[l],
                                             spec.RecurrentStateSize()));
        flat.push_back(inputs.recurrent_states[l]);
      }
    }
  }
  return flat;
}

absl::StatusOr<ForwardOutputs> UnflattenOutputs(
    const DecoderLayout& layout, std::vector<std::vector<float>> results) {
  const int num_layers = layout.num_layers();
  const int expected = layout.NumOutputs();
  if (static_cast<int>(results.size()) != expected) {
    return absl::InternalError(
        absl::StrCat("expected ", expected, " outputs, got ", results.size()));
  }
  ForwardOutputs outputs;
  outputs.logits = std::move(results[0]);
  for (auto* list : {&outputs.keys, &outputs.values, &outputs.conv_states,
                     &outputs.recurrent_states}) {
    list->resize(num_layers);
  }
  size_t next = 1;
  for (int l = 0; l < num_layers; ++l) {
    const LayerStateSpec& spec = layout.layers[l];
    if (spec.IsNone()) {
      continue;
    }
    if (spec.IsKvCache()) {
      outputs.keys[l] = std::move(results[next++]);
      outputs.values[l] = std::move(results[next++]);
    } else {
      outputs.conv_states[l] = std::move(results[next++]);
      if (spec.HasRecurrentState()) {
        outputs.recurrent_states[l] = std::move(results[next++]);
      }
    }
  }
  return outputs;
}

void DetachCompiledGraphProducers(absl::Span<const TensorHandle> outputs) {
  std::vector<std::shared_ptr<graph::TensorGroup>> stack;
  stack.reserve(outputs.size());
  absl::flat_hash_set<const graph::TensorGroup*> visited;
  for (const TensorHandle& out : outputs) {
    const std::shared_ptr<graph::TensorGroup>& group = out.GetRaw().group;
    if (group != nullptr && visited.insert(group.get()).second) {
      stack.push_back(group);
    }
  }
  while (!stack.empty()) {
    std::shared_ptr<graph::TensorGroup> group = std::move(stack.back());
    stack.pop_back();
    std::shared_ptr<graph::Operation> producer = std::move(group->producer);
    if (producer == nullptr) continue;
    for (const graph::Tensor& input : producer->inputs) {
      if (input.group != nullptr && visited.insert(input.group.get()).second) {
        stack.push_back(input.group);
      }
    }
    producer->inputs.clear();
  }
}

}  // namespace litert::tensor::models::common
