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

#include "tensor/models/gemma4/gemma4_forward_pass.h"

#include <utility>

#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/gemma4/gemma4_config.h"

namespace litert::tensor::models::gemma4 {

common::DecoderLayout DecoderLayoutOf(const Config& config) {
  common::DecoderLayout layout;
  layout.hidden_size = config.hidden_size;
  layout.vocab_size = config.vocab_size;
  layout.rotary_dim = config.global_head_dim;
  layout.rope_theta = config.global_rope_theta;
  layout.rope_proportion = config.global_partial_rotary_factor;
  if (config.NumLayersOfType(LayerType::kLocalAttention) > 0) {
    layout.local_rotary_dim = config.head_dim;
    layout.local_rope_theta = config.local_rope_theta;
    layout.local_rope_proportion = 1.0f;
    layout.local_sliding_window = config.sliding_window;
  }
  layout.per_layer_input_dim = config.hidden_size_per_layer_input;
  layout.layers.reserve(config.num_hidden_layers);
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    if (config.IsKvSharedLayer(l)) {
      layout.layers.push_back(common::LayerStateSpec::None());
    } else {
      common::LayerStateSpec spec = common::LayerStateSpec::KvCache(
          config.LayerNumKvHeads(l), config.LayerHeadDim(l),
          config.LayerSlidingWindow(l));
      spec.ring_buffer_spare_slot = (spec.sliding_window > 0);
      layout.layers.push_back(std::move(spec));
    }
  }
  return layout;
}

}  // namespace litert::tensor::models::gemma4
