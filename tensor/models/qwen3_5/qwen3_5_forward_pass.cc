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

#include "tensor/models/qwen3_5/qwen3_5_forward_pass.h"

#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/qwen3_5/qwen3_5_config.h"

namespace litert::tensor::models::qwen3_5 {

common::DecoderLayout DecoderLayoutOf(const Config& config) {
  common::DecoderLayout layout;
  layout.hidden_size = config.hidden_size;
  layout.vocab_size = config.vocab_size;
  layout.rotary_dim = config.RotaryDim();
  layout.rope_theta = config.rope_theta;
  layout.layers.reserve(config.num_hidden_layers);
  for (int l = 0; l < config.num_hidden_layers; ++l) {
    if (config.GetLayerType(l) == LayerType::kFullAttention) {
      layout.layers.push_back(common::LayerStateSpec::KvCache(
          config.num_key_value_heads, config.head_dim));
    } else {
      layout.layers.push_back(common::LayerStateSpec::ConvRecurrent(
          {config.linear_conv_kernel_dim - 1, config.LinearConvDim()},
          {config.linear_num_value_heads, config.linear_key_head_dim,
           config.linear_value_head_dim}));
    }
  }
  return layout;
}

}  // namespace litert::tensor::models::qwen3_5
