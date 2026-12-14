// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_block.h"
#include "litert/vendors/nvidia/trtllm/gated_delta_net.h"

namespace litert::nvidia {

// Qwen 3.5's gated_delta_update custom op as one plugin
// (trtllm/gated_delta.h):
//   inputs  q, k FP32 [1, key_heads, n, key_dim], v FP32 [1, heads, n,
//           value_dim], beta, g FP32 [1, heads, n], state FP32 [1, heads,
//           key_dim, value_dim], then INT32 valid length (a scalar) when
//           has_valid_len
//   outputs out FP32 [1, heads, n, value_dim], state' FP32 like state
// The runtime binds the state's input and output to one buffer; the kernel
// updates it in place safely.
nvinfer1::IPluginV3* CreateGatedDeltaUpdatePlugin(int32_t heads,
                                                  int32_t key_heads,
                                                  int32_t key_dim,
                                                  int32_t value_dim,
                                                  bool has_valid_len) noexcept;

// The odml.short_conv_step composite as one plugin:
//   inputs  x FP32 [1, n, channels], state FP32 [1, channels, taps - 1],
//           weight FP32 [channels, 1, taps], optional dynamic lag-indexed
//           weights FP32 [1, n, num_heads * taps] when num_heads > 0, then
//           INT32 valid length (a scalar) when has_valid_len
//   outputs y FP32 [1, n, channels], state' FP32 like state, followed by
//           `num_row_state_steps` FP32 outputs shaped like state.
// With channels_last the state is [1, taps - 1, channels] and the weight
// [1, taps, channels]. When residual_scale > 0, y = (conv + x) *
// residual_scale.
nvinfer1::IPluginV3* CreateShortConvPlugin(
    int32_t channels, int32_t taps, bool silu, bool has_valid_len,
    bool channels_last, float residual_scale = 0.0f, int32_t num_heads = 0,
    const int32_t* row_state_steps = nullptr,
    int32_t num_row_state_steps = 0) noexcept;

// A whole gated DeltaNet layer between its in-projections and its output
// projection (trtllm/gated_delta_net.h; params.tokens is the runtime's):
//   inputs  proj BF16 [.., n, proj_stride], conv state FP32 [1, C, taps - 1],
//           state FP32 [1, value_heads, head_dim, head_dim], the layer's FP32
//           constants, then INT32 valid length (a scalar) when has_valid_len
//   outputs BF16 [.., n, value_heads * head_dim], conv state' and state'
// The runtime binds each state's input and output to one buffer.
nvinfer1::IPluginV3* CreateGatedDeltaNetPlugin(
    const LiteRtNvidiaGatedDeltaNetParams& params, bool has_valid_len) noexcept;

// The odml.gated_delta_block composite as one plugin
// (trtllm/gated_delta_block.h; params.tokens is the runtime's):
//   inputs  conv_out FP32 [.., n, 2 * key_heads * key_dim + value_heads *
//           value_dim], zba FP32 [.., n, value_heads * (value_dim + 2)], the
//           FP32 constants (a_log and dt_bias [value_heads] each, then
//           norm_weight [value_dim]), state FP32 [1, value_heads, key_dim,
//           value_dim], then the FP32 mask [.., n] when has_mask
//   outputs FP32 [.., n, value_heads * value_dim], state' FP32 like state
// The runtime binds the state's input and output to one buffer.
nvinfer1::IPluginV3* CreateGatedDeltaBlockPlugin(
    const LiteRtNvidiaGatedDeltaBlockParams& params, bool has_mask) noexcept;

// Fused odml.short_conv_step + odml.gated_delta_block reading BF16 projection
// rows directly and writing BF16 (trtllm/gated_delta_block.h;
// params.block.tokens is the runtime's):
//   split_proj == false:
//     inputs  proj BF16 [.., n, proj_stride], conv_state FP32,
//             conv_weight FP32, block constants FP32 (a_log, dt_bias,
//             norm_weight), state FP32, then optional INT32 valid_len
//             (when has_valid_len), then optional FP32 mask (when has_mask)
//   split_proj == true:
//     inputs  conv_proj BF16 [.., n, C], zba_proj BF16 [.., n, Z], conv_state,
//             conv_weight, constants, state, optional valid_len, optional mask
//   outputs out BF16 [.., n, value_heads * value_dim], conv_state' FP32 like
//           conv_state, state' FP32 like state, followed by
//           `num_conv_row_steps` FP32 outputs shaped like conv_state and
//           `num_rec_row_steps` FP32 outputs shaped like state.
// The runtime binds each primary state's input and output to one buffer.
nvinfer1::IPluginV3* CreateFusedGatedDeltaBlockPlugin(
    const LiteRtNvidiaFusedGatedDeltaBlockParams& params, bool has_valid_len,
    bool has_mask, bool split_proj = false,
    const int32_t* conv_row_steps = nullptr, int32_t num_conv_row_steps = 0,
    const int32_t* rec_row_steps = nullptr,
    int32_t num_rec_row_steps = 0) noexcept;

// Referenced by the dispatch library so the creators' registration objects
// are retained when linking the shared library used for engine
// deserialization.
void EnsureGatedDeltaPluginsRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_GATED_DELTA_PLUGIN_H_
