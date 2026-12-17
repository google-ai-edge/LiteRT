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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QSA_ATTENTION_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QSA_ATTENTION_PLUGIN_H_

#include <cstdint>

#include "NvInferRuntime.h"

namespace litert::nvidia {

// Summarizes each row of a QSA mask [1, 1, S, mask_len] (BOOL or FP32) into
// [1, S, 4] INT32 {lo, hi, is_interval, 0} once per chunk so downstream QSA
// plugins avoid repeated full-mask reads on interval rows.
nvinfer1::IPluginV3* CreateQsaMaskRowsPlugin() noexcept;

// odml.qsa_indexer_update as one plugin (trtllm/qsa_indexer.h):
//   inputs  q_idx [1, S, H_idx, D_idx] and k_idx_new [1, S, D_idx] (FP32,
//           FP16 or BF16, both alike), ring [1, 4, D_idx] and pool
//           [1, max_blocks, D_idx] (FP32 or FP16, both alike), k_norm_weight
//           [D_idx], block_cos and block_sin [1, max_blocks, rotary_dim]
//           (FP32), start_pos (INT32, one value), mask [1, 1, S, mask_len]
//           (BOOL, or FP32 additive), and optional trailing mask_rows
//           [1, S, 4] INT32 when `has_mask_rows` is true
//   outputs topk [1, S, block_topk] INT32, ring' and pool' like ring and pool
// The runtime binds ring and ring', pool and pool' to one buffer each, and the
// plugin updates them in place; given separate buffers it first copies the
// state into the outputs.
nvinfer1::IPluginV3* CreateQsaIndexerPlugin(
    int32_t block_topk, float rms_norm_eps, float scale,
    bool has_mask_rows = false) noexcept;

// odml.sparse_sdpa_transposed as one plugin (trtllm/qsa_sparse_attention.h):
//   inputs  q [1, H_q, S, D] (FP32, FP16 or BF16), k [1, H_kv, L, D] (FP16
//           or FP32), v of k's type, [1, H_kv, L, D] or, with value_columns,
//           [1, H_kv, D, L], topk [1, S, block_topk] INT32, mask [1, 1, S, L]
//           (BOOL, or FP32 where 0 sees the key), and optional trailing
//           mask_rows [1, S, 4] INT32 when `has_mask_rows` is true
//   output  [1, S, H_q, D] in q's type (or `out_type` when non-zero:
//           1 = FP32, 2 = FP16, 3 = BF16; see kLiteRtNvidiaQsaType*)
// With k_scale and v_scale (both positive) k and v are INT8 tensors of
// symmetric per-tensor quantization instead, read as they are: a key is
// k_scale times its value, a value v_scale times its. When int8_tiled is
// non-zero (with INT8 caches held as rows, i.e. !value_columns), multi-row
// steps run on the tensor-core tile path (1 = single-pass FP16 weights,
// 2 = high-precision split weights and native BF16 tensor cores for BF16
// queries); the mode is serialized so deserialized engines always run the plan
// their workspace was sized for. When `q_round_type` is non-zero (1 = FP32,
// 2 = FP16, 3 = BF16), the plugin accepts BF16 queries directly and matches a
// folded cast to that type bit for bit. Null for invalid scales or type codes.
nvinfer1::IPluginV3* CreateQsaAttentionPlugin(
    float scale, bool value_columns, float k_scale = 0.0f, float v_scale = 0.0f,
    int32_t int8_tiled = 0, bool has_mask_rows = false, int32_t out_type = 0,
    int32_t q_round_type = 0) noexcept;

// Referenced by the dispatch library so the creators' registration objects
// are retained when linking the shared library used for engine
// deserialization.
void EnsureQsaPluginsRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_QSA_ATTENTION_PLUGIN_H_
