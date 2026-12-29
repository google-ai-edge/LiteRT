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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DECODE_ATTENTION_PLUGIN_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DECODE_ATTENTION_PLUGIN_H_

#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"

namespace litert::nvidia {

// Fused decode attention over full KV caches:
//   inputs  q [1, H, rows, D] (FP16 or BF16), k [1, H, S, D] FP16,
//           v [1, H, S, D] FP16, mask [1, 1, 1 or rows, S] bool
//   output  softmax(select(mask, q @ k^T, fill)) @ v as [1, H, rows, D] in
//           q's type.
// rows <= 16 and D in {128, 256, 512}; the products accumulate in FP32.
//
// A single-head cache (H == 1) of depth 512 also takes rows that are any
// multiple of 16 (decode, and prefill with 16 rows per prompt token) and a
// mask of rows / 16 or any other divisor of rows, whose row r % mask_rows
// applies to query row r. Those shapes run on tensor-core kernels that only
// read the keys some row can see (trtllm/global_attention.h). Several such
// heads run a launch each. Where every head's launch runs the tiled kernel
// (128 rows and more, trtllm/tiled_attention.h) and one launch of it for all
// the heads fits the workspace of a launch per head, the heads share that
// launch; LITERT_NVIDIA_TILED_ATTENTION_HEAD_BATCH=0 in the environment of
// the process keeps a launch per head.
//
// With `new_keys` the plugin attends to a cache followed by the keys of the
// chunk being prefilled, which are not in the cache yet:
//   inputs  q, k, v, mask [1, 1, mask_rows, S + n] bool,
//           k_new [1, H, n, D] FP16, v_new [1, H, n, D] FP16
// for the shapes of trtllm/tiled_attention.h (D 256 or 512, rows and
// mask_rows in multiples of 32768 / D, S a multiple of 16).
// With `int8_cache`, the key and value caches are per-tensor quantized INT8
// (Gemma 4 E4B) and the plugin dequantizes them; `new_keys` is then
// unsupported. INT8 caches of depth 512 whose value cache is stored
// [1, H, D, S] also take many rows (prefill): rows and mask_rows in multiples
// of 64 with S a multiple of 16 run on the tiled tensor-core kernel, which
// reads the quantized caches and only the keys some row can see
// (trtllm/tiled_attention.h).
// With `window` != 0 (INT8 caches only, a multiple of 16) the plugin takes
// a fifth input, the window's start (int32 [1], a multiple of 16), and
// attends over `window` keys of the full caches and mask from there.
// With `row_tokens` != 0 (FP16 caches of depth 512) the rows are row_tokens
// tokens of rows / row_tokens query heads per KV head (row = head *
// row_tokens + token; 1, 2, 4, 8 or 16 query heads, any number of tokens)
// and the mask has row_tokens rows or 1: one launch of the tensor-core
// kernel for the KV heads, which reads each cache once
// (LiteRtNvidiaLaunchGlobalAttentionHeads in trtllm/global_attention.h). Its
// workspace is that of the 16-row launches such tokens used to take.
// `row_tokens` != 0 also takes `int8_cache` caches of depth 512 as the model
// stores them (k [1, H, S, D], v [1, H, D, S]; not value rows, `window` or
// `new_keys`), for at most 16 tokens and S a multiple of 16: the same launch
// with the cache bytes as its tensor-core operands, which reads each
// quantized cache once (LiteRtNvidiaLaunchGlobalAttentionHeadsInt8), in the
// workspace of the FP16 launch. A row that sees no key gets the average of
// all values there, as from the FP16 launch.
// With `has_rel_bias`, `has_sink`, or `has_pos` (FP16 caches only, mutually
// exclusive with `new_keys`, `int8_cache`, and `row_tokens`) the plugin
// accepts optional trailing inputs in fixed order after `mask`:
//   - Decode mode (`rows <= 16`, `D in {128, 256, 512}`, `pos` [1]):
//     `rel_bias` [1, H, rows, rel_len], `sink` [1, H, rows, 1], `pos` [1].
//   - Prefill tiled mode (`rows > 16` or `pos` [tokens] with `tokens > 1`,
//     `D == 128`, `rows % tokens == 0`, 0 bytes workspace):
//     `rel_bias` [1, tokens, H * (rows / tokens), rel_len],
//     `sink` [1, H, rows, 1], `pos` [tokens] int32.
//   In both modes `pos` is required when `has_rel_bias` or `window != 0` is
//   set; with `window != 0`, keys outside
//   `[max(0, pos[t] - window + 1), min(S, max(0, pos[t] + 1)))` are skipped
//   before reading the caches or bias table.
//   With `bounds_mask` (prefill tiled mode only), input 3 is an INT32
//   `[tokens + 1, 2]` device bounds table (`[lo, hi)` per token row plus a
//   trailing 64-bit little-endian fallback device pointer to a full bool mask)
//   instead of a 4D BOOL `[1, 1, tokens, S]` mask.
nvinfer1::IPluginV3* CreateDecodeAttentionPlugin(
    float fill, bool new_keys = false,
    const LiteRtNvidiaInt8CacheParams* int8_cache = nullptr, int32_t window = 0,
    int32_t row_tokens = 0, bool has_rel_bias = false, bool has_sink = false,
    bool has_pos = false, bool bounds_mask = false) noexcept;

// Whether the KV heads of a block that runs the tiled kernel share one launch
// where they can: 1 yes, 0 no, -1 (the initial state) what
// LITERT_NVIDIA_TILED_ATTENTION_HEAD_BATCH said when the first launch asked
// (default on). For tests and measurements.
void SetDecodeAttentionTiledHeadBatch(int32_t enabled) noexcept;

// Referenced by the dispatch library so the creator's registration object is
// retained when linking the shared library used for engine deserialization.
void EnsureDecodeAttentionPluginRegistered() noexcept;

}  // namespace litert::nvidia

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_COMPILER_DECODE_ATTENTION_PLUGIN_H_
