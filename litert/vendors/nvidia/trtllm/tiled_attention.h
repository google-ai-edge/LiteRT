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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_TILED_ATTENTION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_TILED_ATTENTION_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"

// Tensor-core attention for prefill: many query rows against the keys of a KV
// cache followed by the keys of the chunk being prefilled,
//   scores[h][r][j] = q[h][r] . key[h][j]    (scores where the mask is false
//                                             become `fill`)
//   out[h][r]       = softmax_j(scores[h][r]) . value[h]
// q and out are [heads, rows, depth] in FP16 (`q_bf16` false) or BF16. Keys
// [0, cache_len) are the rows of k and v ([heads, cache_len, depth] FP16), keys
// [cache_len, cache_len + new_len) those of k_new and v_new ([heads, new_len,
// depth] FP16; new_len may be 0). mask is [mask_rows, cache_len + new_len]
// bool, or null when every key is visible; query row r of every head uses
// mask row r % mask_rows.
//
// A block owns 32768 / depth query rows of one head and walks the keys in
// tiles of 16 with an online softmax, so no [rows, keys] tensor is
// materialized. It stages each tile of K, then V, in shared memory and skips
// the tiles none of its rows can see. Keys no row can see must therefore not
// matter to the result, which holds when exp(fill - max score) underflows (any
// customary mask fill does); a row that sees no key at all still gets the
// softmax over all keys. Both score and value products accumulate in FP32;
// probabilities are stored in FP16 scaled by 2^14 so small weights retain
// dynamic range.
struct LiteRtNvidiaAttentionShape {
  int32_t heads;
  int32_t rows;  // per head
  int32_t mask_rows;
  int32_t depth;
  int32_t cache_len;
  int32_t new_len;
};

// Depth 256 or 512, rows and mask_rows multiples of 32768 / depth, mask_rows
// a divisor of rows, cache_len a multiple of 16 when new_len > 0, and at most
// 262144 keys.
extern "C" bool LiteRtNvidiaTiledAttentionSupports(
    const LiteRtNvidiaAttentionShape* shape);

// Whether the current device can run the kernels (compute capability 8.0 or
// newer with about 100 KB of shared memory per block).
extern "C" bool LiteRtNvidiaTiledAttentionAvailable();

// Depends only on the shape.
extern "C" size_t LiteRtNvidiaTiledAttentionWorkspaceBytes(
    const LiteRtNvidiaAttentionShape* shape);

extern "C" cudaError_t LiteRtNvidiaLaunchTiledAttention(
    const LiteRtNvidiaAttentionShape* shape, const void* q, bool q_bf16,
    const void* k, const void* v, const void* k_new, const void* v_new,
    const bool* mask, float fill, void* out, void* workspace,
    cudaStream_t stream);

// The same attention over INT8 per-tensor quantized caches as the model
// stores them (the global layers of Gemma 4 E2B and E4B, whose prefill reads
// the caches after their update): k is [heads, cache_len, depth] INT8, v is
// [heads, depth, cache_len] INT8 (params->value_columns), there are no new
// keys and the mask is required. A block dequantizes each tile to FP16 as it
// stages it, so no FP16 copy of the caches exists and, as above, only the
// tiles some row of the block can see are read: the attention costs the keys
// present, not the length of the caches.
//
// A row that sees no key (a padded prompt row) gets the average of all
// values, which is what the softmax over equal scores is, from one pass over
// the value cache rather than from a visit of every tile by its block; with a
// `fill` of -inf it gets zero.
//
// Depth 512, new_len 0, and cache_len a multiple of 16 besides the conditions
// of LiteRtNvidiaTiledAttentionSupports.
extern "C" bool LiteRtNvidiaTiledAttentionInt8Supports(
    const LiteRtNvidiaAttentionShape* shape);

// Depends only on the shape.
extern "C" size_t LiteRtNvidiaTiledAttentionInt8WorkspaceBytes(
    const LiteRtNvidiaAttentionShape* shape);

extern "C" cudaError_t LiteRtNvidiaLaunchTiledAttentionInt8(
    const LiteRtNvidiaAttentionShape* shape, const void* q, bool q_bf16,
    const void* k, const void* v, const LiteRtNvidiaInt8CacheParams* params,
    const bool* mask, float fill, void* out, void* workspace,
    cudaStream_t stream);

// The same attention with a quantized query over the quantized caches of
// LiteRtNvidiaQuantAttentionParams (decode_attention.h), in prefill: q
// [heads, rows, depth] FP16 holds the dequantized INT8 query
// (LiteRtNvidiaLaunchQuantizeQuery in quant_cache.h), k and v are the caches
// as stored (INT8, or INT4 two per byte when params->cache_bits is 4), and
// k_new and v_new are the INT8 rows [heads, new_len, depth] of the chunk's
// keys and values (LiteRtNvidiaLaunchQuantizeRows), with the scales of the
// cache, or null when new_len is 0. out is FP16 (`out_bf16` false) or BF16
// (`out_bf16` true), and the mask is required. A block dequantizes each tile
// to FP16 as it stages it and reads only the tiles some row of the block can
// see. A row that sees no key gets zero, whatever the fill: the graphs replace
// it, or never read it.
//
// Depth 256 and cache_len a multiple of 16 besides the conditions of
// LiteRtNvidiaTiledAttentionSupports.
extern "C" bool LiteRtNvidiaTiledQuantAttentionSupports(
    const LiteRtNvidiaAttentionShape* shape, int32_t cache_bits);

// Depends only on the shape.
extern "C" size_t LiteRtNvidiaTiledQuantAttentionWorkspaceBytes(
    const LiteRtNvidiaAttentionShape* shape);

extern "C" cudaError_t LiteRtNvidiaLaunchTiledQuantAttention(
    const LiteRtNvidiaAttentionShape* shape,
    const LiteRtNvidiaQuantAttentionParams* params, const void* q,
    const void* k, const void* v, const void* k_new, const void* v_new,
    const bool* mask, float fill, void* out, bool out_bf16, void* workspace,
    cudaStream_t stream);

// Overrides LITERT_NVIDIA_TILED_ATTN_FAST_MASK for tests: 0 disables the
// vectorized row-bitmap path, > 0 enables it, < 0 restores the environment
// variable (default on).
extern "C" void LiteRtNvidiaSetTiledAttnFastMask(int32_t enabled);

// Overrides LITERT_NVIDIA_TILED_ATTN_FAST_BLOCK_MASK for tests: 0 disables the
// batched block-bitmap reduction kernel, > 0 enables it, < 0 restores the
// environment variable (default on, bit-identical to the legacy path).
extern "C" void LiteRtNvidiaSetTiledAttnFastBlockMask(int32_t enabled);
extern "C" bool LiteRtNvidiaTiledAttnFastBlockMaskEnabled();

// Overrides LITERT_NVIDIA_TILED_ATTN_REG_STAGE for tests: 0 disables the
// register-staged FP16 tile loader, > 0 enables it, < 0 restores the
// environment variable (default on, bit-identical to the legacy path).
extern "C" void LiteRtNvidiaSetTiledAttnRegStage(int32_t enabled);
extern "C" bool LiteRtNvidiaTiledAttnRegStageEnabled();

// Overrides LITERT_NVIDIA_TILED_ATTN_LPT_ORDER for tests: 0 starts the blocks
// of a launch in ascending row order, > 0 starts the last block of every mask
// period first (the one that sees the most keys under a causal mask, so the
// longest blocks of a launch that fills the device more than once run first),
// < 0 restores the environment variable (default on, bit-identical to the
// ascending order).
extern "C" void LiteRtNvidiaSetTiledAttnLptOrder(int32_t enabled);
extern "C" bool LiteRtNvidiaTiledAttnLptOrderEnabled();

// Optional per-token relative-position bias table, softmax sink logit, and
// dynamic sliding-window position vector for tiled depth-128 prefill attention:
//   q        [1, heads, group * tokens, 128] FP16 or BF16 (head-major:
//            row = g * tokens + t)
//   k, v     [1, heads, seq, 128] FP16
//   mask     [1, 1, tokens, seq] bool (or null; token t = row % tokens)
//   rel_bias [1, tokens, heads * group, rel_len] in q's type (optional; adds
//            rel_bias[t, h * group + g, pos[t] - j] when 0 <= pos[t] - j <
//            rel_len)
//   sink     [1, heads, group * tokens, 1] in q's type (optional)
//   pos      [tokens] int32 device pointer (required when rel_bias != null or
//            window > 0)
//   out      [1, heads, group * tokens, 128] in q's type
// Workspace size is given by LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes
// (0 bytes when Split-K is not used).
struct LiteRtNvidiaPrefillBiasParams {
  const void* rel_bias;
  int32_t rel_len;
  const void* sink;
  const int32_t* pos;
  int32_t window;
};

extern "C" bool LiteRtNvidiaPrefillBiasAttentionSupports(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t depth, int32_t seq);

// Split-K factor for depth-128 prefill attention: returns
// clamp(256 / (ceil(rows / 64) * heads), 1, 4) when supported,
// ceil(rows / 64) * heads < 256, and seq >= 8192; otherwise 1.
extern "C" int32_t LiteRtNvidiaPrefillBiasAttentionSplits(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t seq, int32_t depth);

// Depends only on the shape (invariant across runtime kill switches so one
// compiled engine supports instant LITERT_NVIDIA_PREFILL_SPLIT_K=0 fallback).
extern "C" size_t LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t seq, int32_t depth);

// Overrides LITERT_NVIDIA_PREFILL_SPLIT_K for tests: 0 disables Split-K,
// > 0 forces enabled, < 0 restores the environment variable (default on).
extern "C" void LiteRtNvidiaSetPrefillBiasAttentionSplitK(int32_t enabled);

// Overrides LITERT_NVIDIA_PREFILL_128ROW for tests: 0 disables the 128-row
// wide prefill CTA tile, > 0 forces enabled, < 0 restores the environment
// variable (default on).
extern "C" void LiteRtNvidiaSetPrefillBiasAttention128Row(int32_t enabled);

// Overrides LITERT_NVIDIA_PREFILL_LPT_ORDER for tests: 0 starts the blocks of
// a launch without Split-K in ascending row order, > 0 starts the last block
// of every mask period first (the one that sees the most keys under a causal
// mask), < 0 restores the environment variable (default on, bit-identical to
// the ascending order). Launches of 128-row blocks under a bool mask keep the
// ascending order either way.
extern "C" void LiteRtNvidiaSetPrefillBiasAttentionLptOrder(int32_t enabled);

extern "C" cudaError_t LiteRtNvidiaLaunchPrefillBiasAttention(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t heads, int32_t rows, int32_t seq, int32_t depth,
    float fill, const LiteRtNvidiaPrefillBiasParams* bias, void* out,
    cudaStream_t stream, void* workspace = nullptr);

// Same as LiteRtNvidiaLaunchPrefillBiasAttention, taking a compact INT32
// [mask_rows + 1, 2] device bounds table instead of a full [mask_rows, seq]
// bool mask:
//  - Rows 0..mask_rows - 1 hold per-row half-open [lo, hi) visible key
//    intervals (empty when lo >= hi).
//  - Row mask_rows holds a 64-bit little-endian fallback device pointer to a
//    full [mask_rows, seq] bool mask (0 on the fast path; non-zero when a mask
//    has disjoint intervals or non-boolean bytes).
extern "C" cudaError_t LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
    const void* q, bool q_bf16, const void* k, const void* v,
    const int32_t* mask_bounds, int32_t mask_rows, int32_t heads, int32_t rows,
    int32_t seq, int32_t depth, float fill,
    const LiteRtNvidiaPrefillBiasParams* bias, void* out, cudaStream_t stream,
    void* workspace = nullptr);
#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_TILED_ATTENTION_H_
