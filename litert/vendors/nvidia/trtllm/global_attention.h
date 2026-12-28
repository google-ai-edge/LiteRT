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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GLOBAL_ATTENTION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GLOBAL_ATTENTION_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"

// Tensor-core attention over a single-head KV cache (Gemma 4 global layers),
// for decode (16 query rows) and prefill (16 rows per prompt token):
//   scores[r][j] = q[r] . k[j]              (scores where the mask is false
//                                            become `fill`)
//   out[r]       = softmax_j(scores[r]) . v
// q and out are [rows, depth] in FP16 (`q_bf16` false) or BF16, k and v are
// [seq, depth] FP16, and mask is [mask_rows, seq] bool. Query row r uses mask
// row r % mask_rows, which is the row order of `mask_rows` tokens times
// rows / mask_rows query heads flattened head-major.
//
// Only the keys some query row can see are read: a first launch summarizes
// the mask, and the attention blocks skip what no row of theirs sees. Keys no
// row can see must therefore not matter to the result, which holds when
// exp(fill - max score) underflows (any customary mask fill does); rows that
// see no key at all still get the softmax over the whole sequence. The softmax
// runs online, so no [rows, seq] tensor is materialized.
//
// Decode shapes run on a kernel that reads every key and value once, straight
// into tensor-core operands that accumulate in FP32. 128 rows or more in
// multiples of 64, with mask_rows a multiple of 64, run on the kernels of
// tiled_attention.h where the device supports them.
//
// Supports depth 512 and rows a multiple of 16 that mask_rows divides.
// `workspace` needs LiteRtNvidiaGlobalAttentionWorkspaceBytes() bytes, which
// depends only on the shapes. Requires compute capability 8.0 or newer.
extern "C" bool LiteRtNvidiaGlobalAttentionSupports(int32_t rows,
                                                    int32_t mask_rows,
                                                    int32_t depth);

extern "C" size_t LiteRtNvidiaGlobalAttentionWorkspaceBytes(int32_t rows,
                                                            int32_t mask_rows,
                                                            int32_t seq,
                                                            int32_t depth);

extern "C" cudaError_t LiteRtNvidiaLaunchGlobalAttention(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t rows, int32_t seq, int32_t depth, float fill,
    void* out, void* workspace, cudaStream_t stream);

// Whether a LiteRtNvidiaLaunchGlobalAttention launch of these rows with a
// mask runs on the kernels of tiled_attention.h on the current device (128
// rows or more that those kernels take, on a device that runs them), where a
// launch of LiteRtNvidiaLaunchTiledAttention over several such heads computes
// what a launch per head does.
extern "C" bool LiteRtNvidiaGlobalAttentionRunsTiled(int32_t rows,
                                                     int32_t mask_rows,
                                                     int32_t seq);

// The same attention for a few tokens of several query heads whose rows
// exceed 16 (Gemma 4 26B's verify step: 8 query heads per KV head): q and out
// are [rows, depth] with row = head * tokens + token, and the mask has
// `tokens` rows (one per token) or 1. The 16 / heads tokens that fill 16
// rows form a row tile, and every row tile gets, bit for bit, the result of
// a LiteRtNvidiaLaunchGlobalAttention launch over its 16 rows alone (rows
// ordered head * (16 / heads) + token, each with its token's mask row).
// Such launches read the whole cache once each; here two row tiles share
// every key and value a block reads, which halves the traffic of a long
// cache, and row tiles that come in threes (six tokens of eight query heads)
// share them three to a block, one read of the cache for the three, on
// devices that grant such a block its shared memory (62 KB).
// LITERT_NVIDIA_GLOBAL_ATTENTION_THREE_TILES=0 in the environment of the
// process keeps the blocks of two, with the same results.
// LITERT_NVIDIA_GLOBAL_ATTENTION_HIGH_PRECISION=0 reverts the streaming
// kernel's dual-half probability accumulation and exact expf to single-half
// probabilities and fast __expf.
//
// Supports depth 512, rows / tokens query heads in {1, 2, 4, 8, 16} and
// tokens a multiple of 16 / heads. `workspace` needs
// LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes() bytes.
extern "C" bool LiteRtNvidiaGlobalAttentionTokensSupports(int32_t rows,
                                                          int32_t tokens,
                                                          int32_t mask_rows,
                                                          int32_t depth);

extern "C" size_t LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(
    int32_t rows, int32_t tokens, int32_t mask_rows, int32_t seq,
    int32_t depth);

extern "C" cudaError_t LiteRtNvidiaLaunchGlobalAttentionTokens(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t tokens, int32_t rows, int32_t seq, int32_t depth,
    float fill, void* out, void* workspace, cudaStream_t stream);

// Whether the token launch's blocks own three row tiles where they can: 1
// yes, 0 no, -1 (the initial state) what
// LITERT_NVIDIA_GLOBAL_ATTENTION_THREE_TILES said when the first launch asked.
// The call also forgets what the devices answered when asked for such blocks:
// the next launch on a device asks it again. For tests and measurements; the
// results are the same either way.
extern "C" void LiteRtNvidiaSetGlobalAttentionThreeTiles(int32_t enabled);

// Whether the streaming kernel uses dual-half (hi + lo) probability
// accumulation and exact expf: 1 yes, 0 no, -1 (the initial state) what
// LITERT_NVIDIA_GLOBAL_ATTENTION_HIGH_PRECISION said when the first launch
// asked (default on). Resets cached per-device three-tile grants. For tests.
extern "C" void LiteRtNvidiaSetGlobalAttentionHighPrecision(int32_t enabled);

// The row tiles a block of LiteRtNvidiaLaunchGlobalAttentionTokens owns for
// these rows and tokens on the current device, which reads the cache once
// per that many: 1 (a single row tile), 2 or 3; 0 for shapes the launch does
// not take.
extern "C" int32_t LiteRtNvidiaGlobalAttentionTokensBlockTiles(int32_t rows,
                                                               int32_t tokens,
                                                               bool q_bf16);

// The token attention for the KV heads of a block in one launch, and for any
// number of tokens (Gemma 4 26B's verify step: five tokens of eight query
// heads over each of two KV heads): q and out are [kv_heads, rows, depth]
// with row = query head * tokens + token, k and v are [kv_heads, seq, depth],
// and the mask, shared by the heads, has `tokens` rows or 1. The tokens that
// do not fill 16 rows are padded with copies of the last one, computed and
// not written.
//
// A block owns three row tiles of a KV head and one multiprocessor, and
// reads each key and value once for its rows: one read of every cache per
// launch, whatever the tokens. The heads' blocks share the launch, so the
// launches of the mask summary and of the merge are one each, and the splits
// are a full wave of the device's multiprocessors over all the heads. The
// softmax and the two products are those of
// LiteRtNvidiaLaunchGlobalAttentionTokens (FP32 online softmax and sums,
// LITERT_NVIDIA_GLOBAL_ATTENTION_HIGH_PRECISION); the results differ from
// that launch's only by the order in which the splits' partial sums are
// added, that is, by the split count.
//
// Switches, read from the environment of the process when a launch first
// asks, all on unless the variable is "0":
//  - LITERT_NVIDIA_GLOBAL_ATTENTION_WIDE=0: token counts that
//    LiteRtNvidiaGlobalAttentionTokensSupports takes run as one
//    LiteRtNvidiaLaunchGlobalAttentionTokens launch per KV head, with its
//    bits. Other token counts have no other kernel and are not affected.
//  - LITERT_NVIDIA_GLOBAL_ATTENTION_HEAD_BATCH=0: one launch per KV head with
//    the same split count, and so the same bits.
//  - LITERT_NVIDIA_GLOBAL_ATTENTION_SPLITS=<n>: asks for n splits (for
//    measurements; the launch takes at most what its workspace holds).
//
// Supports depth 512, rows / tokens query heads in {1, 2, 4, 8, 16}, any
// tokens, and mask_rows 1 or tokens. `workspace` needs
// LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes() bytes, which depends only
// on the shapes and not on kv_heads: for tokens that fill their row tiles it
// is LiteRtNvidiaGlobalAttentionTokensWorkspaceBytes(), so a workspace sized
// for one head's token launch serves the launch of all the heads. Requires
// compute capability 8.0 or newer and 62 KB of shared memory per block; a
// device without them returns cudaErrorNotSupported for token counts that
// LiteRtNvidiaGlobalAttentionTokensSupports does not take.
extern "C" bool LiteRtNvidiaGlobalAttentionHeadsSupports(int32_t kv_heads,
                                                         int32_t rows,
                                                         int32_t tokens,
                                                         int32_t mask_rows,
                                                         int32_t depth);

extern "C" size_t LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t mask_rows,
    int32_t seq, int32_t depth);

extern "C" cudaError_t LiteRtNvidiaLaunchGlobalAttentionHeads(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t tokens, int32_t kv_heads, int32_t rows,
    int32_t seq, int32_t depth, float fill, void* out, void* workspace,
    cudaStream_t stream);

// The split count of a LiteRtNvidiaLaunchGlobalAttentionHeads launch of
// these shapes on the current device: every block walks one key tile in that
// many. 0 for shapes the launch does not take and for launches that run as
// LiteRtNvidiaLaunchGlobalAttentionTokens ones. For tests and measurements.
extern "C" int32_t LiteRtNvidiaGlobalAttentionHeadsSplits(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t seq, bool q_bf16);

// Overrides of the switches above, for tests and measurements: 1 on, 0 off,
// -1 (the initial state) what the environment said when the first launch
// asked. LiteRtNvidiaSetGlobalAttentionWide also forgets what the devices
// answered when asked for the blocks' shared memory: the next launch on a
// device asks it again.
extern "C" void LiteRtNvidiaSetGlobalAttentionWide(int32_t enabled);
extern "C" void LiteRtNvidiaSetGlobalAttentionHeadBatch(int32_t enabled);

// The split count LiteRtNvidiaLaunchGlobalAttentionHeads is asked for: a
// positive count, 0 for the launch's own, -1 (the initial state) what
// LITERT_NVIDIA_GLOBAL_ATTENTION_SPLITS said when the first launch asked.
extern "C" void LiteRtNvidiaSetGlobalAttentionSplits(int32_t splits);

// The launch of the KV heads' tokens over INT8 per-tensor quantized caches as
// the model stores them (the verify step of a model whose global layers keep
// INT8 caches): k is [kv_heads, seq, depth] INT8 and v is [kv_heads, depth,
// seq] INT8 (params->value_columns), real = (quantized - zero_point) * scale.
// q, out, the rows (row = query head * tokens + token) and the mask are those
// of LiteRtNvidiaLaunchGlobalAttentionHeads; the mask is required:
//   scores[h][r][j] = k_scale * (q[h][r] . (k[h][j] - k_zero))
//                                           (scores where the mask is false
//                                            become `fill`)
//   out[h][r]       = v_scale * (softmax_j(scores[h][r]) . (v[h] - v_zero))
// with k_zero and v_zero the caches' zero points.
//
// The blocks are those of LiteRtNvidiaLaunchGlobalAttentionHeads (three row
// tiles of a KV head and one multiprocessor each, the same splits, mask
// summary and merge), with the cache bytes as their tensor-core operands: a
// byte enters a product as the FP16 value of quantized - zero_point, which is
// exact, the key scale multiplies the FP32 scores and the value scale the
// FP32 sums, so no dequantized copy of a cache exists and no value is rounded
// to FP16. A block reads every key and value byte of the key tiles it visits
// once for its rows: one read of every cache per launch for up to three row
// tiles (48 rows) of a KV head, and one per three row tiles past that. As
// there, only the key tiles some row of a block can see are read, and a row
// that sees no key takes the softmax over the whole sequence: the average of
// all `seq` values with a finite `fill` (its block then reads the whole of
// both caches), zero with a `fill` of -inf.
//
// LITERT_NVIDIA_GLOBAL_ATTENTION_HEAD_BATCH,
// LITERT_NVIDIA_GLOBAL_ATTENTION_SPLITS and
// LITERT_NVIDIA_GLOBAL_ATTENTION_HIGH_PRECISION apply as they do to
// LiteRtNvidiaLaunchGlobalAttentionHeads; LITERT_NVIDIA_GLOBAL_ATTENTION_WIDE
// does not (these rows have no other INT8 kernel).
//
// Supports depth 512, at most 65535 KV heads, 1 to 16 tokens of rows / tokens
// query heads in {1, 2, 4, 8, 16}, mask_rows 1 or tokens, and seq a multiple
// of 16 (the value columns are read 16 keys at a time). `workspace` needs
// LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes() bytes, which is
// LiteRtNvidiaGlobalAttentionHeadsWorkspaceBytes() for the same shapes.
// Neither function calls CUDA. The launch returns cudaErrorInvalidValue for
// a null argument, unsupported shapes, value rows (!params->value_columns),
// a scale that is not finite and positive, or a zero point outside
// [-128, 127], and cudaErrorNotSupported on a device that does not grant a
// block its shared memory.
extern "C" bool LiteRtNvidiaGlobalAttentionHeadsInt8Supports(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t mask_rows,
    int32_t seq, int32_t depth);

// Whether the current device runs the launch (compute capability 8.0 or
// newer and 62 KB of shared memory per block). A query only.
extern "C" bool LiteRtNvidiaGlobalAttentionHeadsInt8Available();

extern "C" size_t LiteRtNvidiaGlobalAttentionHeadsInt8WorkspaceBytes(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t mask_rows,
    int32_t seq, int32_t depth);

extern "C" cudaError_t LiteRtNvidiaLaunchGlobalAttentionHeadsInt8(
    const void* q, bool q_bf16, const void* k, const void* v,
    const LiteRtNvidiaInt8CacheParams* params, const bool* mask,
    int32_t mask_rows, int32_t tokens, int32_t kv_heads, int32_t rows,
    int32_t seq, int32_t depth, float fill, void* out, void* workspace,
    cudaStream_t stream);

// The split count of a LiteRtNvidiaLaunchGlobalAttentionHeadsInt8 launch of
// these shapes on the current device, 0 for shapes or devices the launch does
// not take. For tests and measurements.
extern "C" int32_t LiteRtNvidiaGlobalAttentionHeadsInt8Splits(
    int32_t kv_heads, int32_t rows, int32_t tokens, int32_t seq, bool q_bf16);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_GLOBAL_ATTENTION_H_
