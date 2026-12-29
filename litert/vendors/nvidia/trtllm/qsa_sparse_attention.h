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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QSA_SPARSE_ATTENTION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QSA_SPARSE_ATTENTION_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/qsa_indexer.h"

// Visibility from the row model of the attention kernels instead of a mask
// (LiteRtNvidiaQsaRows, qsa_indexer.h).
inline constexpr int32_t kLiteRtNvidiaQsaMaskRows = 2;

// A cache_type beside LiteRtNvidiaQsaType's: k and v hold INT8 values of
// symmetric per-tensor quantization, a key k_scale times its value and a
// value v_scale times its (the caches of a model that quantizes them).
inline constexpr int32_t kLiteRtNvidiaQsaCacheInt8 = 3;

// Encoded optional activation type for LiteRtNvidiaQsaAttentionParams::out_type
// and q_round_type: 0 keeps the legacy default (same as q_type / unrounded) so
// zero-initialized parameter structs behave as before.
inline constexpr int32_t kLiteRtNvidiaQsaTypeDefault = 0;
inline constexpr int32_t kLiteRtNvidiaQsaTypeFloat32 =
    kLiteRtNvidiaQsaFloat32 + 1;
inline constexpr int32_t kLiteRtNvidiaQsaTypeFloat16 =
    kLiteRtNvidiaQsaFloat16 + 1;
inline constexpr int32_t kLiteRtNvidiaQsaTypeBFloat16 =
    kLiteRtNvidiaQsaBFloat16 + 1;

// odml.sparse_sdpa_transposed, Qwen 4's sparse attention: query row r attends
// with softmax(scale * q . k) over the keys of its selected blocks (topk
// [rows, block_topk]: block b holds keys 4b .. 4b + 3, entries outside
// [0, cache_len / 4) are ignored, a repeated entry counts once) and of every
// block it sees some but not all keys of (the incomplete block at its end,
// and the cache_len % 4 keys past the last whole block), restricted to the
// keys it sees. A row that sees none outputs zero.
//
// q is [q_heads, rows, head_dim] and out [rows, q_heads, head_dim], both in
// q_type; k is [kv_heads, cache_len, head_dim] and v the same, or
// [kv_heads, head_dim, cache_len] with value_columns, in cache_type; query
// head h reads KV head h / (q_heads / kv_heads). The keys a row sees come
// from mask [rows, cache_len] (bool true, or float exactly 0) or, with
// mask_type kLiteRtNvidiaQsaMaskRows, from `row_model`.
//
// A single row over FP16 caches holding values as rows (a decode step) is
// one launch, and a second that combines its chunks: each CTA takes a chunk
// of the row's selection and finds the partly seen blocks of a chunk of the
// mask row itself, copies its keys and values into shared memory as fast as
// memory delivers them and attends on CUDA cores in FP32, the query heads of
// a KV head sharing each key and value. (Selections of more than 1,024
// blocks, and a single row over other caches: as below, without tiles.)
//
// Otherwise one launch lists each row's blocks in ascending order (a pass
// over its mask row; at most 64 blocks beyond the selected ones are taken
// per row: causal and sliding-window masks have one or two), one attends
// over them split into chunks, and with more than one chunk a third combines
// them. Several rows over FP16 caches holding values as rows (verify,
// prefill chunks) run on tensor cores: one launch writes each row's blocks
// as bitmaps (the only pass over its mask row, a slice of the row per CTA),
// and tiles of up to 16 rows and 64 query vectors (with the row model,
// consecutive rows of one slot, each slot's rows consecutive) walk the union
// of their blocks in one pass, each key and value read once for all of
// them, with high-precision online softmax (exact expf, exact chunk max, split
// (hi, lo) FP16 weights) and FP32 accumulation; other steps on CUDA cores in
// FP32. The result does not depend on the device.
//
// INT8 caches (kLiteRtNvidiaQsaCacheInt8) are read where they are, a key or
// a value times its scale as it is loaded, on the CUDA cores: the result is
// that of FP32 caches holding those products, bit for bit. With `int8_tiled`
// non-zero and values held as rows, steps of several rows instead run on the
// tensor-core tile path above (unpacking INT8 values to 16-bit integers in
// shared memory and folding `k_scale` into `scale` and `v_scale` into the
// normalized output): `1` uses single-pass FP16 weights, and values `>= 2`
// (or any non-zero value other than `1`) use high-precision online softmax
// with split `(hi, lo)` weights and native BF16 tensor cores for BF16 queries.
struct LiteRtNvidiaQsaAttentionParams {
  int32_t rows;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t head_dim;  // 64, 128 or 256
  int32_t cache_len;
  int32_t block_topk;  // at most 4096
  int32_t q_type;      // LiteRtNvidiaQsaType of q (and out when out_type == 0)
  // Of k and v: float32, float16 or kLiteRtNvidiaQsaCacheInt8.
  int32_t cache_type;
  int32_t value_columns;
  int32_t mask_type;  // LiteRtNvidiaQsaMask or kLiteRtNvidiaQsaMaskRows
  float scale;
  // Of INT8 caches, both positive; other caches leave them 0.
  float k_scale;
  float v_scale;
  // Mode for INT8 caches holding values as rows (multi-row tensor-core tile
  // path, or enabling the single-row shared-memory INT8 attention row path):
  //   0: CUDA-core FP32 path.
  //   1: FP16 single-pass tensor-core tile path.
  //   >= 2 (or != 0 && != 1): high-precision split-weight tensor-core tile
  //       path (exact expf, exact chunk max, split weights, and native BF16
  //       tensor cores when q_type == kLiteRtNvidiaQsaBFloat16 and
  //       q_round_type does not force another effective query type).
  int32_t int8_tiled;
  // Optional output activation type (kLiteRtNvidiaQsaType*): 0 matches q_type;
  // 1 = FP32, 2 = FP16, 3 = BF16.
  int32_t out_type;
  // Optional cast-equivalent query rounding (kLiteRtNvidiaQsaType*): 0 uses q
  // as stored; 1 = match a folded cast to FP32 (keeps FP16 MMA on tiled INT8),
  // 2 = match a folded cast to FP16 (rounds q through FP16 on load and keeps
  // FP16 MMA on tiled INT8), 3 = match a folded cast to BF16.
  int32_t q_round_type;
};

extern "C" bool LiteRtNvidiaQsaAttentionSupports(
    const LiteRtNvidiaQsaAttentionParams* params);

extern "C" size_t LiteRtNvidiaQsaAttentionWorkspaceBytes(
    const LiteRtNvidiaQsaAttentionParams* params);

extern "C" cudaError_t LiteRtNvidiaLaunchQsaAttention(
    const LiteRtNvidiaQsaAttentionParams* params, const void* q, const void* k,
    const void* v, const int32_t* topk, const void* mask,
    const LiteRtNvidiaQsaRows* row_model, void* out, void* workspace,
    cudaStream_t stream);

// Same as LiteRtNvidiaLaunchQsaAttention, taking an optional [rows, 4] int32
// mask_rows table from LiteRtNvidiaLaunchQsaMaskRows (null reads `mask`
// directly; ignored when mask_type is kLiteRtNvidiaQsaMaskRows).
extern "C" cudaError_t LiteRtNvidiaLaunchQsaAttentionWithMaskRows(
    const LiteRtNvidiaQsaAttentionParams* params, const void* q, const void* k,
    const void* v, const int32_t* topk, const void* mask,
    const int32_t* mask_rows, const LiteRtNvidiaQsaRows* row_model, void* out,
    void* workspace, cudaStream_t stream);

// Overrides LITERT_NVIDIA_QSA_DECODE_FAST for tests: 0 disables the O(1)
// single-row row-model visibility fast path, parallel list bitmap scan, and
// vectorized INT8 cache loads; > 0 enables them; < 0 restores the environment
// variable (default on).
extern "C" void LiteRtNvidiaSetQsaDecodeFast(int32_t enabled);

// Overrides LITERT_NVIDIA_QSA_INT8_DECODE_ROW for tests: 0 disables the
// single-row INT8 cached attention kernel when int8_tiled != 0, > 0 enables it,
// < 0 restores the environment variable (default on).
extern "C" void LiteRtNvidiaSetQsaInt8DecodeRow(int32_t enabled);

// Overrides LITERT_NVIDIA_QSA_TILE_LPT_ORDER for tests: 0 starts the tiles of
// a tensor-core launch of one split in ascending order, > 0 starts its last
// tile first where the kernel takes it (heads of 256 over FP16 caches: the
// longest tile of a prefill chunk whose rows list every block before them),
// < 0 restores the environment variable (default on, bit-identical to the
// ascending order).
extern "C" void LiteRtNvidiaSetQsaTileLptOrder(int32_t enabled);

// Overrides the INT8 tiled fetch path for tests:
//   0: default (4 helper warps, fast exact INT8->FP16 unpack, cp.async staging)
//   1: legacy (2 helper warps, scalar INT8->FP16 unpack)
//   2: 4 helper warps, fast exact INT8->FP16 unpack (ordinary global loads)
//   3: 4 helper warps, fast exact INT8->FP16 unpack, cp.async raw INT8 staging
extern "C" void LiteRtNvidiaSetQsaTileFetchForTest(int32_t mode);

// Test-only override for folding a query float->float CAST into the QSA
// attention plugin: 0 disables folding; non-zero (default) enables it.
extern "C" void LiteRtNvidiaSetQsaFoldQueryCastForTest(int32_t enabled);
extern "C" bool LiteRtNvidiaQsaFoldQueryCastEnabled();

// Test-only override for skipping tile chunks that none of a compute warp's
// vectors sees in QsaAttendTileKernel: 0 disables skipping; non-zero (default)
// enables it.
extern "C" void LiteRtNvidiaSetQsaTileSkipForTest(int32_t enabled);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QSA_SPARSE_ATTENTION_H_
