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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QKV_NORM_ROPE_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QKV_NORM_ROPE_H_

#include <cstdint>

#include "cuda_runtime_api.h"

// Gemma 4's odml.qkv_norm_rope composite in one launch: the fused qkv
// projection [tokens, (heads + 2 kv_heads) * depth] is split into query, key
// and value heads; every head is RMS-normalized over its depth (queries by
// q_scale, keys by k_scale, values without a scale when has_v_norm, else
// not at all); queries and keys are rotated by the token's position with
// the half-rotation RoPE whose first rotary / 2 pairs (i, i + depth / 2)
// turn (proportional RoPE when rotary < depth, e.g. Qwen 3.5); inverse
// timescale of pair i = exp(-i * ln(max_timescale / min_timescale) /
// (depth / 2)) / min_timescale, the composite's constants:
//   q [1, heads, tokens, depth], k and v [1, kv_heads, tokens, depth].
// BF16 in and out, FP32 inside. positions holds `tokens` int32.
struct LiteRtNvidiaQkvNormRopeParams {
  int32_t tokens;
  int32_t heads;
  int32_t kv_heads;
  int32_t depth;   // a multiple of 2, at most 1024
  int32_t rotary;  // dims rotated: depth * proportion, a multiple of 2
  int32_t has_v_norm;
  float epsilon;
  float min_timescale;
  float max_timescale;
  int32_t kv_fp16 = 0;  // 0: BF16 k/v outputs, 1: FP16 k/v outputs
  // 1: the projection has no value heads, [tokens, (heads + kv_heads) * depth];
  // a value head is its key head's row, normalized as has_v_norm says and not
  // rotated (Gemma 4 26B-A4B's global layers).
  int32_t shared_kv = 0;
};

extern "C" bool LiteRtNvidiaQkvNormRopeSupports(
    const LiteRtNvidiaQkvNormRopeParams* params);

extern "C" cudaError_t LiteRtNvidiaLaunchQkvNormRope(
    const LiteRtNvidiaQkvNormRopeParams* params, const void* qkv,
    const int32_t* positions, const float* q_scale, const float* k_scale,
    void* q, void* k, void* v, cudaStream_t stream);

// Where LiteRtNvidiaLaunchQkvNormRopeKvWrite stores the key and value heads:
// the rows of the KV caches that the odml.cache_update behind the composite
// would write them to, so that the two are one launch. Both caches are FP16
// [kv_heads, cache_rows, depth] (the value cache held as rows). The row of
// token t, by the update's two forms:
//   linear (ring 0): clamp(start, 0, cache_rows - tokens) + t, with start =
//     start_k[2] for the keys and start_v[3] for the values: a write of all
//     the tokens at the update's start indices, clamped as a slice update
//     clamps them.
//   ring (ring 1): (params[0] % cache_rows + t) % cache_rows for the tokens
//     t < params[3]; no key or value is written when params[0] < 0 or
//     params[3] is outside [1, tokens]. params[0] is the write position and
//     params[3] the count of valid tokens.
// params (7 int32), start_k and start_v (4 int32 each) are device memory,
// read by the kernel and never by the launch: a launch captured in a CUDA
// graph follows their values at each replay. The form not in use may be null.
struct LiteRtNvidiaQkvKvWrite {
  void* cache_k;
  void* cache_v;
  int32_t cache_rows;
  int32_t ring;
  const int32_t* params;
  const int32_t* start_k;
  const int32_t* start_v;
};

// LiteRtNvidiaLaunchQkvNormRope with the key and value heads stored into the
// caches of `write` instead of into outputs: q as there, bit for bit, and in
// the caches the bits its FP16 k and v outputs would have (params->kv_fp16
// must be 1). Needs tokens <= cache_rows, so that no two tokens share a row.
// Returns cudaErrorInvalidValue, launching nothing, for anything else.
extern "C" cudaError_t LiteRtNvidiaLaunchQkvNormRopeKvWrite(
    const LiteRtNvidiaQkvNormRopeParams* params,
    const LiteRtNvidiaQkvKvWrite* write, const void* qkv,
    const int32_t* positions, const float* q_scale, const float* k_scale,
    void* q, cudaStream_t stream);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_QKV_NORM_ROPE_H_
