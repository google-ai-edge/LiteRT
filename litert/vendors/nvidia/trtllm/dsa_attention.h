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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DSA_ATTENTION_H_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DSA_ATTENTION_H_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "cuda_runtime_api.h"

// Per-token sparse attention. The caches hold rows of D floats or halves, or
// D symmetric INT8 values followed by their little-endian FP32 scale. The
// latter are byte tensors, not tensors with a shared quantization scale.
// Read-only attention also accepts rows of D bfloat16 values.
enum LiteRtNvidiaDsaType : int32_t {
  kLiteRtNvidiaDsaFloat32 = 0,
  kLiteRtNvidiaDsaFloat16 = 1,
  kLiteRtNvidiaDsaBFloat16 = 2,
  kLiteRtNvidiaDsaInt8Rows = 3,
};
inline constexpr int32_t kLiteRtNvidiaDsaInt8RowPad = 4;

struct LiteRtNvidiaDsaIndexerParams {
  int32_t batch, rows, index_heads, index_dim, model_dim, cache_len, topk;
  int32_t act_type;    // of q_idx, k_idx_new and x
  int32_t cache_type;  // float32, float16 or int8 rows
  float norm_eps, weight_scale;
};

struct LiteRtNvidiaDsaAttentionParams {
  int32_t batch, rows, q_heads, kv_heads, head_dim, cache_len, topk;
  int32_t act_type;  // of q, out, k_new and v_new
  int32_t cache_type;
  int32_t write;  // 1: k_new and v_new are written first
  float scale;
};

namespace litert::nvidia::dsa_internal {

// Higher keys rank first. Collapse signed zero, rank all NaNs below -inf,
// then break ties by ascending index. A real key always beats padding.
__host__ __device__ inline uint64_t PackKey(float score, int32_t index) {
  if (index < 0) return 0;
  uint32_t bits;
#if defined(__CUDA_ARCH__)
  bits = __float_as_uint(score);
#else
  std::memcpy(&bits, &score, sizeof(bits));
#endif
  const uint32_t magnitude = bits & 0x7fffffffu;
  if (magnitude == 0) bits = 0;
  const uint32_t order = magnitude > 0x7f800000u
                             ? 0u
                             : bits ^ (bits >> 31 ? 0xffffffffu : 0x80000000u);
  return (uint64_t{order} << 32) | ~static_cast<uint32_t>(index);
}

inline bool Supported(int batch, int rows, int heads, int dim, int len,
                      int act_type, int cache_type, bool read_only) {
  // One block per (batch, token, KV head) for a cache update. Bound the
  // flattened grid and byte offsets before multiplying any dimensions.
  return batch > 0 && rows > 0 && heads > 0 &&
         int64_t{batch} * rows <= INT32_MAX / heads &&
         (dim == 64 || dim == 128 || dim == 256) && len > 0 &&
         len <= (1 << 24) &&
         int64_t{batch} * heads <= INT64_MAX / len / dim / 4 &&
         act_type >= kLiteRtNvidiaDsaFloat32 &&
         act_type <= kLiteRtNvidiaDsaBFloat16 &&
         (cache_type == kLiteRtNvidiaDsaFloat32 ||
          cache_type == kLiteRtNvidiaDsaFloat16 ||
          (read_only && cache_type == kLiteRtNvidiaDsaBFloat16) ||
          cache_type == kLiteRtNvidiaDsaInt8Rows);
}

inline size_t WeightsBytes(const LiteRtNvidiaDsaIndexerParams& p) {
  const size_t count = static_cast<size_t>(p.batch) * p.rows * p.index_heads;
  return (count * sizeof(float) + 255) & ~size_t{255};
}

}  // namespace litert::nvidia::dsa_internal

inline bool LiteRtNvidiaDsaIndexerSupports(
    const LiteRtNvidiaDsaIndexerParams* p) {
  return p != nullptr &&
         litert::nvidia::dsa_internal::Supported(
             p->batch, p->rows, 1, p->index_dim, p->cache_len, p->act_type,
             p->cache_type, /*read_only=*/false) &&
         p->index_heads >= 1 && p->index_heads <= 8 && p->model_dim >= 4 &&
         p->model_dim <= 65536 && p->model_dim % 4 == 0 && p->topk >= 1 &&
         p->topk <= 2048 && std::isfinite(p->norm_eps) && p->norm_eps >= 0 &&
         std::isfinite(p->weight_scale);
}

// Workspace depends on the query shape, never on the length of the cache.
inline size_t LiteRtNvidiaDsaIndexerWorkspaceBytes(
    const LiteRtNvidiaDsaIndexerParams* p) {
  if (!LiteRtNvidiaDsaIndexerSupports(p)) return 0;
  return litert::nvidia::dsa_internal::WeightsBytes(*p) +
         static_cast<size_t>(p->batch) * 32 * p->topk * sizeof(uint64_t);
}

inline int32_t LiteRtNvidiaDsaIndexerSplits(int32_t rows) {
  if (rows <= 1) return 32;
  if (rows <= 2) return 16;
  if (rows <= 4) return 8;
  if (rows <= 8) return 4;
  return rows <= 16 ? 2 : 1;
}

inline bool LiteRtNvidiaDsaAttentionSupports(
    const LiteRtNvidiaDsaAttentionParams* p) {
  return p != nullptr &&
         litert::nvidia::dsa_internal::Supported(
             p->batch, p->rows, p->kv_heads, p->head_dim, p->cache_len,
             p->act_type, p->cache_type, /*read_only=*/p->write == 0) &&
         p->q_heads >= 1 && p->q_heads % p->kv_heads == 0 &&
         p->q_heads / p->kv_heads <= 1024 / (p->head_dim / 16) &&
         p->topk >= 1 && p->topk <= 4096 && (p->write == 0 || p->write == 1) &&
         std::isfinite(p->scale);
}

inline size_t LiteRtNvidiaDsaAttentionWorkspaceBytes(
    const LiteRtNvidiaDsaAttentionParams* p) {
  if (!LiteRtNvidiaDsaAttentionSupports(p)) return 0;
  return static_cast<size_t>(p->batch) * 16 * p->q_heads * (p->head_dim + 2) *
         sizeof(float);
}

inline int32_t LiteRtNvidiaDsaAttentionSplits(int32_t rows) {
  const int splits = LiteRtNvidiaDsaIndexerSplits(rows);
  return splits > 1 ? splits / 2 : 1;
}

// start_pos is one device INT32 shared by all batches. The step's position
// is max(*start_pos, 0) + t; past cache_len, skip the write and use the entire
// cache. Both launches require WorkspaceBytes(p) bytes of device scratch.
//
// odml.dsa_indexer: q_idx [B,T,H,D], k_idx_new [B,T,D], x [B,T,M],
// weights_proj_w [H,M], k_norm_{w,b} [D], k_cache [B,L,row], ids [B,T,K].
// Layer-normalize and cache each new key, then rank causal keys by the sum
// of ReLU(query . key) weighted by the scaled head projections of raw x.
// If all causal keys fit, return ascending indices followed by -1 instead.
extern "C" cudaError_t LiteRtNvidiaLaunchDsaIndexer(
    const LiteRtNvidiaDsaIndexerParams* p, const void* q_idx,
    const void* k_idx_new, const void* x, const float* weights_proj_w,
    const float* k_norm_w, const float* k_norm_b, void* k_cache,
    const int32_t* start_pos, int32_t* topk_indices, void* workspace,
    cudaStream_t stream);

// odml.dsa_sparse_attention: q/out [B,T,Hq,D], caches [B,Hkv,L,row],
// ids [B,T,K], optional k_new/v_new [B,T,Hkv,D]. When write == 0 the
// caches are read-only. Attend to all causal keys if they fit in K slots;
// otherwise use the valid causal entries in slot order, duplicates included.
extern "C" cudaError_t LiteRtNvidiaLaunchDsaSparseAttention(
    const LiteRtNvidiaDsaAttentionParams* p, const void* q, void* k_cache,
    void* v_cache, const int32_t* topk_indices, const int32_t* start_pos,
    const void* k_new, const void* v_new, void* out, void* workspace,
    cudaStream_t stream);

// Override the launch policy for parity tests. Nonpositive restores the
// default. The workspace bounds the override to max(1, 32/T) or max(1, 16/T).
extern "C" void LiteRtNvidiaSetDsaIndexerSplitsForTest(int32_t splits);
extern "C" void LiteRtNvidiaSetDsaAttentionSplitsForTest(int32_t splits);

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DSA_ATTENTION_H_
