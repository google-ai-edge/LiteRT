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

#include "litert/vendors/nvidia/trtllm/dsa_attention.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "litert/vendors/nvidia/trtllm/qsa_common.cuh"
#include "litert/vendors/nvidia/trtllm/qsa_indexer.h"

namespace {

using litert::nvidia::dsa_internal::PackKey;
using litert::nvidia::dsa_internal::WeightsBytes;
using litert::nvidia::qsa::BlockReduceMax;
using litert::nvidia::qsa::BlockReduceSum;
using litert::nvidia::qsa::LoadAsFloat;
using litert::nvidia::qsa::LoadEightAsFloat;
using Indexer = LiteRtNvidiaDsaIndexerParams;
using Attention = LiteRtNvidiaDsaAttentionParams;

// Share the vector loads and warp reductions, not the block-based selection
// or cache layout. LoadAsFloat and LoadEightAsFloat use these type codes.
static_assert(int{kLiteRtNvidiaDsaFloat32} == int{kLiteRtNvidiaQsaFloat32});
static_assert(int{kLiteRtNvidiaDsaFloat16} == int{kLiteRtNvidiaQsaFloat16});
static_assert(int{kLiteRtNvidiaDsaBFloat16} == int{kLiteRtNvidiaQsaBFloat16});

constexpr int kThreads = 256;
constexpr int kTile = 1024;
constexpr int kWindow = 2048;
constexpr int kSlice = 16;
constexpr int kHeads = 8;

std::atomic<int> indexer_splits{0};
std::atomic<int> attention_splits{0};

int Splits(int rows, int policy, int budget, const std::atomic<int>& forced) {
  const int count = forced.load(std::memory_order_relaxed);
  return count <= 0 ? policy : std::min(count, std::max(1, budget / rows));
}

// Split up the grid's y dimension only for large prefill batches.
dim3 Grid(int splits, int rows) {
  const int y = std::min(rows, 65535);
  return dim3(splits, y, 1 + (rows - 1) / y);
}

__device__ __forceinline__ int64_t Position(const int32_t* start, int t) {
  return static_cast<int64_t>(max(*start, 0)) + t;
}

__device__ __forceinline__ int Visible(const int32_t* start, int t, int len) {
  const int64_t pos = Position(start, t);
  return pos < len ? static_cast<int>(pos) + 1 : len;
}

__device__ __forceinline__ __half Half(float x) {
  if (isnan(x)) return __ushort_as_half(0x7e00);
  return __float2half_rn(fminf(fmaxf(x, -65500.0f), 65500.0f));
}

// A block owns one row; threads outside the row participate in reductions
// with 0. The four-byte scale is naturally aligned even for odd row numbers.
__device__ __forceinline__ void StoreRow(void* cache, int type, int64_t row,
                                         int dim, float x, float* scratch) {
  const int d = threadIdx.x;
  if (type == kLiteRtNvidiaDsaInt8Rows) {
    x = isnan(x) ? 0.0f : fminf(fmaxf(x, -65500.0f), 65500.0f);
    const float peak = BlockReduceMax(fabsf(x), scratch);
    const float scale = peak > 1e-12f ? peak / 127.0f : 0.0f;
    const float inv = scale > 0 ? 1.0f / scale : 0.0f;
    int8_t* dst = static_cast<int8_t*>(cache) +
                  row * (dim + kLiteRtNvidiaDsaInt8RowPad);
    if (d < dim) dst[d] = max(-127, min(127, __float2int_rn(x * inv)));
    if (d == 0) *reinterpret_cast<float*>(dst + dim) = scale;
  } else if (d < dim) {
    if (type == kLiteRtNvidiaDsaFloat16) {
      static_cast<__half*>(cache)[row * dim + d] = Half(x);
    } else {
      static_cast<float*>(cache)[row * dim + d] = x;
    }
  }
}

// Keep each lane's 16 adjacent dimensions in registers. Only floating rows
// are 16-byte aligned: an INT8 row is D + 4 bytes, not D.
struct Slice {
  float data[2][8];
  __device__ __forceinline__ float& operator[](int i) {
    return data[i / 8][i % 8];
  }
};

__device__ __forceinline__ void LoadSlice(const void* data, int type,
                                          int64_t base, Slice& v) {
  LoadEightAsFloat(data, type, base, v.data[0]);
  LoadEightAsFloat(data, type, base + 8, v.data[1]);
}

// Return the row scale separately: the indexer applies it once after the dot
// product; attention folds it into the key score or the value weight.
template <int kType>
__device__ __forceinline__ float LoadCache(const void* cache, int64_t row,
                                           int dim, int d, Slice& v) {
  if constexpr (kType == kLiteRtNvidiaDsaInt8Rows) {
    const int8_t* src = static_cast<const int8_t*>(cache) +
                        row * (dim + kLiteRtNvidiaDsaInt8RowPad);
    const auto* words = reinterpret_cast<const char4*>(src + d);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const char4 word = words[i];
      v[4 * i] = word.x;
      v[4 * i + 1] = word.y;
      v[4 * i + 2] = word.z;
      v[4 * i + 3] = word.w;
    }
    return *reinterpret_cast<const float*>(src + dim);
  } else {
    LoadSlice(cache, kType, row * dim + d, v);
    return 1.0f;
  }
}

// The 4, 8 or 16 contiguous lanes owning a key stay within one warp.
__device__ __forceinline__ float Dot(Slice& q, Slice& k, int lanes,
                                    unsigned mask) {
  float dot = 0;
#pragma unroll
  for (int i = 0; i < kSlice; ++i) dot = fmaf(q[i], k[i], dot);
  for (int offset = lanes / 2; offset; offset >>= 1) {
    dot += __shfl_xor_sync(mask, dot, offset);
  }
  return dot;
}

// Compute all importance weights from the unnormalized input while it is in
// registers. Normalize the projected key separately, using centered variance.
__global__ void Prepare(Indexer p, const void* keys, const void* x,
                        const float* proj, const float* norm_w,
                        const float* norm_b, void* cache, const int32_t* start,
                        float* weights) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t pos = Position(start, row % p.rows);
  __shared__ float scratch[kThreads / 32];
  if (pos + 1 > p.topk && p.cache_len > p.topk) {
    float sums[kHeads] = {};
    for (int d = tid; d < p.model_dim; d += kThreads) {
      const float v =
          LoadAsFloat(x, p.act_type, int64_t{row} * p.model_dim + d);
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        if (h < p.index_heads) {
          sums[h] = fmaf(v, proj[h * p.model_dim + d], sums[h]);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      if (h < p.index_heads) {
        const float w = BlockReduceSum(sums[h], scratch);
        if (tid == 0) {
          weights[int64_t{row} * p.index_heads + h] = w * p.weight_scale;
        }
      }
    }
  }
  if (pos >= p.cache_len) return;
  const int dim = p.index_dim;
  const int64_t src = int64_t{row} * dim + tid;
  const float u = tid < dim ? LoadAsFloat(keys, p.act_type, src) : 0.0f;
  const float mean = BlockReduceSum(u, scratch) / dim;
  const float diff = tid < dim ? u - mean : 0.0f;
  const float var = BlockReduceSum(diff * diff, scratch) / dim;
  const float inv = rsqrtf(fmaxf(var, 0.0f) + p.norm_eps);
  const float y = tid < dim ? fmaf(diff * inv, norm_w[tid], norm_b[tid]) : 0.0f;
  StoreRow(cache, p.cache_type, int64_t{row / p.rows} * p.cache_len + pos,
           dim, y, scratch);
}

__device__ __forceinline__ int Effective(int n, int splits) {
  return min(splits, (n + 4095) / 4096);
}

__device__ __forceinline__ void Dense(int n, int topk, int32_t* ids) {
  for (int i = threadIdx.x; i < topk; i += blockDim.x) ids[i] = i < n ? i : -1;
}

// One compare-exchange per pair at each stride. For a full tile sort the
// direction alternates every `size` elements; the final merge is descending.
template <int kCount, int kBlock>
__device__ __forceinline__ void Merge(uint64_t* keys, int size) {
  for (int stride = size / 2; stride; stride >>= 1) {
#pragma unroll
    for (int i = threadIdx.x; i < kCount / 2; i += kBlock) {
      const int lo = i + (i & -stride);
      const int hi = lo + stride;
      const uint64_t a = keys[lo], b = keys[hi];
      const bool swap = (lo & size) ? a > b : a < b;
      keys[lo] = swap ? b : a;
      keys[hi] = swap ? a : b;
    }
    __syncthreads();
  }
}

// Given two descending lists padded to 2048, pair the first with the second
// reversed. Their pairwise maxima form a bitonic sequence containing exactly
// the best 2048. Only its final 1024 entries can change for a 1024-key tile.
template <int kBlock>
__device__ __forceinline__ void MergeList(uint64_t* window,
                                          const uint64_t* list, int count) {
  for (int i = threadIdx.x; i < count; i += kBlock) {
    const uint64_t candidate = list[i];
    uint64_t& key = window[kWindow - 1 - i];
    if (candidate > key) key = candidate;
  }
  __syncthreads();
  Merge<kWindow, kBlock>(window, kWindow);
}

__device__ __forceinline__ void Emit(const uint64_t* window, int topk,
                                     int32_t* ids) {
  for (int i = threadIdx.x; i < topk; i += blockDim.x) {
    ids[i] = static_cast<int32_t>(~window[i] & 0xffffffffu);
  }
}

// A block scores one contiguous part of one row. The split count affects only
// the comparison tree, never the FP32 operations used to make a candidate.
template <int kType>
__global__ __launch_bounds__(kThreads) void Select(
    Indexer p, const void* q, const float* weights, const void* cache,
    const int32_t* start, int32_t* ids, uint64_t* lists) {
  const int64_t row = blockIdx.z * gridDim.y + blockIdx.y;
  if (row >= p.batch * p.rows) return;
  const int tid = threadIdx.x;
  const int split = blockIdx.x;
  const int n = Visible(start, row % p.rows, p.cache_len);
  if (n <= p.topk) {
    if (gridDim.x == 1) Dense(n, p.topk, ids + row * p.topk);
    return;
  }
  const int parts = Effective(n, gridDim.x);
  if (split >= parts) return;
  const int begin = int64_t{split} * n / parts;
  const int end = int64_t{split + 1} * n / parts;
  const int dim = p.index_dim;
  const int lanes = dim / kSlice;
  const int d = (tid % lanes) * kSlice;
  const int64_t base = (row / p.rows) * p.cache_len;
  __shared__ uint64_t window[kWindow];
  __shared__ uint64_t tile[kTile];
  __shared__ float queries[kHeads * 256];
  __shared__ float w[kHeads];
  for (int i = tid; i < kWindow; i += kThreads) window[i] = 0;
  if (tid < p.index_heads) w[tid] = weights[row * p.index_heads + tid];
  const int64_t qbase = row * p.index_heads * dim;
  Slice qr[4];
  if (p.index_heads <= 4) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      if (h < p.index_heads) {
        LoadSlice(q, p.act_type, qbase + h * dim + d, qr[h]);
      }
    }
  } else {
    for (int i = tid; i < p.index_heads * dim; i += kThreads) {
      queries[i] = LoadAsFloat(q, p.act_type, qbase + i);
    }
  }
  __syncthreads();
  for (int first = begin; first < end; first += kTile) {
    for (int i = tid / lanes; i < kTile; i += kThreads / lanes) {
      const int j = first + i;
      float score = 0;
      // Every lane of a subwarp owns the same j; only complete subwarps
      // participate in shuffles on the final, potentially partial tile.
      const unsigned mask = __ballot_sync(0xffffffffu, j < end);
      if (j < end) {
        Slice k;
        const float scale = LoadCache<kType>(cache, base + j, dim, d, k);
        if (p.index_heads <= 4) {
#pragma unroll
          for (int h = 0; h < 4; ++h) {
            if (h < p.index_heads) {
              const float dot = Dot(qr[h], k, lanes, mask) * scale;
              score = fmaf(w[h], dot < 0 ? 0.0f : dot, score);
            }
          }
        } else {
          for (int h = 0; h < p.index_heads; ++h) {
            Slice query;
#pragma unroll
            for (int r = 0; r < kSlice; ++r) {
              query[r] = queries[h * dim + d + r];
            }
            const float dot = Dot(query, k, lanes, mask) * scale;
            score = fmaf(w[h], dot < 0 ? 0.0f : dot, score);
          }
        }
      }
      if (d == 0) tile[i] = j < end ? PackKey(score, j) : 0;
    }
    __syncthreads();
    for (int size = 2; size <= kTile; size *= 2) {
      Merge<kTile, kThreads>(tile, size);
    }
    MergeList<kThreads>(window, tile, kTile);
  }
  if (gridDim.x == 1) {
    Emit(window, p.topk, ids + row * p.topk);
  } else {
    uint64_t* dst = lists + (row * gridDim.x + split) * p.topk;
    for (int i = tid; i < p.topk; i += kThreads) dst[i] = window[i];
  }
}

__global__ __launch_bounds__(1024) void MergeSplits(
    Indexer p, int splits, const int32_t* start, const uint64_t* lists,
    int32_t* ids) {
  const int64_t row = blockIdx.x;
  const int n = Visible(start, row % p.rows, p.cache_len);
  ids += row * p.topk;
  if (n <= p.topk) {
    Dense(n, p.topk, ids);
    return;
  }
  const int parts = Effective(n, splits);
  lists += row * splits * p.topk;
  __shared__ uint64_t window[kWindow];
  for (int i = threadIdx.x; i < kWindow; i += 1024) {
    window[i] = i < p.topk ? lists[i] : 0;
  }
  __syncthreads();
  for (int s = 1; s < parts; ++s) {
    MergeList<1024>(window, lists + s * p.topk, p.topk);
  }
  Emit(window, p.topk, ids);
}

// Convert [B,T,Hkv,D] to row caches [B,Hkv,L,row]. The following attention
// launch sees the new keys and values, including a query's own token.
__global__ void Write(Attention p, const void* keys, const void* values,
                      const int32_t* start, void* kc, void* vc) {
  const int row = blockIdx.x / p.kv_heads;
  const int head = blockIdx.x % p.kv_heads;
  const int64_t pos = Position(start, row % p.rows);
  if (pos >= p.cache_len) return;
  const int64_t dst =
      (int64_t{row / p.rows} * p.kv_heads + head) * p.cache_len + pos;
  const int64_t src = int64_t{blockIdx.x} * p.head_dim + threadIdx.x;
  const bool valid = static_cast<int>(threadIdx.x) < p.head_dim;
  const float k = valid ? LoadAsFloat(keys, p.act_type, src) : 0.0f;
  const float v = valid ? LoadAsFloat(values, p.act_type, src) : 0.0f;
  __shared__ float scratch[kThreads / 32];
  StoreRow(kc, p.cache_type, dst, p.head_dim, k, scratch);
  StoreRow(vc, p.cache_type, dst, p.head_dim, v, scratch);
}

__device__ __forceinline__ void Normalize(const Attention& p, int64_t head,
                                          int d, Slice& acc, float sum,
                                          void* out) {
  const float inv = sum > 0 ? 1.0f / sum : 0.0f;
#pragma unroll
  for (int i = 0; i < kSlice; ++i) {
    const float v = acc[i] * inv;
    const int64_t offset = head * p.head_dim + d + i;
    if (p.act_type == kLiteRtNvidiaDsaFloat16) {
      static_cast<__half*>(out)[offset] = Half(v);
    } else if (p.act_type == kLiteRtNvidiaDsaBFloat16) {
      static_cast<__nv_bfloat16*>(out)[offset] = __float2bfloat16(v);
    } else {
      static_cast<float*>(out)[offset] = v;
    }
  }
}

// One block per (split, batch, query token, KV head). Each subwarp owns a
// query head and all its online-softmax state, with no shared memory traffic.
// Large groups need a tighter register bound than the usual <=256 threads.
template <int kType, int kMaxThreads>
__global__ __launch_bounds__(kMaxThreads) void Attend(
    Attention p, const void* q, const void* kc, const void* vc,
    const int32_t* ids, const int32_t* start, void* out, float* partials) {
  const int64_t block = blockIdx.z * gridDim.y + blockIdx.y;
  if (block >= p.batch * p.rows * p.kv_heads) return;
  const int64_t row = block / p.kv_heads;
  const int group = p.q_heads / p.kv_heads;
  const int lanes = p.head_dim / kSlice;
  const int64_t head = block * group + threadIdx.x / lanes;
  const int d = (threadIdx.x % lanes) * kSlice;
  const unsigned mask = __activemask();
  const int64_t base =
      (row / p.rows * p.kv_heads + block % p.kv_heads) * p.cache_len;
  const int n = Visible(start, row % p.rows, p.cache_len);
  const int slots = min(n, p.topk);
  const int first = blockIdx.x * slots / gridDim.x;
  const int end = (blockIdx.x + 1) * slots / gridDim.x;
  Slice query, acc{};
  LoadSlice(q, p.act_type, head * p.head_dim + d, query);
  float maximum = -INFINITY;
  float sum = 0.0f;
  for (int i = first; i < end; i += 4) {
    // A dense row never dereferences ids. Ignore invalid slots entirely:
    // multiplying a zero weight by an uninitialized value can produce NaN.
    int indices[4];
    float scores[4];
    float next = maximum;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int slot = i + j;
      int index = -1;
      if (slot < end) index = n <= p.topk ? slot : ids[row * p.topk + slot];
      indices[j] = index >= 0 && index < n ? index : -1;
      if (indices[j] >= 0) {
        Slice key;
        const float scale =
            LoadCache<kType>(kc, base + index, p.head_dim, d, key);
        scores[j] = (Dot(query, key, lanes, mask) * scale) * p.scale;
        next = fmaxf(next, scores[j]);
      }
    }
    if (next == -INFINITY) continue;
    const float rescale = expf(maximum - next);
    sum *= rescale;
#pragma unroll
    for (int r = 0; r < kSlice; ++r) acc[r] *= rescale;
    maximum = next;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (indices[j] >= 0) {
        Slice value;
        const float scale =
            LoadCache<kType>(vc, base + indices[j], p.head_dim, d, value);
        const float weight = expf(scores[j] - maximum);
        sum += weight;
#pragma unroll
        for (int r = 0; r < kSlice; ++r) {
          acc[r] = fmaf(weight * scale, value[r], acc[r]);
        }
      }
    }
  }
  if (gridDim.x == 1) {
    Normalize(p, head, d, acc, sum, out);
    return;
  }
  // [batch * token, split, query head, maximum | sum | accumulator].
  const int64_t index =
      (row * gridDim.x + blockIdx.x) * p.q_heads + head % p.q_heads;
  float* dst = partials + index * (p.head_dim + 2);
  if (d == 0) {
    dst[0] = maximum;
    dst[1] = sum;
  }
#pragma unroll
  for (int i = 0; i < kSlice; ++i) dst[2 + d + i] = acc[i];
}

__global__ __launch_bounds__(1024) void Combine(Attention p, int splits,
                                                const float* partials,
                                                void* out) {
  const int lanes = p.head_dim / kSlice;
  const int64_t head = int64_t{blockIdx.x} * (p.q_heads / p.kv_heads) +
                       threadIdx.x / lanes;
  const int d = (threadIdx.x % lanes) * kSlice;
  const int64_t stride = int64_t{p.q_heads} * (p.head_dim + 2);
  partials += (head / p.q_heads) * splits * stride +
              (head % p.q_heads) * (p.head_dim + 2);
  float maximum = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    maximum = fmaxf(maximum, partials[s * stride]);
  }
  float sum = 0;
  Slice acc{};
  for (int s = 0; s < splits; ++s) {
    const float* src = partials + s * stride;
    if (src[1] == 0) continue;
    const float factor = expf(src[0] - maximum);
    sum = fmaf(factor, src[1], sum);
#pragma unroll
    for (int i = 0; i < kSlice; ++i) {
      acc[i] = fmaf(factor, src[2 + d + i], acc[i]);
    }
  }
  Normalize(p, head, d, acc, sum, out);
}

}  // namespace

extern "C" void LiteRtNvidiaSetDsaIndexerSplitsForTest(int32_t splits) {
  indexer_splits.store(splits, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetDsaAttentionSplitsForTest(int32_t splits) {
  attention_splits.store(splits, std::memory_order_relaxed);
}

extern "C" cudaError_t LiteRtNvidiaLaunchDsaIndexer(
    const Indexer* p, const void* q_idx, const void* k_idx_new, const void* x,
    const float* weights_proj_w, const float* k_norm_w, const float* k_norm_b,
    void* k_cache, const int32_t* start_pos, int32_t* topk_indices,
    void* workspace, cudaStream_t stream) {
  if (!LiteRtNvidiaDsaIndexerSupports(p) || !q_idx || !k_idx_new || !x ||
      !weights_proj_w || !k_norm_w || !k_norm_b || !k_cache || !start_pos ||
      !topk_indices || !workspace) {
    return cudaErrorInvalidValue;
  }
  const int rows = p->batch * p->rows;
  const int splits = Splits(p->rows, LiteRtNvidiaDsaIndexerSplits(p->rows), 32,
                            indexer_splits);
  auto* weights = static_cast<float*>(workspace);
  auto* lists = reinterpret_cast<uint64_t*>(static_cast<char*>(workspace) +
                                            WeightsBytes(*p));
  Prepare<<<rows, kThreads, 0, stream>>>(*p, k_idx_new, x, weights_proj_w,
                                         k_norm_w, k_norm_b, k_cache, start_pos,
                                         weights);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  const dim3 grid = Grid(splits, rows);
  auto select = [&](auto type) {
    Select<decltype(type)::value><<<grid, kThreads, 0, stream>>>(
        *p, q_idx, weights, k_cache, start_pos, topk_indices, lists);
  };
  if (p->cache_type == kLiteRtNvidiaDsaInt8Rows) {
    select(std::integral_constant<int, kLiteRtNvidiaDsaInt8Rows>{});
  } else if (p->cache_type == kLiteRtNvidiaDsaFloat16) {
    select(std::integral_constant<int, kLiteRtNvidiaDsaFloat16>{});
  } else {
    select(std::integral_constant<int, kLiteRtNvidiaDsaFloat32>{});
  }
  status = cudaGetLastError();
  if (status != cudaSuccess || splits == 1) return status;
  MergeSplits<<<rows, 1024, 0, stream>>>(*p, splits, start_pos, lists,
                                         topk_indices);
  return cudaGetLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchDsaSparseAttention(
    const Attention* p, const void* q, void* k_cache, void* v_cache,
    const int32_t* topk_indices, const int32_t* start_pos, const void* k_new,
    const void* v_new, void* out, void* workspace, cudaStream_t stream) {
  if (!LiteRtNvidiaDsaAttentionSupports(p) || !q || !k_cache || !v_cache ||
      !topk_indices || !start_pos || (p->write && (!k_new || !v_new)) ||
      !out || !workspace) {
    return cudaErrorInvalidValue;
  }
  const int blocks = p->batch * p->rows * p->kv_heads;
  if (p->write) {
    Write<<<blocks, kThreads, 0, stream>>>(*p, k_new, v_new, start_pos, k_cache,
                                          v_cache);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  const int splits = Splits(p->rows, LiteRtNvidiaDsaAttentionSplits(p->rows),
                            16, attention_splits);
  const dim3 grid = Grid(splits, blocks);
  const int threads = (p->q_heads / p->kv_heads) * (p->head_dim / kSlice);
  auto* partials = static_cast<float*>(workspace);
  auto attend = [&](auto type) {
    if (threads <= kThreads) {
      Attend<decltype(type)::value, kThreads><<<grid, threads, 0, stream>>>(
          *p, q, k_cache, v_cache, topk_indices, start_pos, out, partials);
    } else {
      Attend<decltype(type)::value, 1024><<<grid, threads, 0, stream>>>(
          *p, q, k_cache, v_cache, topk_indices, start_pos, out, partials);
    }
  };
  if (p->cache_type == kLiteRtNvidiaDsaInt8Rows) {
    attend(std::integral_constant<int, kLiteRtNvidiaDsaInt8Rows>{});
  } else if (p->cache_type == kLiteRtNvidiaDsaFloat16) {
    attend(std::integral_constant<int, kLiteRtNvidiaDsaFloat16>{});
  } else if (p->cache_type == kLiteRtNvidiaDsaBFloat16) {
    attend(std::integral_constant<int, kLiteRtNvidiaDsaBFloat16>{});
  } else {
    attend(std::integral_constant<int, kLiteRtNvidiaDsaFloat32>{});
  }
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess || splits == 1) return status;
  Combine<<<blocks, threads, 0, stream>>>(*p, splits, partials, out);
  return cudaGetLastError();
}
