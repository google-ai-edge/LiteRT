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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_BLOCKS_CUH_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_BLOCKS_CUH_

// The device code of the decode attention over FP16 and INT8 caches as
// functions of the item a block takes: a block's share of the split partial
// launch and of the combine. This is the arithmetic of the kernels of
// decode_attention.cu, operation for operation, for the kernels that run the
// same items for several sequence slots in one launch
// (decode_attention_slots.cu); those kernels' translation unit is left as it
// is, so the code is here a second time. A change of that kernel's
// arithmetic must be made here too: decode_attention_slots_test compares the
// two byte for byte over the decode steps' shapes.

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "litert/vendors/nvidia/trtllm/block_sync.cuh"

namespace litert::nvidia::decode_attention {

constexpr int kKeyBatch = 4;       // keys loaded together per warp (QK)
constexpr int kValueBatch = 8;     // keys loaded together per thread (PV)
constexpr int kMaxRows = 16;

__device__ __forceinline__ float ToFloat(__half v) { return __half2float(v); }
__device__ __forceinline__ float ToFloat(__nv_bfloat16 v) {
  return __bfloat162float(v);
}
__device__ __forceinline__ void FromFloat(float v, __half* out) {
  *out = __float2half(v);
}
__device__ __forceinline__ void FromFloat(float v, __nv_bfloat16* out) {
  *out = __float2bfloat16(v);
}
__device__ __forceinline__ void FromFloat2(float a, float b, __half* out) {
  *reinterpret_cast<__half2*>(out) = __floats2half2_rn(a, b);
}
__device__ __forceinline__ void FromFloat2(float a, float b,
                                           __nv_bfloat16* out) {
  *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

// Threads per block: 256 when every thread can own at least one value
// element, 128 for depth 128.
// How a kernel reads its key and value caches. FP16 caches hold rows of
// kDepth halves for keys and values alike (the in-place caches of the FP16
// models). INT8 caches (Gemma 4 E4B) hold per-tensor quantized bytes,
// dequantized as (value - zero_point) * scale; their value cache is either
// rows [S, D] or, as the model stores it, columns [D, S], which the kernel
// stages per chunk through shared memory so the reads stay coalesced.
struct Fp16Cache {
  using Element = __half;
  static constexpr bool kValueColumns = false;
  float k_scale = 1.0f, v_scale = 1.0f;
  int k_zero = 0, v_zero = 0;
  __device__ __forceinline__ float Key(__half v) const {
    return __half2float(v);
  }
  __device__ __forceinline__ float Value(__half v) const {
    return __half2float(v);
  }
};

template <bool kColumns>
struct Int8Cache {
  using Element = int8_t;
  static constexpr bool kValueColumns = kColumns;
  float k_scale, v_scale;
  int k_zero, v_zero;
  __device__ __forceinline__ float Key(int8_t v) const {
    return (static_cast<float>(v) - static_cast<float>(k_zero)) * k_scale;
  }
  __device__ __forceinline__ float Value(int8_t v) const {
    return (static_cast<float>(v) - static_cast<float>(v_zero)) * v_scale;
  }
};

template <int kDepth>
__host__ __device__ constexpr int ThreadsFor() {
  return kDepth >= 256 ? 256 : 128;
}

template <int kDepth, int kRowsCap, bool kFastRow>
__host__ __device__ constexpr int MinBlocksPerSm() {
  return (kFastRow && (kRowsCap == 8 || (kDepth <= 256 && kRowsCap == 12)))
             ? 3
             : 2;
}

// Probabilities are kept key-major ([kChunk][kRowsPad]) so the value phase
// reads a key's rows with 16-byte loads; the pad keeps rows 16-byte aligned.
template <int kRowsCap>
__host__ __device__ constexpr int RowsPadFor() {
  return kRowsCap == 16 ? 20 : kRowsCap == 12 ? 12 : kRowsCap == 8 ? 8 : 4;
}

template <int kDepth, int kRowsCap, bool kValueColumns, int kChunk>
__host__ __device__ constexpr size_t SharedBytesFor() {
  // q as fp32 [rows][E][32], scores/probabilities [kChunk][kRowsPad] fp32,
  // row max and sum, and mask bytes [rows][kChunk]. Column value caches are
  // read straight into registers (below), so no staging tile.
  // Row value caches with few rows also merge the warps' value sums through
  // shared memory at the end: half the warps' partials ([warps / 2][rows]
  // [depth] fp32), the other half added in, each slot by one warp, then the
  // slots summed in order (a fixed order: the same bits every run).
  return static_cast<size_t>(kRowsCap) * kDepth * sizeof(float) +
         static_cast<size_t>(kChunk) * RowsPadFor<kRowsCap>() * sizeof(float) +
         3 * kRowsCap * sizeof(float) +
         static_cast<size_t>(kRowsCap) * kChunk * sizeof(bool) +
         (!kValueColumns && kRowsCap <= 4
              ? static_cast<size_t>(ThreadsFor<kDepth>() / 32 / 2) * kRowsCap *
                    kDepth * sizeof(float)
              : 0);
}

// Column value caches ([depth][seq]): a thread's depth elements of a chunk
// are contiguous along the sequence, so it fetches them as 16-byte vectors,
// all issued together. A chunk tail or a sequence whose rows are not 16-byte
// aligned falls back to element loads.
template <typename Cache, int kThreadElems, int kValueVecs, int kVecKeys>
__device__ __forceinline__ void LoadColumnValues(
    const typename Cache::Element* __restrict__ v_head, int cache_len, int j0,
    int chunk, int tid, bool vectors,
    int4 (&v_vec)[kThreadElems][kValueVecs]) {
  using Element = typename Cache::Element;
#pragma unroll
  for (int e = 0; e < kThreadElems; ++e) {
    const Element* v_row =
        v_head + static_cast<size_t>(tid * kThreadElems + e) * cache_len + j0;
#pragma unroll
    for (int c = 0; c < kValueVecs; ++c) {
      const int jv = c * kVecKeys;
      if (vectors && jv + kVecKeys <= chunk) {
        v_vec[e][c] = reinterpret_cast<const int4*>(v_row)[c];
      } else {
        v_vec[e][c] = make_int4(0, 0, 0, 0);
        Element* tail = reinterpret_cast<Element*>(&v_vec[e][c]);
#pragma unroll
        for (int i = 0; i < kVecKeys; ++i) {
          if (jv + i < chunk) {
            tail[i] = v_row[jv + i];
          }
        }
      }
    }
  }
}

// Accumulates one key's per-row softmax probabilities from p_s into `acc`.
template <int kRowsCap, int kRowsPad, int kElems>
__device__ __forceinline__ void AccumulateKeyValues(
    const float* __restrict__ p_s, int jj, int rows,
    const float (&vf)[kElems], float (&acc)[kRowsCap][kElems]) {
  float p_reg[kRowsCap];
#pragma unroll
  for (int r4 = 0; r4 < kRowsCap / 4; ++r4) {
    const float4 packed =
        reinterpret_cast<const float4*>(p_s + jj * kRowsPad)[r4];
    p_reg[r4 * 4] = packed.x;
    p_reg[r4 * 4 + 1] = packed.y;
    p_reg[r4 * 4 + 2] = packed.z;
    p_reg[r4 * 4 + 3] = packed.w;
  }
#pragma unroll
  for (int r = 0; r < kRowsCap; ++r) {
    if (r < rows) {
#pragma unroll
      for (int e = 0; e < kElems; ++e) {
        acc[r][e] = fmaf(p_reg[r], vf[e], acc[r][e]);
      }
    }
  }
}

// Clang may retain loops despite the kernel's best-effort unroll hints, and
// reports the failed transformation at the kernel's declaration.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
// What one block does for a (split, head) of the partial launch (its
// ThreadsFor<kDepth>() threads wait for each other by Sync): chunks split, split +
// split_stride, ... of the head's keys. Shared memory (`smem`,
// SharedBytesFor bytes): q as [rows][E][32]
// halves (lane-major so each lane reads its own slice without bank
// conflicts), then scores/probabilities [rows][kChunk], then row max and
// sum, then the chunk's mask. Partial results go to the workspace:
// acc [heads][splits][rows][depth], then m [heads][splits][rows], then
// l [heads][splits][rows].
//
// At decode sizes the kernel is latency-bound (a 2 MB cache is microseconds
// of bandwidth, each dependent memory round trip about one), so a block
// reads a chunk in two round trips: the mask, then (if any row sees the
// chunk) all of its values and keys at once.
template <typename T, int kDepth, int kRowsCap, typename Cache, int kChunk,
          typename Sync = CtaSync, bool kFastRow = false>
__device__ __forceinline__ void DecodeAttentionPartialBlock(
    const T* __restrict__ q, const typename Cache::Element* __restrict__ k,
    const typename Cache::Element* __restrict__ v, Cache cache,
    const bool* __restrict__ mask, int mask_rows, int rows, int seq,
    int cache_len, const int32_t* __restrict__ window_start, float fill,
    int splits, float* __restrict__ ws_acc, float* __restrict__ ws_m,
    float* __restrict__ ws_l, int split, int head, int split_stride,
    float* smem) {
  // `seq` keys are read, starting at window_start[0] (0 without a window),
  // out of caches and a mask that hold `cache_len` keys per head.
  using Element = typename Cache::Element;
  constexpr int kThreads = ThreadsFor<kDepth>();
  constexpr int kWarps = kThreads / 32;
  constexpr int kLaneElems = kDepth / 32;     // key elements per lane (QK)
  constexpr int kThreadElems = kDepth / kThreads;  // value elements per thread
  constexpr int kRowsPad = RowsPadFor<kRowsCap>();
  static_assert(!kFastRow || (!Cache::kValueColumns && kRowsCap >= 8 &&
                              std::is_same<Element, __half>::value),
                "fast-row path requires many-row FP16 row caches");
  // Keys a warp loads together: a column cache's whole chunk share for a few
  // rows; many rows (8, 16) take a smaller batch and hoist key conversion
  // out of the row loop, keeping live registers low.
  constexpr bool kManyRows = kRowsCap >= 8;
  constexpr int kBatch = Cache::kValueColumns && kRowsCap <= 4 ? kChunk / kWarps
                         : kFastRow                             ? 1
                         : kManyRows                            ? 2
                                                                : kKeyBatch;
  // Column values: keys per 16-byte vector and vectors per chunk row.
  constexpr int kVecKeys = 16 / static_cast<int>(sizeof(Element));
  constexpr int kValueVecs = kChunk / kVecKeys;
  constexpr int kValueRows = Cache::kValueColumns ? kThreadElems : 1;
  constexpr int kValueCols = Cache::kValueColumns ? kValueVecs : 1;
  // Row value caches with few rows: a lane owns kLaneVals depth elements (a
  // 16-byte vector of a key's row) and the warps split the chunk's keys,
  // kVBatch each, loaded together, so a chunk's values take one round trip
  // instead of kChunk / kValueBatch dependent ones; the warps' sums merge
  // through shared memory at the end. Column caches and many rows keep a
  // thread per depth slice over every key.
  constexpr bool kWarpValues = !Cache::kValueColumns && kRowsCap <= 4;
  constexpr int kLaneVals = kWarpValues ? kDepth / 32 : kThreadElems;
  constexpr int kVBatch = kWarpValues ? kChunk / kWarps : kValueBatch;
  float* q_s = smem;                                   // rows * depth
  float* p_s = q_s + kRowsCap * kDepth;                // kChunk * kRowsPad
  float* m_s = p_s + kChunk * kRowsPad;                // rows
  float* l_s = m_s + kRowsCap;                         // rows
  float* scale_s = l_s + kRowsCap;                     // rows
  bool* mask_s = reinterpret_cast<bool*>(scale_s + kRowsCap);  // rows*kChunk
  float* merge_s = reinterpret_cast<float*>(
      mask_s + kRowsCap * kChunk);  // [warps / 2][rows][depth]

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int num_chunks = (seq + kChunk - 1) / kChunk;
  const int s0 = window_start == nullptr ? 0 : window_start[0];
  const Element* k_head =
      k + (static_cast<size_t>(head) * cache_len + s0) * kDepth;
  const Element* v_head =
      Cache::kValueColumns
          ? v + static_cast<size_t>(head) * kDepth * cache_len + s0
          : v + (static_cast<size_t>(head) * cache_len + s0) * kDepth;
  const bool value_vectors =
      Cache::kValueColumns &&
      (static_cast<size_t>(cache_len) * sizeof(Element)) % 16 == 0 &&
      (static_cast<size_t>(s0) * sizeof(Element)) % 16 == 0;
  int4 v_vec[kValueRows][kValueCols];

  // q[h][r][d] -> q_s[r][ (d / kLaneElems) + 32 * (d % kLaneElems) ]: lane
  // (d / kLaneElems) owns element (d % kLaneElems) of its slice.
  // 16-byte loads (8 elements) issued together; the fills are latency-bound
  // otherwise.
  const T* q_head = q + static_cast<size_t>(head) * rows * kDepth;
  const int q_vectors = rows * kDepth / 8;
#pragma unroll 4
  for (int i = tid; i < q_vectors; i += kThreads) {
    const int4 packed = reinterpret_cast<const int4*>(q_head)[i];
    const T* values = reinterpret_cast<const T*>(&packed);
    const int r = (i * 8) / kDepth;
    const int d0 = (i * 8) % kDepth;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int d = d0 + e;
      q_s[r * kDepth + (d / kLaneElems) + 32 * (d % kLaneElems)] =
          ToFloat(values[e]);
    }
  }
  // Running softmax state: row max/sum in shared memory, weighted values in
  // registers (thread t owns depth slice [t * kThreadElems, +kThreadElems)).
  float acc[kRowsCap][kLaneVals];
#pragma unroll
  for (int r = 0; r < kRowsCap; ++r) {
#pragma unroll
    for (int e = 0; e < kLaneVals; ++e) {
      acc[r][e] = 0.0f;
    }
  }
  if (tid < rows) {
    m_s[tid] = -INFINITY;
    l_s[tid] = 0.0f;
  }
  Sync::Sync();
  for (int c = split; c < num_chunks; c += split_stride) {
  const int j0 = c * kChunk;
  const int chunk = min(kChunk, seq - j0);
  // The chunk's mask bytes, loaded once instead of per key. A chunk that no
  // row can see (a sliding window hides most of a long cache) is skipped
  // before any key or value is read, so such layers cost the window, not the
  // context.
  bool visible = mask == nullptr;
  if (tid < kChunk) {
#pragma unroll
    for (int r = 0; r < kRowsCap; ++r) {
      if (r < rows) {
        const int jj = tid;
        bool keep = true;
        if (mask != nullptr && jj < chunk) {
          keep = mask[static_cast<size_t>(mask_rows == 1 ? 0 : r) * cache_len +
                      s0 + j0 + jj];
          visible |= keep;
        }
        mask_s[r * kChunk + jj] = keep;
      }
    }
  }
  if (!Sync::SyncOr(visible ? 1 : 0)) {
    continue;
  }
  // A column cache's values for the whole chunk are issued now, before the
  // keys, so both round trips overlap; with many rows they wait until the
  // scores are done instead (the registers hold the converted keys and the
  // partial sums meanwhile).
  if constexpr (Cache::kValueColumns && !kManyRows) {
    LoadColumnValues<Cache, kThreadElems, kValueVecs, kVecKeys>(
        v_head, cache_len, j0, chunk, tid, value_vectors, v_vec);
  }

  // Scores: each warp takes keys warp, warp + kWarps, ... of the chunk,
  // kBatch of them loaded together; keys past the chunk are computed and
  // dropped. A lane's slice of a key is kLaneElems * sizeof(Element) bytes:
  // 16-byte loads where it is at least 16 bytes, one 8- or 4-byte load
  // otherwise. The keys stay packed in registers and are converted per row,
  // which keeps the register count under the launch bound.
  constexpr int kLaneBytes = kLaneElems * static_cast<int>(sizeof(Element));
  constexpr int kVecs = kLaneBytes / 16;
  using Narrow = typename std::conditional<kLaneBytes == 8, int2, int>::type;
  for (int jb = warp; jb < chunk; jb += kWarps * kBatch) {
    int4 k_vec[kBatch][kVecs > 0 ? kVecs : 1];
    Narrow k_narrow[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int jj = min(jb + b * kWarps, chunk - 1);
      const Element* k_row =
          k_head + static_cast<size_t>(j0 + jj) * kDepth + lane * kLaneElems;
      if (kVecs > 0) {
#pragma unroll
        for (int c2 = 0; c2 < kVecs; ++c2) {
          k_vec[b][c2] = reinterpret_cast<const int4*>(k_row)[c2];
        }
      } else {
        k_narrow[b] = reinterpret_cast<const Narrow*>(k_row)[0];
      }
    }
    if constexpr (kManyRows) {
      // Convert each key once before the row loop and reduce WarpSum per key
      // so neither partial[kBatch][kRowsCap] nor k_f[kBatch][kLaneElems]
      // stays live across keys. Same FMA and WarpSum order as the unpacked
      // loop (bit-exact).
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        float k_f[kLaneElems];
        const Element* h =
            kVecs > 0 ? reinterpret_cast<const Element*>(k_vec[b])
                      : reinterpret_cast<const Element*>(&k_narrow[b]);
        if constexpr (std::is_same<Element, __half>::value) {
          const __half2* h2 = reinterpret_cast<const __half2*>(h);
#pragma unroll
          for (int e2 = 0; e2 < kLaneElems / 2; ++e2) {
            const float2 f2 = __half22float2(h2[e2]);
            k_f[2 * e2] = f2.x;
            k_f[2 * e2 + 1] = f2.y;
          }
        } else {
#pragma unroll
          for (int e = 0; e < kLaneElems; ++e) {
            k_f[e] = cache.Key(h[e]);
          }
        }
        const int jj = jb + b * kWarps;
#pragma unroll
        for (int r = 0; r < kRowsCap; ++r) {
          if (r < rows) {
            const float* q_row = q_s + r * kDepth + lane;
            float dot = 0.0f;
#pragma unroll
            for (int e = 0; e < kLaneElems; ++e) {
              dot = fmaf(q_row[32 * e], k_f[e], dot);
            }
            const float score = WarpSum(dot);
            if (lane == 0 && jj < chunk) {
              p_s[jj * kRowsPad + r] = mask_s[r * kChunk + jj] ? score : fill;
            }
          }
        }
      }
    } else {
      float partial[kBatch][kRowsCap];
#pragma unroll
      for (int r = 0; r < kRowsCap; ++r) {
        float q_reg[kLaneElems];
        if (r < rows) {
          const float* q_row = q_s + r * kDepth + lane;
#pragma unroll
          for (int e = 0; e < kLaneElems; ++e) {
            q_reg[e] = q_row[32 * e];
          }
        }
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          float dot = 0.0f;
          if (r < rows) {
            const Element* h =
                kVecs > 0 ? reinterpret_cast<const Element*>(k_vec[b])
                          : reinterpret_cast<const Element*>(&k_narrow[b]);
#pragma unroll
            for (int e = 0; e < kLaneElems; ++e) {
              dot = fmaf(q_reg[e], cache.Key(h[e]), dot);
            }
          }
          partial[b][r] = dot;
        }
      }
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
#pragma unroll
        for (int r = 0; r < kRowsCap; ++r) {
          if (r < rows) {
            const float score = WarpSum(partial[b][r]);
            if (lane == 0) {
              const int jj = jb + b * kWarps;
              if (jj < chunk) {
                p_s[jj * kRowsPad + r] = mask_s[r * kChunk + jj] ? score : fill;
              }
            }
          }
        }
      }
    }
  }
  Sync::Sync();

  // Online softmax: fold the chunk into the running row max/sum; the
  // probabilities are scaled to the new max and the accumulators by
  // scale_s[r] = exp(old max - new max). Warp w handles rows w, w+kWarps...
  for (int r = warp; r < rows; r += kWarps) {
    float m = -INFINITY;
    for (int jj = lane; jj < chunk; jj += 32) {
      m = fmaxf(m, p_s[jj * kRowsPad + r]);
    }
    m = WarpMax(m);
    const float m_old = m_s[r];
    const float m_new = fmaxf(m_old, m);
    float l = 0.0f;
    for (int jj = lane; jj < chunk; jj += 32) {
      // A chunk with every key masked to -inf contributes nothing.
      const float p =
          m_new == -INFINITY ? 0.0f : __expf(p_s[jj * kRowsPad + r] - m_new);
      p_s[jj * kRowsPad + r] = p;
      l += p;
    }
    l = WarpSum(l);
    if (lane == 0) {
      const float scale =
          m_old == -INFINITY ? 0.0f : __expf(m_old - m_new);
      m_s[r] = m_new;
      l_s[r] = l_s[r] * scale + l;
      scale_s[r] = scale;
    }
  }
  Sync::Sync();
#pragma unroll
  for (int r = 0; r < kRowsCap; ++r) {
    if (r < rows) {
      const float scale = scale_s[r];
#pragma unroll
      for (int e = 0; e < kLaneVals; ++e) {
        acc[r][e] *= scale;
      }
    }
  }

  // Weighted values: thread t owns depth slice [t * kThreadElems, +kThreadElems).
  // Row loops are unrolled to the compile-time cap so `acc` stays in
  // registers (a runtime-indexed register array is demoted to local memory).
  if constexpr (Cache::kValueColumns && kManyRows) {
    LoadColumnValues<Cache, kThreadElems, kValueVecs, kVecKeys>(
        v_head, cache_len, j0, chunk, tid, value_vectors, v_vec);
  }
  if constexpr (Cache::kValueColumns) {
    // The chunk's values are in registers; a key's probabilities come from
    // one broadcast 16-byte shared-memory read per four rows.
#pragma unroll
    for (int jj = 0; jj < kChunk; ++jj) {
      if (jj >= chunk) {
        break;
      }
      float p_reg[kRowsCap];
#pragma unroll
      for (int r4 = 0; r4 < kRowsCap / 4; ++r4) {
        const float4 packed =
            reinterpret_cast<const float4*>(p_s + jj * kRowsPad)[r4];
        p_reg[r4 * 4] = packed.x;
        p_reg[r4 * 4 + 1] = packed.y;
        p_reg[r4 * 4 + 2] = packed.z;
        p_reg[r4 * 4 + 3] = packed.w;
      }
#pragma unroll
      for (int e = 0; e < kThreadElems; ++e) {
        const Element* vals =
            reinterpret_cast<const Element*>(&v_vec[e][jj / kVecKeys]);
        const float v_f = cache.Value(vals[jj % kVecKeys]);
#pragma unroll
        for (int r = 0; r < kRowsCap; ++r) {
          if (r < rows) {
            acc[r][e] = fmaf(p_reg[r], v_f, acc[r][e]);
          }
        }
      }
    }
  } else if constexpr (kWarpValues) {
    constexpr int kLaneValBytes = kLaneVals * static_cast<int>(sizeof(Element));
    constexpr int kValVecs = kLaneValBytes / 16;
    using NarrowV =
        typename std::conditional<kLaneValBytes == 8, int2, int>::type;
    for (int jb = warp; jb < chunk; jb += kWarps * kVBatch) {
      int4 v_wide[kVBatch][kValVecs > 0 ? kValVecs : 1];
      NarrowV v_short[kVBatch];
#pragma unroll
      for (int b = 0; b < kVBatch; ++b) {
        const int jj = min(jb + b * kWarps, chunk - 1);
        const Element* v_row =
            v_head + static_cast<size_t>(j0 + jj) * kDepth + lane * kLaneVals;
        if (kValVecs > 0) {
#pragma unroll
          for (int c2 = 0; c2 < kValVecs; ++c2) {
            v_wide[b][c2] = reinterpret_cast<const int4*>(v_row)[c2];
          }
        } else {
          v_short[b] = reinterpret_cast<const NarrowV*>(v_row)[0];
        }
      }
#pragma unroll
      for (int b = 0; b < kVBatch; ++b) {
        const int jj = jb + b * kWarps;
        if (jj >= chunk) {
          break;
        }
        float p_reg[kRowsCap];
#pragma unroll
        for (int r4 = 0; r4 < kRowsCap / 4; ++r4) {
          const float4 packed =
              reinterpret_cast<const float4*>(p_s + jj * kRowsPad)[r4];
          p_reg[r4 * 4] = packed.x;
          p_reg[r4 * 4 + 1] = packed.y;
          p_reg[r4 * 4 + 2] = packed.z;
          p_reg[r4 * 4 + 3] = packed.w;
        }
        const Element* vals =
            kValVecs > 0 ? reinterpret_cast<const Element*>(v_wide[b])
                         : reinterpret_cast<const Element*>(&v_short[b]);
#pragma unroll
        for (int e = 0; e < kLaneVals; ++e) {
          const float v_f = cache.Value(vals[e]);
#pragma unroll
          for (int r = 0; r < kRowsCap; ++r) {
            if (r < rows) {
              acc[r][e] = fmaf(p_reg[r], v_f, acc[r][e]);
            }
          }
        }
      }
    }
  } else if constexpr (kFastRow) {
    // Coalesced int2 (4-half) value loads shared within adjacent pairs
    // (kThreadElems == 2: depth 512) or quads (kThreadElems == 1: depth 128,
    // 256) via __shfl_xor_sync, preserving each thread's depth ownership and
    // exact sequential jj = 0..chunk-1 FMA order (bit-identical to legacy).
    static_assert(kThreadElems == 1 || kThreadElems == 2,
                  "fast-row expects 1 or 2 halves per thread");
    if constexpr (kThreadElems == 2) {
      constexpr int kPairBatch = 2;
      const int pair = tid >> 1;
      const int sub = tid & 1;
      for (int jb = 0; jb < chunk; jb += 2 * kPairBatch) {
        int2 v_pair[kPairBatch];
#pragma unroll
        for (int b = 0; b < kPairBatch; ++b) {
          const int load_j = min(jb + 2 * b + sub, chunk - 1);
          const Element* v_row =
              v_head + static_cast<size_t>(j0 + load_j) * kDepth + pair * 4;
          v_pair[b] = reinterpret_cast<const int2*>(v_row)[0];
        }
#pragma unroll
        for (int b = 0; b < kPairBatch; ++b) {
          const int jj0 = jb + 2 * b;
          if (jj0 >= chunk) {
            break;
          }
          const uint32_t w0 = static_cast<uint32_t>(v_pair[b].x);
          const uint32_t w1 = static_cast<uint32_t>(v_pair[b].y);
          const uint32_t recv =
              __shfl_xor_sync(0xffffffffu, sub != 0 ? w0 : w1, 1);
          const uint32_t k_words[2] = {sub != 0 ? recv : w0,
                                       sub != 0 ? w1 : recv};
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int jj = jj0 + k;
            if (jj >= chunk) {
              break;
            }
            __half2 h2;
            std::memcpy(&h2, &k_words[k], sizeof(h2));
            const float2 pair_vf = __half22float2(h2);
            float vf[kLaneVals];
            vf[0] = pair_vf.x;
            if constexpr (kLaneVals > 1) {
              vf[1] = pair_vf.y;
            }
            AccumulateKeyValues<kRowsCap, kRowsPad, kLaneVals>(p_s, jj, rows,
                                                               vf, acc);
          }
        }
      }
    } else {
      constexpr int kQuadBatch = kRowsCap >= 12 ? 1 : 2;
      const int quad = tid >> 2;
      const int sub = tid & 3;
      for (int jb = 0; jb < chunk; jb += 4 * kQuadBatch) {
        int2 v_quad[kQuadBatch];
#pragma unroll
        for (int b = 0; b < kQuadBatch; ++b) {
          const int load_j = min(jb + 4 * b + sub, chunk - 1);
          const Element* v_row =
              v_head + static_cast<size_t>(j0 + load_j) * kDepth + quad * 4;
          v_quad[b] = reinterpret_cast<const int2*>(v_row)[0];
        }
#pragma unroll
        for (int b = 0; b < kQuadBatch; ++b) {
          const int jj0 = jb + 4 * b;
          if (jj0 >= chunk) {
            break;
          }
          const uint32_t w0 = static_cast<uint32_t>(v_quad[b].x);
          const uint32_t w1 = static_cast<uint32_t>(v_quad[b].y);
          const uint32_t recv2 =
              __shfl_xor_sync(0xffffffffu, (sub & 2) != 0 ? w0 : w1, 2);
          const uint32_t k01_src = (sub & 2) != 0 ? recv2 : w0;
          const uint32_t k23_src = (sub & 2) != 0 ? w1 : recv2;
          const uint32_t other01 = __shfl_xor_sync(0xffffffffu, k01_src, 1);
          const uint32_t other23 = __shfl_xor_sync(0xffffffffu, k23_src, 1);
          const uint32_t k_words[4] = {
              (sub & 1) != 0 ? other01 : k01_src,
              (sub & 1) != 0 ? k01_src : other01,
              (sub & 1) != 0 ? other23 : k23_src,
              (sub & 1) != 0 ? k23_src : other23,
          };
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int jj = jj0 + k;
            if (jj >= chunk) {
              break;
            }
            const unsigned short bits = static_cast<unsigned short>(
                (sub & 1) != 0 ? (k_words[k] >> 16) : (k_words[k] & 0xffffu));
            const float vf[kLaneVals] = {cache.Value(__ushort_as_half(bits))};
            AccumulateKeyValues<kRowsCap, kRowsPad, kLaneVals>(p_s, jj, rows,
                                                               vf, acc);
          }
        }
      }
    }
  } else {
    // Row caches with many rows: a thread owns kThreadElems depth elements
    // and reads them for kValueBatch keys at a time, a round trip per
    // batch. The next batch loads while the current one accumulates, so
    // two round trips overlap.
    const bool packed_pair =
        std::is_same<Element, __half>::value && kThreadElems == 2 &&
        (reinterpret_cast<uintptr_t>(v_head) & 3) == 0;
    alignas(4) Element v_cur[kValueBatch][kThreadElems];
    alignas(4) Element v_next[kValueBatch][kThreadElems];
    auto load_batch = [&](int jb, Element (&dst)[kValueBatch][kThreadElems]) {
#pragma unroll
      for (int b = 0; b < kValueBatch; ++b) {
        const int jj = min(jb + b, chunk - 1);
        const Element* v_row =
            v_head + static_cast<size_t>(j0 + jj) * kDepth + tid * kThreadElems;
        if constexpr (std::is_same<Element, __half>::value &&
                      kThreadElems == 2) {
          if (packed_pair) {
            *reinterpret_cast<__half2*>(dst[b]) =
                *reinterpret_cast<const __half2*>(v_row);
            continue;
          }
        }
#pragma unroll
        for (int e = 0; e < kThreadElems; ++e) {
          dst[b][e] = v_row[e];
        }
      }
    };
    load_batch(0, v_cur);
    for (int jb = 0; jb < chunk; jb += kValueBatch) {
      const bool more = jb + kValueBatch < chunk;
      if (more) {
        load_batch(jb + kValueBatch, v_next);
      }
#pragma unroll
      for (int b = 0; b < kValueBatch; ++b) {
        const int jj = jb + b;
        if (jj >= chunk) {
          break;
        }
        float v_f[kThreadElems];
        if constexpr (std::is_same<Element, __half>::value &&
                      kThreadElems == 2) {
          const float2 pair =
              __half22float2(*reinterpret_cast<const __half2*>(v_cur[b]));
          v_f[0] = pair.x;
          v_f[1] = pair.y;
        } else {
#pragma unroll
          for (int e = 0; e < kThreadElems; ++e) {
            v_f[e] = cache.Value(v_cur[b][e]);
          }
        }
        float p_reg[kRowsCap];
#pragma unroll
        for (int r4 = 0; r4 < kRowsCap / 4; ++r4) {
          const float4 packed =
              reinterpret_cast<const float4*>(p_s + jj * kRowsPad)[r4];
          p_reg[r4 * 4] = packed.x;
          p_reg[r4 * 4 + 1] = packed.y;
          p_reg[r4 * 4 + 2] = packed.z;
          p_reg[r4 * 4 + 3] = packed.w;
        }
#pragma unroll
        for (int r = 0; r < kRowsCap; ++r) {
          if (r < rows) {
#pragma unroll
            for (int e = 0; e < kThreadElems; ++e) {
              acc[r][e] = fmaf(p_reg[r], v_f[e], acc[r][e]);
            }
          }
        }
      }
      if (more) {
#pragma unroll
        for (int b = 0; b < kValueBatch; ++b) {
#pragma unroll
          for (int e = 0; e < kThreadElems; ++e) {
            v_cur[b][e] = v_next[b][e];
          }
        }
      }
    }
  }
  Sync::Sync();  // p_s and mask_s are rewritten by the next chunk
  }
  const size_t part = (static_cast<size_t>(head) * splits + split) * rows;
  if constexpr (kWarpValues) {
    // The warps' value sums, merged through shared memory in a fixed order
    // (shared-memory atomics would add them in whatever order the warps
    // arrive, and the 26B's logits then differed from run to run): the first
    // half of the warps store their partials, the second half add theirs
    // into the slot of their partner warp, and the slots are summed in
    // order.
    constexpr int kHalf = kWarps / 2;
    static_assert(kWarps % 2 == 0, "the merge pairs the warps");
    const int slot = warp < kHalf ? warp : warp - kHalf;
    float* mine = merge_s + static_cast<size_t>(slot) * kRowsCap * kDepth;
    if (warp < kHalf) {
#pragma unroll
      for (int r = 0; r < kRowsCap; ++r) {
        if (r < rows) {
#pragma unroll
          for (int e = 0; e < kLaneVals; ++e) {
            mine[r * kDepth + lane * kLaneVals + e] = acc[r][e];
          }
        }
      }
    }
    Sync::Sync();
    if (warp >= kHalf) {
#pragma unroll
      for (int r = 0; r < kRowsCap; ++r) {
        if (r < rows) {
#pragma unroll
          for (int e = 0; e < kLaneVals; ++e) {
            mine[r * kDepth + lane * kLaneVals + e] += acc[r][e];
          }
        }
      }
    }
    Sync::Sync();
    for (int i = tid; i < rows * kDepth; i += kThreads) {
      const int r = i / kDepth;
      const int d = i - r * kDepth;
      float sum = 0.0f;
#pragma unroll
      for (int s = 0; s < kHalf; ++s) {
        sum += merge_s[(static_cast<size_t>(s) * kRowsCap + r) * kDepth + d];
      }
      ws_acc[part * kDepth + i] = sum;
    }
  } else {
#pragma unroll
    for (int r = 0; r < kRowsCap; ++r) {
      if (r < rows) {
        float* out_row = ws_acc + (part + r) * kDepth + tid * kThreadElems;
#pragma unroll
        for (int e = 0; e < kThreadElems; ++e) {
          out_row[e] = acc[r][e];
        }
      }
    }
  }
  if (tid < rows) {
    ws_m[part + tid] = m_s[tid];
    ws_l[part + tid] = l_s[tid];
  }
}
#pragma clang diagnostic pop

// What one block (kCombineThreads threads) does for a (row, head): combine
// the split partials. The warps take
// interleaved splits (each lane a depth slice) so many partial rows are in
// flight, then the warp sums are reduced through shared memory: `scratch`,
// CombineSharedFloats<kDepth>() floats of it.
constexpr int kCombineThreads = 256;
constexpr int kCombineWarps = kCombineThreads / 32;

template <int kDepth>
__host__ __device__ constexpr int CombineSharedFloats() {
  return kCombineWarps * (kDepth + 2);
}

template <typename T, int kDepth, typename Sync = CtaSync>
__device__ __forceinline__ void DecodeAttentionCombineBlock(
    const float* __restrict__ ws_acc, const float* __restrict__ ws_m,
    const float* __restrict__ ws_l, int rows, int splits, T* __restrict__ out,
    int r, int head, float* scratch) {
  constexpr int kLaneElems = kDepth / 32;
  float* max_s = scratch;                // [kCombineWarps]
  float* sum_s = max_s + kCombineWarps;  // [kCombineWarps]
  float(*acc_s)[kDepth] =                // [kCombineWarps][kDepth]
      reinterpret_cast<float(*)[kDepth]>(sum_s + kCombineWarps);
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const size_t base = static_cast<size_t>(head) * splits * rows + r;
  // Global row max over the splits.
  float m = -INFINITY;
  for (int s = tid; s < splits; s += kCombineThreads) {
    m = fmaxf(m, ws_m[base + static_cast<size_t>(s) * rows]);
  }
  m = WarpMax(m);
  if (lane == 0) {
    max_s[warp] = m;
  }
  Sync::Sync();
  m = max_s[0];
#pragma unroll
  for (int w = 1; w < kCombineWarps; ++w) {
    m = fmaxf(m, max_s[w]);
  }
  // Weighted sums; warp w takes splits w, w + kCombineWarps, ...
  float l = 0.0f;
  float acc[kLaneElems];
#pragma unroll
  for (int e = 0; e < kLaneElems; ++e) {
    acc[e] = 0.0f;
  }
  const bool aligned_ws = (reinterpret_cast<uintptr_t>(ws_acc) & 15) == 0;
  for (int s = warp; s < splits; s += kCombineWarps) {
    const size_t idx = base + static_cast<size_t>(s) * rows;
    const float ms = ws_m[idx];
    const float w = ms == -INFINITY ? 0.0f : __expf(ms - m);
    l = fmaf(w, ws_l[idx], l);
    const float* part = ws_acc + idx * kDepth + lane * kLaneElems;
    if (kLaneElems % 4 == 0 && aligned_ws) {
      const float4* part4 = reinterpret_cast<const float4*>(part);
#pragma unroll
      for (int v4 = 0; v4 < kLaneElems / 4; ++v4) {
        const float4 vals = part4[v4];
        acc[v4 * 4] = fmaf(w, vals.x, acc[v4 * 4]);
        acc[v4 * 4 + 1] = fmaf(w, vals.y, acc[v4 * 4 + 1]);
        acc[v4 * 4 + 2] = fmaf(w, vals.z, acc[v4 * 4 + 2]);
        acc[v4 * 4 + 3] = fmaf(w, vals.w, acc[v4 * 4 + 3]);
      }
    } else {
#pragma unroll
      for (int e = 0; e < kLaneElems; ++e) {
        acc[e] = fmaf(w, part[e], acc[e]);
      }
    }
  }
  if (lane == 0) {
    sum_s[warp] = l;
  }
#pragma unroll
  for (int e = 0; e < kLaneElems; ++e) {
    acc_s[warp][lane * kLaneElems + e] = acc[e];
  }
  Sync::Sync();
  l = 0.0f;
#pragma unroll
  for (int w = 0; w < kCombineWarps; ++w) {
    l += sum_s[w];
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  T* out_row = out + (static_cast<size_t>(head) * rows + r) * kDepth;
  if ((reinterpret_cast<uintptr_t>(out_row) & 3) == 0) {
    for (int d2 = tid; d2 < kDepth / 2; d2 += kCombineThreads) {
      float total0 = 0.0f;
      float total1 = 0.0f;
#pragma unroll
      for (int w = 0; w < kCombineWarps; ++w) {
        total0 += acc_s[w][2 * d2];
        total1 += acc_s[w][2 * d2 + 1];
      }
      FromFloat2(total0 * inv, total1 * inv, out_row + 2 * d2);
    }
  } else {
    for (int d = tid; d < kDepth; d += kCombineThreads) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kCombineWarps; ++w) {
        total += acc_s[w][d];
      }
      FromFloat(total * inv, out_row + d);
    }
  }
}


}  // namespace litert::nvidia::decode_attention

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_DECODE_ATTENTION_BLOCKS_CUH_
