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

#include "litert/vendors/nvidia/trtllm/decode_attention.h"
#include "litert/vendors/nvidia/trtllm/tiled_attention.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "litert/vendors/nvidia/trtllm/lpt_block_order.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

constexpr int kMaxSplits = 168;
constexpr int kMaxDevices = 64;
constexpr int kChunk = 64;
constexpr int kKeyBatch = 4;
constexpr int kValueBatch = 8;
constexpr int kMaxRows = 16;
constexpr int kCombineThreads = 256;
constexpr int kCombineWarps = kCombineThreads / 32;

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

inline int EnvDecimal(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return -1;
  int number = 0;
  for (const char* c = value; *c != '\0'; ++c) {
    if (*c < '0' || *c > '9' || number > 100000) return -1;
    number = number * 10 + (*c - '0');
  }
  return number;
}

int CarveoutPreference() {
  static const int carveout = [] {
    const int value = EnvDecimal("LITERT_NVIDIA_ATTENTION_CARVEOUT");
    return value >= 0 && value <= 100 ? value : 100;
  }();
  return carveout;
}

int SplitCount(int seq) {
  const int chunks = (seq + kChunk - 1) / kChunk;
  return chunks < kMaxSplits ? chunks : kMaxSplits;
}

template <int kDepth>
__host__ __device__ constexpr int ThreadsFor() {
  return kDepth >= 256 ? 256 : 128;
}

template <int kRowsCap>
__host__ __device__ constexpr int RowsPadFor() {
  return kRowsCap == 16 ? 20 : 4;
}

template <int kDepth, int kRowsCap>
__host__ __device__ constexpr size_t SharedBytesFor() {
  return static_cast<size_t>(kRowsCap) * kDepth * sizeof(float) +
         static_cast<size_t>(kChunk) * RowsPadFor<kRowsCap>() * sizeof(float) +
         3 * kRowsCap * sizeof(float) +
         static_cast<size_t>(kRowsCap) * kChunk * sizeof(bool) +
         (kRowsCap <= 4 ? static_cast<size_t>(ThreadsFor<kDepth>() / 32 / 2) *
                              kRowsCap * kDepth * sizeof(float)
                        : 0);
}

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

// Split-K decode attention partial kernel over FP16 row caches with optional
// relative-position score bias and device-position dynamic sliding window.
// Kept in its own small CUDA translation unit so lazy module loading touches
// only the bias/sink kernels instead of loading decode_attention.cu's full
// quantized/Gemma 4 kernel matrix.
template <typename T, int kDepth, int kRowsCap>
__global__ void __launch_bounds__(ThreadsFor<kDepth>(), 2)
    DecodeAttentionBiasPartial(const T* __restrict__ q,
                               const __half* __restrict__ k,
                               const __half* __restrict__ v,
                               const bool* __restrict__ mask, int mask_rows,
                               int rows, int seq, float fill,
                               const T* __restrict__ rel_bias, int rel_len,
                               const int32_t* __restrict__ pos_ptr,
                               int pos_window, int splits,
                               float* __restrict__ ws_acc,
                               float* __restrict__ ws_m,
                               float* __restrict__ ws_l) {
  constexpr int kThreads = ThreadsFor<kDepth>();
  constexpr int kWarps = kThreads / 32;
  constexpr int kLaneElems = kDepth / 32;
  constexpr int kThreadElems = kDepth / kThreads;
  constexpr int kRowsPad = RowsPadFor<kRowsCap>();
  constexpr bool kManyRows = kRowsCap >= 8;
  constexpr int kBatch = kManyRows ? 2 : kKeyBatch;
  constexpr bool kWarpValues = kRowsCap <= 4;
  constexpr int kLaneVals = kWarpValues ? kDepth / 32 : kThreadElems;
  constexpr int kVBatch = kWarpValues ? kChunk / kWarps : kValueBatch;

  extern __shared__ float smem[];
  float* q_s = smem;
  float* p_s = q_s + kRowsCap * kDepth;
  float* m_s = p_s + kChunk * kRowsPad;
  float* l_s = m_s + kRowsCap;
  float* scale_s = l_s + kRowsCap;
  bool* mask_s = reinterpret_cast<bool*>(scale_s + kRowsCap);
  float* merge_s = reinterpret_cast<float*>(mask_s + kRowsCap * kChunk);

  const int split = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int num_chunks = (seq + kChunk - 1) / kChunk;
  const __half* k_head = k + static_cast<size_t>(head) * seq * kDepth;
  const __half* v_head = v + static_cast<size_t>(head) * seq * kDepth;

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
  const int cur_pos = pos_ptr != nullptr ? pos_ptr[0] : 0;
  const bool use_pos_window = pos_ptr != nullptr && pos_window > 0;
  const int k_start = use_pos_window ? max(0, cur_pos - pos_window + 1) : 0;
  const int k_end = use_pos_window ? min(seq, max(0, cur_pos + 1)) : seq;
  bool any_visible = false;
  __syncthreads();

  for (int c = split; c < num_chunks; c += gridDim.x) {
    const int j0 = c * kChunk;
    const int chunk = min(kChunk, seq - j0);
    if (use_pos_window && (j0 + chunk <= k_start || j0 >= k_end)) {
      continue;
    }

    bool visible = mask == nullptr && !use_pos_window;
    if (tid < kChunk) {
#pragma unroll
      for (int r = 0; r < kRowsCap; ++r) {
        if (r < rows) {
          const int jj = tid;
          bool keep = true;
          if (jj < chunk) {
            const int abs_j = j0 + jj;
            if (use_pos_window && (abs_j < k_start || abs_j >= k_end)) {
              keep = false;
            }
            if (keep && mask != nullptr) {
              keep = mask[static_cast<size_t>(mask_rows == 1 ? 0 : r) * seq +
                          abs_j];
            }
            visible |= keep;
          }
          mask_s[r * kChunk + jj] = keep;
        }
      }
    }
    if (!__syncthreads_or(visible ? 1 : 0)) {
      continue;
    }
    any_visible = true;

    constexpr int kLaneBytes = kLaneElems * static_cast<int>(sizeof(__half));
    constexpr int kVecs = kLaneBytes / 16;
    using Narrow = typename std::conditional<kLaneBytes == 8, int2, int>::type;
    for (int jb = warp; jb < chunk; jb += kWarps * kBatch) {
      int4 k_vec[kBatch][kVecs > 0 ? kVecs : 1];
      Narrow k_narrow[kBatch];
#pragma unroll
      for (int b = 0; b < kBatch; ++b) {
        const int jj = min(jb + b * kWarps, chunk - 1);
        const __half* k_row =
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
#pragma unroll
        for (int b = 0; b < kBatch; ++b) {
          float k_f[kLaneElems];
          const __half* h =
              kVecs > 0 ? reinterpret_cast<const __half*>(k_vec[b])
                        : reinterpret_cast<const __half*>(&k_narrow[b]);
          const __half2* h2 = reinterpret_cast<const __half2*>(h);
#pragma unroll
          for (int e2 = 0; e2 < kLaneElems / 2; ++e2) {
            const float2 f2 = __half22float2(h2[e2]);
            k_f[2 * e2] = f2.x;
            k_f[2 * e2 + 1] = f2.y;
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
                float out_score = fill;
                if (mask_s[r * kChunk + jj]) {
                  out_score = score;
                  if (rel_bias != nullptr && pos_ptr != nullptr) {
                    const int dist = cur_pos - (j0 + jj);
                    if (dist >= 0 && dist < rel_len) {
                      out_score += ToFloat(
                          rel_bias[(static_cast<size_t>(head) * rows + r) *
                                       rel_len +
                                   dist]);
                    }
                  }
                }
                p_s[jj * kRowsPad + r] = out_score;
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
              const __half* h =
                  kVecs > 0 ? reinterpret_cast<const __half*>(k_vec[b])
                            : reinterpret_cast<const __half*>(&k_narrow[b]);
#pragma unroll
              for (int e = 0; e < kLaneElems; ++e) {
                dot = fmaf(q_reg[e], __half2float(h[e]), dot);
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
                  float out_score = fill;
                  if (mask_s[r * kChunk + jj]) {
                    out_score = score;
                    if (rel_bias != nullptr && pos_ptr != nullptr) {
                      const int dist = cur_pos - (j0 + jj);
                      if (dist >= 0 && dist < rel_len) {
                        out_score += ToFloat(
                            rel_bias[(static_cast<size_t>(head) * rows + r) *
                                         rel_len +
                                     dist]);
                      }
                    }
                  }
                  p_s[jj * kRowsPad + r] = out_score;
                }
              }
            }
          }
        }
      }
    }
    __syncthreads();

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
    __syncthreads();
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

    if constexpr (kWarpValues) {
      constexpr int kLaneValBytes = kLaneVals * static_cast<int>(sizeof(__half));
      constexpr int kValVecs = kLaneValBytes / 16;
      using NarrowV =
          typename std::conditional<kLaneValBytes == 8, int2, int>::type;
      for (int jb = warp; jb < chunk; jb += kWarps * kVBatch) {
        int4 v_wide[kVBatch][kValVecs > 0 ? kValVecs : 1];
        NarrowV v_short[kVBatch];
#pragma unroll
        for (int b = 0; b < kVBatch; ++b) {
          const int jj = min(jb + b * kWarps, chunk - 1);
          const __half* v_row =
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
          const __half* vals =
              kValVecs > 0 ? reinterpret_cast<const __half*>(v_wide[b])
                           : reinterpret_cast<const __half*>(&v_short[b]);
#pragma unroll
          for (int e = 0; e < kLaneVals; ++e) {
            const float v_f = __half2float(vals[e]);
#pragma unroll
            for (int r = 0; r < kRowsCap; ++r) {
              if (r < rows) {
                acc[r][e] = fmaf(p_reg[r], v_f, acc[r][e]);
              }
            }
          }
        }
      }
    } else {
      const bool packed_pair =
          kThreadElems == 2 && (reinterpret_cast<uintptr_t>(v_head) & 3) == 0;
      alignas(4) __half v_cur[kValueBatch][kThreadElems];
      alignas(4) __half v_next[kValueBatch][kThreadElems];
      auto load_batch = [&](int jb, __half (&dst)[kValueBatch][kThreadElems]) {
#pragma unroll
        for (int b = 0; b < kValueBatch; ++b) {
          const int jj = min(jb + b, chunk - 1);
          const __half* v_row = v_head +
                                static_cast<size_t>(j0 + jj) * kDepth +
                                tid * kThreadElems;
          if constexpr (kThreadElems == 2) {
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
          if constexpr (kThreadElems == 2) {
            const float2 pair =
                __half22float2(*reinterpret_cast<const __half2*>(v_cur[b]));
            v_f[0] = pair.x;
            v_f[1] = pair.y;
          } else {
#pragma unroll
            for (int e = 0; e < kThreadElems; ++e) {
              v_f[e] = __half2float(v_cur[b][e]);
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
    __syncthreads();
  }

  const size_t part = (static_cast<size_t>(head) * splits + split) * rows;
  if (!any_visible) {
    if (tid < rows) {
      ws_m[part + tid] = -INFINITY;
      ws_l[part + tid] = 0.0f;
    }
    return;
  }
  if constexpr (kWarpValues) {
    constexpr int kHalf = kWarps / 2;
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
    __syncthreads();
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
    __syncthreads();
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
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

template <typename T, int kDepth>
__global__ void __launch_bounds__(kCombineThreads)
    DecodeAttentionBiasCombine(const float* __restrict__ ws_acc,
                               const float* __restrict__ ws_m,
                               const float* __restrict__ ws_l, int rows,
                               int splits, const T* __restrict__ sink,
                               T* __restrict__ out) {
  constexpr int kLaneElems = kDepth / 32;
  __shared__ float max_s[kCombineWarps];
  __shared__ float sum_s[kCombineWarps];
  __shared__ float acc_s[kCombineWarps][kDepth];
  const int r = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const size_t base = static_cast<size_t>(head) * splits * rows + r;

  float m = -INFINITY;
  for (int s = tid; s < splits; s += kCombineThreads) {
    m = fmaxf(m, ws_m[base + static_cast<size_t>(s) * rows]);
  }
  m = WarpMax(m);
  if (lane == 0) {
    max_s[warp] = m;
  }
  __syncthreads();
  m = max_s[0];
#pragma unroll
  for (int w = 1; w < kCombineWarps; ++w) {
    m = fmaxf(m, max_s[w]);
  }
  float sink_val = -INFINITY;
  if (sink != nullptr) {
    sink_val = ToFloat(sink[static_cast<size_t>(head) * rows + r]);
    m = fmaxf(m, sink_val);
  }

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
    if (ms == -INFINITY) {
      continue;
    }
    const float w = __expf(ms - m);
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
  __syncthreads();
  l = 0.0f;
#pragma unroll
  for (int w = 0; w < kCombineWarps; ++w) {
    l += sum_s[w];
  }
  if (sink != nullptr && m > -INFINITY) {
    l += __expf(sink_val - m);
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

template <typename T, int kDepth, int kRowsCap>
cudaError_t LaunchBias(const T* q, const __half* k, const __half* v,
                       const bool* mask, int mask_rows, int heads, int rows,
                       int seq, float fill, const T* rel_bias, int rel_len,
                       const T* sink, const int32_t* pos_ptr, int pos_window,
                       T* out, void* workspace, cudaStream_t stream) {
  const int splits = SplitCount(seq);
  float* ws_acc = static_cast<float*>(workspace);
  float* ws_m = ws_acc + static_cast<size_t>(heads) * splits * rows * kDepth;
  float* ws_l = ws_m + static_cast<size_t>(heads) * splits * rows;
  constexpr size_t kSharedBytes = SharedBytesFor<kDepth, kRowsCap>();
  static std::atomic<bool> attribute_set[kMaxDevices];
  int device = -1;
  const bool have_device = cudaGetDevice(&device) == cudaSuccess &&
                           device >= 0 && device < kMaxDevices;
  if (!have_device || !attribute_set[device].load(std::memory_order_acquire)) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool relaxed =
        cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    cudaError_t attr_status = cudaFuncSetAttribute(
        DecodeAttentionBiasPartial<T, kDepth, kRowsCap>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSharedBytes));
    const int carveout = CarveoutPreference();
    if (attr_status == cudaSuccess && carveout >= 0) {
      attr_status = cudaFuncSetAttribute(
          DecodeAttentionBiasPartial<T, kDepth, kRowsCap>,
          cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    }
    if (relaxed) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    if (attr_status != cudaSuccess) {
      return attr_status;
    }
    if (have_device) {
      attribute_set[device].store(true, std::memory_order_release);
    }
  }
  DecodeAttentionBiasPartial<T, kDepth, kRowsCap>
      <<<dim3(splits, heads), ThreadsFor<kDepth>(), kSharedBytes, stream>>>(
          q, k, v, mask, mask_rows, rows, seq, fill, rel_bias, rel_len, pos_ptr,
          pos_window, splits, ws_acc, ws_m, ws_l);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) {
    return status;
  }
  DecodeAttentionBiasCombine<T, kDepth>
      <<<dim3(rows, heads), kCombineThreads, 0, stream>>>(ws_acc, ws_m, ws_l,
                                                          rows, splits, sink,
                                                          out);
  return cudaGetLastError();
}

template <typename T, int kDepth>
cudaError_t LaunchBiasRows(const T* q, const __half* k, const __half* v,
                           const bool* mask, int mask_rows, int heads, int rows,
                           int seq, float fill, const T* rel_bias, int rel_len,
                           const T* sink, const int32_t* pos_ptr,
                           int pos_window, T* out, void* workspace,
                           cudaStream_t stream) {
  if (rows <= 4) {
    return LaunchBias<T, kDepth, 4>(q, k, v, mask, mask_rows, heads, rows, seq,
                                    fill, rel_bias, rel_len, sink, pos_ptr,
                                    pos_window, out, workspace, stream);
  }
  return LaunchBias<T, kDepth, kMaxRows>(q, k, v, mask, mask_rows, heads, rows,
                                         seq, fill, rel_bias, rel_len, sink,
                                         pos_ptr, pos_window, out, workspace,
                                         stream);
}

template <typename T>
cudaError_t LaunchBiasDepth(const T* q, const __half* k, const __half* v,
                            const bool* mask, int mask_rows, int heads,
                            int rows, int seq, int depth, float fill,
                            const T* rel_bias, int rel_len, const T* sink,
                            const int32_t* pos_ptr, int pos_window, T* out,
                            void* workspace, cudaStream_t stream) {
  switch (depth) {
    case 128:
      return LaunchBiasRows<T, 128>(q, k, v, mask, mask_rows, heads, rows, seq,
                                    fill, rel_bias, rel_len, sink, pos_ptr,
                                    pos_window, out, workspace, stream);
    case 256:
      return LaunchBiasRows<T, 256>(q, k, v, mask, mask_rows, heads, rows, seq,
                                    fill, rel_bias, rel_len, sink, pos_ptr,
                                    pos_window, out, workspace, stream);
    case 512:
      return LaunchBiasRows<T, 512>(q, k, v, mask, mask_rows, heads, rows, seq,
                                    fill, rel_bias, rel_len, sink, pos_ptr,
                                    pos_window, out, workspace, stream);
    default:
      return cudaErrorInvalidValue;
  }
}

__device__ __forceinline__ void Mma(float& d0, float& d1, float& d2, float& d3,
                                    uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void LoadMatrixX4(uint32_t& r0, uint32_t& r1,
                                             uint32_t& r2, uint32_t& r3,
                                             const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(address));
}

__device__ __forceinline__ void LoadMatrixX4Trans(uint32_t& r0, uint32_t& r1,
                                                  uint32_t& r2, uint32_t& r3,
                                                  const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(address));
}

__device__ __forceinline__ uint32_t PackHalves(float lo, float hi) {
  const __half2 packed = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t PackBf16(float lo, float hi) {
  const __nv_bfloat162 packed = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&packed);
}

__device__ __forceinline__ uint32_t Bf16WordToHalfWord(uint32_t word) {
  const float2 values =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&word));
  return PackHalves(values.x, values.y);
}

template <typename T>
struct IsBf16 {
  static constexpr bool kValue = false;
};
template <>
struct IsBf16<__nv_bfloat16> {
  static constexpr bool kValue = true;
};

template <typename T>
__device__ __forceinline__ int4 LoadQueryVector(const T* row, int vector) {
  int4 loaded = reinterpret_cast<const int4*>(row)[vector];
  if constexpr (IsBf16<T>::kValue) {
    loaded.x = Bf16WordToHalfWord(loaded.x);
    loaded.y = Bf16WordToHalfWord(loaded.y);
    loaded.z = Bf16WordToHalfWord(loaded.z);
    loaded.w = Bf16WordToHalfWord(loaded.w);
  }
  return loaded;
}

template <typename T>
__device__ __forceinline__ uint32_t PackOutput(float lo, float hi) {
  return IsBf16<T>::kValue ? PackBf16(lo, hi) : PackHalves(lo, hi);
}

constexpr int kPrefillD = 128;
constexpr int kPrefillTile = 16;
constexpr int kPrefillBlockRows = 64;
constexpr int kPrefillWideBlockRows = 128;
constexpr int kPrefillThreads = 128;
constexpr int kPrefillReduceThreads = 128;
constexpr int kPrefillReduceWarps = kPrefillReduceThreads / 32;
constexpr int kPrefillSplitKMinSeq = 8192;
constexpr int kPrefillSplitKTargetCtas = 256;
constexpr int kPrefillSplitKMaxSplits = 4;
constexpr int kPrefillRowBytes = kPrefillD * 2 + 16;  // 272 B (17 x 16B)
constexpr int kPrefillRowVecs = kPrefillRowBytes / 16;
constexpr int kPrefillDataVecs = kPrefillD / 8;       // 16 x 16B

// Whether the kernel without Split-K of this mask form and block size takes a
// launch that starts the last block of every mask period first. The 128-row
// kernel of a bool mask does not: its launch bounds leave it 128 registers,
// and reading the block from two axes of the grid costs it stack with nvcc
// on sm_86.
template <bool kUseBoundsMask, int kBlockRows>
inline constexpr bool kPrefillLptOrder =
    kUseBoundsMask || kBlockRows != kPrefillWideBlockRows;

std::atomic<int> prefill_split_k_override{-1};
std::atomic<int> prefill_128row_override{-1};
std::atomic<int> prefill_lpt_order_override{-1};

bool PrefillSplitKEnabled() {
  const int forced = prefill_split_k_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_PREFILL_SPLIT_K");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

bool Prefill128RowEnabled() {
  const int forced = prefill_128row_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_PREFILL_128ROW");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

// Whether a launch without Split-K starts the blocks of a mask period from
// the last one down (lpt_block_order.h) rather than in ascending row order.
bool PrefillLptOrderEnabled() {
  const int forced = prefill_lpt_order_override.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_env = [] {
    const char* value = std::getenv("LITERT_NVIDIA_PREFILL_LPT_ORDER");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
  }();
  return from_env;
}

// FlashAttention-style tiled prefill kernel for depth 128 over FP16 KV caches
// with optional relative-position bias, softmax sink logit, per-token
// positions, and dynamic sliding window.
// - kBlockRows == 64: 4 warps (128 threads), ~26.8 KiB static smem.
// - kBlockRows == 128: 8 warps (256 threads), ~46.0 KiB static smem (halves
//   K/V HBM reads on wide prefills).
// - kSplitK == true: partitions active [k_tile_begin, k_tile_end) across
//   blockIdx.z in [0, splits) and writes unnormalized (acc, m, l) partials to
//   workspace for PrefillBiasAttention128ReduceKernel.
// - kSplitK == false: grid (strips, heads, period); the blocks of a head are
//   `strips` runs of `period` blocks and block (x, head, z) owns block
//   LptBlock(x, z, period) of its head (lpt_block_order.h): ascending rows
//   when the period is one block, the last block of every mask period first
//   when it is the mask's. The kernels kPrefillLptOrder leaves out read the
//   block from x alone, and their launches keep a period of one block.
template <typename T, bool kUseBoundsMask = false,
          int kBlockRows = kPrefillBlockRows, bool kSplitK = false>
__global__ void __launch_bounds__((kBlockRows / 16) * 32, 2)
    PrefillBiasAttention128Kernel(const T* __restrict__ q,
                                  const __half* __restrict__ k,
                                  const __half* __restrict__ v,
                                  const bool* __restrict__ mask,
                                  const int32_t* __restrict__ mask_bounds,
                                  int tokens, int heads, int rows, int seq,
                                  const T* __restrict__ rel_bias, int rel_len,
                                  const T* __restrict__ sink,
                                  const int32_t* __restrict__ pos_ptr,
                                  int window, int splits,
                                  float* __restrict__ ws_acc,
                                  float* __restrict__ ws_m,
                                  float* __restrict__ ws_l,
                                  T* __restrict__ out) {
  constexpr int kThreads = (kBlockRows / 16) * 32;
  static_assert(kBlockRows == 64 || kBlockRows == 128,
                "kBlockRows must be 64 or 128");
  static_assert((kBlockRows * kPrefillDataVecs) % kThreads == 0,
                "Q vector load must divide evenly across threads");
  static_assert((kPrefillTile * kPrefillDataVecs) % kThreads == 0,
                "KV tile vector load must divide evenly across threads");
  static_assert(kThreads == kBlockRows * 2,
                "Mask staging assumes 2 threads per query row");

  constexpr int kBoundsSharedLen = kUseBoundsMask ? kBlockRows : 1;
  __shared__ uint4 q_s_vec[kBlockRows * kPrefillRowVecs];
  __shared__ uint4 k_s_vec[kPrefillTile * kPrefillRowVecs];
  __shared__ uint4 v_s_vec[kPrefillTile * kPrefillRowVecs];
  __shared__ uint8_t mask_s[kBlockRows * kPrefillTile];
  __shared__ int32_t pos_s[kBlockRows];
  __shared__ int32_t bounds_lo_s[kBoundsSharedLen];
  __shared__ int32_t bounds_hi_s[kBoundsSharedLen];

  unsigned char* const q_s = reinterpret_cast<unsigned char*>(q_s_vec);
  unsigned char* const k_s = reinterpret_cast<unsigned char*>(k_s_vec);
  unsigned char* const v_s = reinterpret_cast<unsigned char*>(v_s_vec);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t_lane = lane & 3;

  const int head = blockIdx.y;
  const int r0 =
      (kSplitK || !kPrefillLptOrder<kUseBoundsMask, kBlockRows>
           ? blockIdx.x
           : litert::nvidia::LptBlock(blockIdx.x, blockIdx.z, gridDim.z)) *
      kBlockRows;
  const int group = rows / tokens;
  const int num_q_heads = heads * group;

  const T* const q_head =
      q + static_cast<size_t>(head) * rows * kPrefillD;
  const __half* const k_head =
      k + static_cast<size_t>(head) * seq * kPrefillD;
  const __half* const v_head =
      v + static_cast<size_t>(head) * seq * kPrefillD;

#pragma unroll
  for (int i = 0; i < (kBlockRows * kPrefillDataVecs) / kThreads; ++i) {
    const int idx = tid + i * kThreads;
    const int r_local = idx / kPrefillDataVecs;
    const int v_idx = idx % kPrefillDataVecs;
    const int row = r0 + r_local;
    const int4 vec = row < rows
                         ? LoadQueryVector<T>(
                               q_head + static_cast<size_t>(row) * kPrefillD,
                               v_idx)
                         : make_int4(0, 0, 0, 0);
    *reinterpret_cast<int4*>(q_s + r_local * kPrefillRowBytes + v_idx * 16) =
        vec;
  }

  const bool* fallback_mask = nullptr;
  if constexpr (kUseBoundsMask) {
    static_assert(sizeof(uintptr_t) <= sizeof(uint64_t),
                  "pointer width exceeds 64 bits");
    const uint32_t fb_lo =
        static_cast<uint32_t>(mask_bounds[static_cast<size_t>(tokens) * 2]);
    const uint32_t fb_hi =
        static_cast<uint32_t>(mask_bounds[static_cast<size_t>(tokens) * 2 + 1]);
    const uint64_t fb_bits =
        static_cast<uint64_t>(fb_lo) | (static_cast<uint64_t>(fb_hi) << 32);
    fallback_mask =
        reinterpret_cast<const bool*>(static_cast<uintptr_t>(fb_bits));
  }

  if (tid < kBlockRows) {
    const int row = r0 + tid;
    const int tok = row < rows ? (row % tokens) : 0;
    pos_s[tid] = (pos_ptr != nullptr && row < rows) ? pos_ptr[tok] : 0;
    if constexpr (kUseBoundsMask) {
      if (fallback_mask == nullptr && row < rows) {
        bounds_lo_s[tid] = mask_bounds[static_cast<size_t>(tok) * 2];
        bounds_hi_s[tid] = mask_bounds[static_cast<size_t>(tok) * 2 + 1];
      } else {
        bounds_lo_s[tid] = 0;
        bounds_hi_s[tid] = 0;
      }
    }
  }
  __syncthreads();

  int tile_lo = 0;
  int tile_hi = seq;
  if (pos_ptr != nullptr && window > 0) {
    int lo = seq;
    int hi = 0;
    const int valid_rows = min(kBlockRows, rows - r0);
    for (int r = 0; r < valid_rows; ++r) {
      const int p = pos_s[r];
      const int rs = max(0, p - window + 1);
      const int re = min(seq, max(0, p + 1));
      if (rs < re) {
        lo = min(lo, rs);
        hi = max(hi, re);
      }
    }
    tile_lo = max(tile_lo, lo);
    tile_hi = min(tile_hi, hi);
  }
  if constexpr (kUseBoundsMask) {
    if (fallback_mask == nullptr) {
      int lo = seq;
      int hi = 0;
      const int valid_rows = min(kBlockRows, rows - r0);
      for (int r = 0; r < valid_rows; ++r) {
        const int rs = max(0, bounds_lo_s[r]);
        const int re = min(seq, bounds_hi_s[r]);
        if (rs < re) {
          lo = min(lo, rs);
          hi = max(hi, re);
        }
      }
      tile_lo = max(tile_lo, lo);
      tile_hi = min(tile_hi, hi);
    }
  }
  int k_tile_begin = 0;
  int k_tile_end = (seq + kPrefillTile - 1) / kPrefillTile;
  if (tile_lo < tile_hi) {
    k_tile_begin = tile_lo / kPrefillTile;
    k_tile_end = (tile_hi + kPrefillTile - 1) / kPrefillTile;
  } else {
    k_tile_begin = k_tile_end;
  }

  int loop_begin = k_tile_begin;
  int loop_end = k_tile_end;
  if constexpr (kSplitK) {
    const int split = blockIdx.z;
    const int total_tiles = k_tile_end - k_tile_begin;
    const int tiles_per_split = (total_tiles + splits - 1) / splits;
    loop_begin = k_tile_begin + split * tiles_per_split;
    loop_end = min(k_tile_end, loop_begin + tiles_per_split);
  }

  const int a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_col = (lane >> 4) * 8;
  const unsigned char* const query_lane =
      q_s + (warp * 16 + a_row) * kPrefillRowBytes + a_col * 2;
  const unsigned char* const key_lane =
      k_s + ((lane & 7) + (lane >> 4) * 8) * kPrefillRowBytes +
      (((lane >> 3) & 1) * 8) * 2;
  const unsigned char* const value_lane =
      v_s + ((lane & 7) + ((lane >> 3) & 1) * 8) * kPrefillRowBytes +
      ((lane >> 4) * 8) * 2;

  const int r_lo = warp * 16 + g_lane;
  const int r_hi = r_lo + 8;
  const int abs_r_lo = r0 + r_lo;
  const int abs_r_hi = r0 + r_hi;
  const int pos_lo = pos_s[r_lo];
  const int pos_hi = pos_s[r_hi];
  const T* const rb_lo =
      (rel_bias != nullptr && abs_r_lo < rows)
          ? rel_bias +
                (static_cast<size_t>(abs_r_lo % tokens) * num_q_heads +
                 (head * group + abs_r_lo / tokens)) *
                    rel_len
          : nullptr;
  const T* const rb_hi =
      (rel_bias != nullptr && abs_r_hi < rows)
          ? rel_bias +
                (static_cast<size_t>(abs_r_hi % tokens) * num_q_heads +
                 (head * group + abs_r_hi / tokens)) *
                    rel_len
          : nullptr;

  float acc[kPrefillD / 8][4];
#pragma unroll
  for (int ns = 0; ns < kPrefillD / 8; ++ns) {
    acc[ns][0] = acc[ns][1] = acc[ns][2] = acc[ns][3] = 0.0f;
  }
  float m_lo = -INFINITY;
  float m_hi = -INFINITY;
  float l_lo = 0.0f;
  float l_hi = 0.0f;

  const int mask_r_local = tid >> 1;
  const int mask_k_base = (tid & 1) * 8;
  const int mask_abs_row = r0 + mask_r_local;
  const int mask_tok = mask_abs_row < rows ? (mask_abs_row % tokens) : 0;
  const int mask_pos = pos_s[mask_r_local];
  int mask_lo = 0;
  int mask_hi = 0;
  if constexpr (kUseBoundsMask) {
    mask_lo = bounds_lo_s[mask_r_local];
    mask_hi = bounds_hi_s[mask_r_local];
  }

  for (int tile = loop_begin; tile < loop_end; ++tile) {
    const int j0 = tile * kPrefillTile;

    bool any_vis = false;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int kk = mask_k_base + e;
      const int j = j0 + kk;
      bool keep = (mask_abs_row < rows) && (j < seq);
      if (keep && pos_ptr != nullptr && window > 0) {
        const int dist = mask_pos - j;
        if (dist < 0 || dist >= window) {
          keep = false;
        }
      }
      if constexpr (kUseBoundsMask) {
        if (keep) {
          if (fallback_mask != nullptr) {
            keep = fallback_mask[static_cast<size_t>(mask_tok) * seq + j];
          } else {
            keep = (j >= mask_lo) && (j < mask_hi);
          }
        }
      } else if (keep && mask != nullptr) {
        keep = mask[static_cast<size_t>(mask_tok) * seq + j];
      }
      mask_s[mask_r_local * kPrefillTile + kk] = keep ? 1u : 0u;
      any_vis |= keep;
    }
    if (!__syncthreads_or(any_vis ? 1 : 0)) {
      continue;
    }

#pragma unroll
    for (int i = 0; i < (kPrefillTile * kPrefillDataVecs) / kThreads; ++i) {
      const int idx = tid + i * kThreads;
      const int kk = idx / kPrefillDataVecs;
      const int v_idx = idx % kPrefillDataVecs;
      const int key = j0 + kk;
      const int4 kv = key < seq
                          ? reinterpret_cast<const int4*>(
                                k_head + static_cast<size_t>(key) * kPrefillD)
                                [v_idx]
                          : make_int4(0, 0, 0, 0);
      const int4 vv = key < seq
                          ? reinterpret_cast<const int4*>(
                                v_head + static_cast<size_t>(key) * kPrefillD)
                                [v_idx]
                          : make_int4(0, 0, 0, 0);
      *reinterpret_cast<int4*>(k_s + kk * kPrefillRowBytes + v_idx * 16) = kv;
      *reinterpret_cast<int4*>(v_s + kk * kPrefillRowBytes + v_idx * 16) = vv;
    }
    __syncthreads();

    float sc[2][4];
    sc[0][0] = sc[0][1] = sc[0][2] = sc[0][3] = 0.0f;
    sc[1][0] = sc[1][1] = sc[1][2] = sc[1][3] = 0.0f;
#pragma unroll
    for (int s = 0; s < kPrefillD / 16; ++s) {
      uint32_t a[4], b[4];
      LoadMatrixX4(a[0], a[1], a[2], a[3], query_lane + s * 32);
      LoadMatrixX4(b[0], b[1], b[2], b[3], key_lane + s * 32);
      Mma(sc[0][0], sc[0][1], sc[0][2], sc[0][3], a[0], a[1], a[2], a[3], b[0],
          b[1]);
      Mma(sc[1][0], sc[1][1], sc[1][2], sc[1][3], a[0], a[1], a[2], a[3], b[2],
          b[3]);
    }

    const int k0 = 2 * t_lane;
    const int k1 = k0 + 1;
    const int k2 = 8 + k0;
    const int k3 = k2 + 1;
    auto mask_and_bias = [&](float val, int r_local, int kk, int p_val,
                             const T* rb) -> float {
      if (mask_s[r_local * kPrefillTile + kk] == 0u) {
        return -INFINITY;
      }
      if (rb != nullptr && pos_ptr != nullptr) {
        const int dist = p_val - (j0 + kk);
        if (dist >= 0 && dist < rel_len) {
          val += ToFloat(rb[dist]);
        }
      }
      return val;
    };

    const float s_lo0 = mask_and_bias(sc[0][0], r_lo, k0, pos_lo, rb_lo);
    const float s_lo1 = mask_and_bias(sc[0][1], r_lo, k1, pos_lo, rb_lo);
    const float s_lo2 = mask_and_bias(sc[1][0], r_lo, k2, pos_lo, rb_lo);
    const float s_lo3 = mask_and_bias(sc[1][1], r_lo, k3, pos_lo, rb_lo);

    const float s_hi0 = mask_and_bias(sc[0][2], r_hi, k0, pos_hi, rb_hi);
    const float s_hi1 = mask_and_bias(sc[0][3], r_hi, k1, pos_hi, rb_hi);
    const float s_hi2 = mask_and_bias(sc[1][2], r_hi, k2, pos_hi, rb_hi);
    const float s_hi3 = mask_and_bias(sc[1][3], r_hi, k3, pos_hi, rb_hi);

    float tmax_lo = fmaxf(fmaxf(s_lo0, s_lo1), fmaxf(s_lo2, s_lo3));
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffu, tmax_lo, 1));
    tmax_lo = fmaxf(tmax_lo, __shfl_xor_sync(0xffffffffu, tmax_lo, 2));

    float tmax_hi = fmaxf(fmaxf(s_hi0, s_hi1), fmaxf(s_hi2, s_hi3));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffu, tmax_hi, 1));
    tmax_hi = fmaxf(tmax_hi, __shfl_xor_sync(0xffffffffu, tmax_hi, 2));

    const float new_m_lo = fmaxf(m_lo, tmax_lo);
    const float new_m_hi = fmaxf(m_hi, tmax_hi);
    const float scale_lo =
        (m_lo > -INFINITY && new_m_lo > m_lo) ? __expf(m_lo - new_m_lo) : 1.0f;
    const float scale_hi =
        (m_hi > -INFINITY && new_m_hi > m_hi) ? __expf(m_hi - new_m_hi) : 1.0f;

    const float p_lo0 = s_lo0 > -INFINITY ? __expf(s_lo0 - new_m_lo) : 0.0f;
    const float p_lo1 = s_lo1 > -INFINITY ? __expf(s_lo1 - new_m_lo) : 0.0f;
    const float p_lo2 = s_lo2 > -INFINITY ? __expf(s_lo2 - new_m_lo) : 0.0f;
    const float p_lo3 = s_lo3 > -INFINITY ? __expf(s_lo3 - new_m_lo) : 0.0f;

    const float p_hi0 = s_hi0 > -INFINITY ? __expf(s_hi0 - new_m_hi) : 0.0f;
    const float p_hi1 = s_hi1 > -INFINITY ? __expf(s_hi1 - new_m_hi) : 0.0f;
    const float p_hi2 = s_hi2 > -INFINITY ? __expf(s_hi2 - new_m_hi) : 0.0f;
    const float p_hi3 = s_hi3 > -INFINITY ? __expf(s_hi3 - new_m_hi) : 0.0f;

    float tsum_lo = (p_lo0 + p_lo1) + (p_lo2 + p_lo3);
    tsum_lo += __shfl_xor_sync(0xffffffffu, tsum_lo, 1);
    tsum_lo += __shfl_xor_sync(0xffffffffu, tsum_lo, 2);

    float tsum_hi = (p_hi0 + p_hi1) + (p_hi2 + p_hi3);
    tsum_hi += __shfl_xor_sync(0xffffffffu, tsum_hi, 1);
    tsum_hi += __shfl_xor_sync(0xffffffffu, tsum_hi, 2);

    m_lo = new_m_lo;
    m_hi = new_m_hi;
    l_lo = l_lo * scale_lo + tsum_lo;
    l_hi = l_hi * scale_hi + tsum_hi;

    if (scale_lo != 1.0f) {
#pragma unroll
      for (int ns = 0; ns < kPrefillD / 8; ++ns) {
        acc[ns][0] *= scale_lo;
        acc[ns][1] *= scale_lo;
      }
    }
    if (scale_hi != 1.0f) {
#pragma unroll
      for (int ns = 0; ns < kPrefillD / 8; ++ns) {
        acc[ns][2] *= scale_hi;
        acc[ns][3] *= scale_hi;
      }
    }

    const uint32_t a0 = PackHalves(p_lo0, p_lo1);
    const uint32_t a1 = PackHalves(p_hi0, p_hi1);
    const uint32_t a2 = PackHalves(p_lo2, p_lo3);
    const uint32_t a3 = PackHalves(p_hi2, p_hi3);
#pragma unroll
    for (int ns = 0; ns < kPrefillD / 8; ns += 2) {
      uint32_t b[4];
      LoadMatrixX4Trans(b[0], b[1], b[2], b[3], value_lane + ns * 16);
      Mma(acc[ns][0], acc[ns][1], acc[ns][2], acc[ns][3], a0, a1, a2, a3, b[0],
          b[1]);
      Mma(acc[ns + 1][0], acc[ns + 1][1], acc[ns + 1][2], acc[ns + 1][3], a0,
          a1, a2, a3, b[2], b[3]);
    }
    __syncthreads();
  }

  if constexpr (kSplitK) {
    const int split = blockIdx.z;
    const size_t head_split_base =
        (static_cast<size_t>(head) * splits + split) * rows;
    if (abs_r_lo < rows) {
      const size_t part = head_split_base + abs_r_lo;
      float2* const dst =
          reinterpret_cast<float2*>(ws_acc + part * kPrefillD) + t_lane;
#pragma unroll
      for (int ns = 0; ns < kPrefillD / 8; ++ns) {
        dst[ns * 4] = make_float2(acc[ns][0], acc[ns][1]);
      }
      if (t_lane == 0) {
        ws_m[part] = m_lo;
        ws_l[part] = l_lo;
      }
    }
    if (abs_r_hi < rows) {
      const size_t part = head_split_base + abs_r_hi;
      float2* const dst =
          reinterpret_cast<float2*>(ws_acc + part * kPrefillD) + t_lane;
#pragma unroll
      for (int ns = 0; ns < kPrefillD / 8; ++ns) {
        dst[ns * 4] = make_float2(acc[ns][2], acc[ns][3]);
      }
      if (t_lane == 0) {
        ws_m[part] = m_hi;
        ws_l[part] = l_hi;
      }
    }
    return;
  }

  T* const out_head =
      out + static_cast<size_t>(head) * rows * kPrefillD;
  auto finalize = [&](float m, float l, int abs_r) -> float {
    if (abs_r >= rows) {
      return 0.0f;
    }
    float scale_acc = 1.0f;
    if (sink != nullptr) {
      const float sv = ToFloat(sink[static_cast<size_t>(head) * rows + abs_r]);
      const float m_new = fmaxf(m, sv);
      if (m_new > -INFINITY) {
        scale_acc = (m > -INFINITY) ? __expf(m - m_new) : 0.0f;
        l = l * scale_acc + __expf(sv - m_new);
      }
    }
    return l > 0.0f ? (scale_acc / l) : 0.0f;
  };

  const float inv_lo = finalize(m_lo, l_lo, abs_r_lo);
  const float inv_hi = finalize(m_hi, l_hi, abs_r_hi);

  if (abs_r_lo < rows) {
    uint32_t* const dst =
        reinterpret_cast<uint32_t*>(out_head +
                                    static_cast<size_t>(abs_r_lo) * kPrefillD) +
        t_lane;
#pragma unroll
    for (int ns = 0; ns < kPrefillD / 8; ++ns) {
      dst[ns * 4] = PackOutput<T>(acc[ns][0] * inv_lo, acc[ns][1] * inv_lo);
    }
  }
  if (abs_r_hi < rows) {
    uint32_t* const dst =
        reinterpret_cast<uint32_t*>(out_head +
                                    static_cast<size_t>(abs_r_hi) * kPrefillD) +
        t_lane;
#pragma unroll
    for (int ns = 0; ns < kPrefillD / 8; ++ns) {
      dst[ns * 4] = PackOutput<T>(acc[ns][2] * inv_hi, acc[ns][3] * inv_hi);
    }
  }
}

// Merges Split-K partials produced by PrefillBiasAttention128Kernel with
// kSplitK == true using exact FP32 online softmax, applying the optional
// softmax sink logit once and writing the final depth-128 output row.
template <typename T>
__global__ void __launch_bounds__(kPrefillReduceThreads)
    PrefillBiasAttention128ReduceKernel(const float* __restrict__ ws_acc,
                                        const float* __restrict__ ws_m,
                                        const float* __restrict__ ws_l,
                                        int rows, int splits,
                                        const T* __restrict__ sink,
                                        T* __restrict__ out) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * kPrefillReduceWarps + warp;
  const int head = blockIdx.y;
  if (row >= rows) {
    return;
  }

  float m_max = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    const size_t part = (static_cast<size_t>(head) * splits + s) * rows + row;
    m_max = fmaxf(m_max, ws_m[part]);
  }
  float sink_val = -INFINITY;
  if (sink != nullptr) {
    sink_val = ToFloat(sink[static_cast<size_t>(head) * rows + row]);
    m_max = fmaxf(m_max, sink_val);
  }

  float l_sum = 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;
  if (m_max > -INFINITY) {
    for (int s = 0; s < splits; ++s) {
      const size_t part =
          (static_cast<size_t>(head) * splits + s) * rows + row;
      const float ms = ws_m[part];
      if (ms == -INFINITY) {
        continue;
      }
      const float w = __expf(ms - m_max);
      l_sum = fmaf(w, ws_l[part], l_sum);
      const float4 v =
          reinterpret_cast<const float4*>(ws_acc + part * kPrefillD)[lane];
      acc0 = fmaf(w, v.x, acc0);
      acc1 = fmaf(w, v.y, acc1);
      acc2 = fmaf(w, v.z, acc2);
      acc3 = fmaf(w, v.w, acc3);
    }
    if (sink != nullptr) {
      l_sum += __expf(sink_val - m_max);
    }
  }

  const float inv = l_sum > 0.0f ? (1.0f / l_sum) : 0.0f;
  uint32_t* const out_row = reinterpret_cast<uint32_t*>(
      out + (static_cast<size_t>(head) * rows + row) * kPrefillD);
  out_row[lane * 2] = PackOutput<T>(acc0 * inv, acc1 * inv);
  out_row[lane * 2 + 1] = PackOutput<T>(acc2 * inv, acc3 * inv);
}

template <typename T, bool kUseBoundsMask>
cudaError_t LaunchPrefillBias128(
    const T* q, const __half* k, const __half* v, const bool* mask,
    const int32_t* mask_bounds, int32_t mask_rows, int32_t heads, int32_t rows,
    int32_t seq, int32_t depth, const T* rel_bias, int32_t rel_len,
    const T* sink, const int32_t* pos, int32_t window, T* out, void* workspace,
    cudaStream_t stream) {
  const int32_t splits =
      (workspace != nullptr && PrefillSplitKEnabled())
          ? LiteRtNvidiaPrefillBiasAttentionSplits(heads, rows, mask_rows, seq,
                                                   depth)
          : 1;
  if (splits > 1) {
    const int num_blocks = (rows + kPrefillBlockRows - 1) / kPrefillBlockRows;
    const size_t parts =
        static_cast<size_t>(splits) * static_cast<size_t>(heads) * rows;
    float* const ws_acc = static_cast<float*>(workspace);
    float* const ws_m = ws_acc + parts * kPrefillD;
    float* const ws_l = ws_m + parts;
    PrefillBiasAttention128Kernel<T, kUseBoundsMask, kPrefillBlockRows, true>
        <<<dim3(num_blocks, heads, splits), kPrefillThreads, 0, stream>>>(
            q, k, v, mask, mask_bounds, mask_rows, heads, rows, seq, rel_bias,
            rel_len, /*sink=*/nullptr, pos, window, splits, ws_acc, ws_m, ws_l,
            /*out=*/nullptr);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
      return status;
    }
    const int reduce_blocks =
        (rows + kPrefillReduceWarps - 1) / kPrefillReduceWarps;
    PrefillBiasAttention128ReduceKernel<T>
        <<<dim3(reduce_blocks, heads), kPrefillReduceThreads, 0, stream>>>(
            ws_acc, ws_m, ws_l, rows, splits, sink, out);
    return cudaGetLastError();
  }
  if (rows >= 4096 && (rows % kPrefillWideBlockRows) == 0 &&
      Prefill128RowEnabled()) {
    const int num_blocks = rows / kPrefillWideBlockRows;
    const int period = litert::nvidia::LptPeriod(
        rows, mask_rows, kPrefillWideBlockRows,
        kPrefillLptOrder<kUseBoundsMask, kPrefillWideBlockRows> &&
            PrefillLptOrderEnabled());
    constexpr int kWideThreads = (kPrefillWideBlockRows / 16) * 32;
    PrefillBiasAttention128Kernel<T, kUseBoundsMask, kPrefillWideBlockRows,
                                  false>
        <<<dim3(num_blocks / period, heads, period), kWideThreads, 0, stream>>>(
            q, k, v, mask, mask_bounds, mask_rows, heads, rows, seq, rel_bias,
            rel_len, sink, pos, window, /*splits=*/1, /*ws_acc=*/nullptr,
            /*ws_m=*/nullptr, /*ws_l=*/nullptr, out);
    return cudaGetLastError();
  }
  const int num_blocks = (rows + kPrefillBlockRows - 1) / kPrefillBlockRows;
  // A period of whole blocks makes the rows whole blocks too.
  const int period = litert::nvidia::LptPeriod(
      rows, mask_rows, kPrefillBlockRows,
      kPrefillLptOrder<kUseBoundsMask, kPrefillBlockRows> &&
          PrefillLptOrderEnabled());
  PrefillBiasAttention128Kernel<T, kUseBoundsMask, kPrefillBlockRows, false>
      <<<dim3(num_blocks / period, heads, period), kPrefillThreads, 0,
         stream>>>(
          q, k, v, mask, mask_bounds, mask_rows, heads, rows, seq, rel_bias,
          rel_len, sink, pos, window, /*splits=*/1, /*ws_acc=*/nullptr,
          /*ws_m=*/nullptr, /*ws_l=*/nullptr, out);
  return cudaGetLastError();
}

}  // namespace

extern "C" void LiteRtNvidiaWarmupDecodeAttentionBias() {
  static std::atomic<bool> warmed{false};
  if (warmed.load(std::memory_order_acquire)) return;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0) return;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool relaxed =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  cudaFuncAttributes attrs{};
  static_cast<void>(cudaFuncGetAttributes(
      &attrs, DecodeAttentionBiasPartial<__nv_bfloat16, 128, 4>));
  static_cast<void>(cudaFuncGetAttributes(
      &attrs,
      PrefillBiasAttention128Kernel<__nv_bfloat16, false, kPrefillBlockRows,
                                    false>));
  static_cast<void>(cudaFuncGetAttributes(
      &attrs,
      PrefillBiasAttention128Kernel<__nv_bfloat16, true, kPrefillBlockRows,
                                    false>));
  static_cast<void>(cudaFuncGetAttributes(
      &attrs,
      PrefillBiasAttention128Kernel<__nv_bfloat16, true, kPrefillWideBlockRows,
                                    false>));
  static_cast<void>(cudaFuncGetAttributes(
      &attrs,
      PrefillBiasAttention128Kernel<__nv_bfloat16, true, kPrefillBlockRows,
                                    true>));
  static_cast<void>(cudaFuncGetAttributes(
      &attrs, PrefillBiasAttention128ReduceKernel<__nv_bfloat16>));
  if (relaxed) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  warmed.store(true, std::memory_order_release);
}

extern "C" cudaError_t LiteRtNvidiaLaunchDecodeAttentionWithBias(
    const void* q, bool q_bf16, const void* k, const void* v, const bool* mask,
    int32_t mask_rows, int32_t heads, int32_t rows, int32_t seq, int32_t depth,
    float fill, const LiteRtNvidiaDecodeAttentionBiasParams* bias, void* out,
    void* workspace, cudaStream_t stream) {
  if (q == nullptr || k == nullptr || v == nullptr || out == nullptr ||
      workspace == nullptr || heads <= 0 || rows <= 0 || rows > kMaxRows ||
      seq <= 0 || (mask != nullptr && mask_rows != 1 && mask_rows != rows)) {
    return cudaErrorInvalidValue;
  }
  const void* rel_bias = nullptr;
  int32_t rel_len = 0;
  const void* sink = nullptr;
  const int32_t* pos = nullptr;
  int32_t window = 0;
  if (bias != nullptr) {
    rel_bias = bias->rel_bias;
    rel_len = bias->rel_len;
    sink = bias->sink;
    pos = bias->pos;
    window = bias->window;
    if (rel_len < 0 || window < 0 ||
        (rel_bias != nullptr && (rel_len <= 0 || pos == nullptr)) ||
        (rel_bias == nullptr && rel_len != 0) ||
        (window > 0 && pos == nullptr)) {
      return cudaErrorInvalidValue;
    }
  }
  if (q_bf16) {
    return LaunchBiasDepth<__nv_bfloat16>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __half*>(k),
        static_cast<const __half*>(v), mask, mask_rows, heads, rows, seq, depth,
        fill, static_cast<const __nv_bfloat16*>(rel_bias), rel_len,
        static_cast<const __nv_bfloat16*>(sink), pos, window,
        static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return LaunchBiasDepth<__half>(
      static_cast<const __half*>(q), static_cast<const __half*>(k),
      static_cast<const __half*>(v), mask, mask_rows, heads, rows, seq, depth,
      fill, static_cast<const __half*>(rel_bias), rel_len,
      static_cast<const __half*>(sink), pos, window, static_cast<__half*>(out),
      workspace, stream);
}

extern "C" bool LiteRtNvidiaPrefillBiasAttentionSupports(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t depth,
    int32_t seq) {
  return heads > 0 && rows > 0 && mask_rows > 0 && rows % mask_rows == 0 &&
         depth == kPrefillD && seq > 0;
}

extern "C" int32_t LiteRtNvidiaPrefillBiasAttentionSplits(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t seq,
    int32_t depth) {
  if (!LiteRtNvidiaPrefillBiasAttentionSupports(heads, rows, mask_rows, depth,
                                                seq) ||
      seq < kPrefillSplitKMinSeq) {
    return 1;
  }
  const int64_t num_blocks =
      (static_cast<int64_t>(rows) + kPrefillBlockRows - 1) / kPrefillBlockRows;
  const int64_t grid_blocks = num_blocks * static_cast<int64_t>(heads);
  if (grid_blocks <= 0 || grid_blocks >= kPrefillSplitKTargetCtas) {
    return 1;
  }
  const int64_t wanted = kPrefillSplitKTargetCtas / grid_blocks;
  if (wanted <= 1) {
    return 1;
  }
  return static_cast<int32_t>(wanted > kPrefillSplitKMaxSplits
                                  ? kPrefillSplitKMaxSplits
                                  : wanted);
}

extern "C" size_t LiteRtNvidiaPrefillBiasAttentionWorkspaceBytes(
    int32_t heads, int32_t rows, int32_t mask_rows, int32_t seq,
    int32_t depth) {
  const int32_t splits =
      LiteRtNvidiaPrefillBiasAttentionSplits(heads, rows, mask_rows, seq,
                                             depth);
  if (splits <= 1) {
    return 0;
  }
  const size_t total = static_cast<size_t>(splits) *
                       static_cast<size_t>(heads) *
                       static_cast<size_t>(rows) *
                       static_cast<size_t>(depth + 2) * sizeof(float);
  return ((total + 255) / 256) * 256;
}

extern "C" void LiteRtNvidiaSetPrefillBiasAttentionSplitK(int32_t enabled) {
  prefill_split_k_override.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetPrefillBiasAttention128Row(int32_t enabled) {
  prefill_128row_override.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetPrefillBiasAttentionLptOrder(int32_t enabled) {
  prefill_lpt_order_override.store(enabled, std::memory_order_relaxed);
}

extern "C" cudaError_t LiteRtNvidiaLaunchPrefillBiasAttention(
    const void* q, bool q_bf16, const void* k, const void* v,
    const bool* mask, int32_t mask_rows, int32_t heads, int32_t rows,
    int32_t seq, int32_t depth, float fill,
    const LiteRtNvidiaPrefillBiasParams* bias, void* out, cudaStream_t stream,
    void* workspace) {
  static_cast<void>(fill);
  if (!LiteRtNvidiaPrefillBiasAttentionSupports(heads, rows, mask_rows, depth,
                                                seq) ||
      q == nullptr || k == nullptr || v == nullptr || out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const void* rel_bias = nullptr;
  int32_t rel_len = 0;
  const void* sink = nullptr;
  const int32_t* pos = nullptr;
  int32_t window = 0;
  if (bias != nullptr) {
    rel_bias = bias->rel_bias;
    rel_len = bias->rel_len;
    sink = bias->sink;
    pos = bias->pos;
    window = bias->window;
    if (rel_len < 0 || window < 0 ||
        (rel_bias != nullptr && (rel_len <= 0 || pos == nullptr)) ||
        (rel_bias == nullptr && rel_len != 0) ||
        (window > 0 && pos == nullptr)) {
      return cudaErrorInvalidValue;
    }
  }
  if (q_bf16) {
    return LaunchPrefillBias128<__nv_bfloat16, false>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __half*>(k),
        static_cast<const __half*>(v), mask, /*mask_bounds=*/nullptr, mask_rows,
        heads, rows, seq, depth, static_cast<const __nv_bfloat16*>(rel_bias),
        rel_len, static_cast<const __nv_bfloat16*>(sink), pos, window,
        static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return LaunchPrefillBias128<__half, false>(
      static_cast<const __half*>(q), static_cast<const __half*>(k),
      static_cast<const __half*>(v), mask, /*mask_bounds=*/nullptr, mask_rows,
      heads, rows, seq, depth, static_cast<const __half*>(rel_bias), rel_len,
      static_cast<const __half*>(sink), pos, window, static_cast<__half*>(out),
      workspace, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchPrefillBiasAttentionBounds(
    const void* q, bool q_bf16, const void* k, const void* v,
    const int32_t* mask_bounds, int32_t mask_rows, int32_t heads, int32_t rows,
    int32_t seq, int32_t depth, float fill,
    const LiteRtNvidiaPrefillBiasParams* bias, void* out, cudaStream_t stream,
    void* workspace) {
  static_cast<void>(fill);
  if (!LiteRtNvidiaPrefillBiasAttentionSupports(heads, rows, mask_rows, depth,
                                                seq) ||
      q == nullptr || k == nullptr || v == nullptr || mask_bounds == nullptr ||
      out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const void* rel_bias = nullptr;
  int32_t rel_len = 0;
  const void* sink = nullptr;
  const int32_t* pos = nullptr;
  int32_t window = 0;
  if (bias != nullptr) {
    rel_bias = bias->rel_bias;
    rel_len = bias->rel_len;
    sink = bias->sink;
    pos = bias->pos;
    window = bias->window;
    if (rel_len < 0 || window < 0 ||
        (rel_bias != nullptr && (rel_len <= 0 || pos == nullptr)) ||
        (rel_bias == nullptr && rel_len != 0) ||
        (window > 0 && pos == nullptr)) {
      return cudaErrorInvalidValue;
    }
  }
  if (q_bf16) {
    return LaunchPrefillBias128<__nv_bfloat16, true>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __half*>(k),
        static_cast<const __half*>(v), /*mask=*/nullptr, mask_bounds, mask_rows,
        heads, rows, seq, depth, static_cast<const __nv_bfloat16*>(rel_bias),
        rel_len, static_cast<const __nv_bfloat16*>(sink), pos, window,
        static_cast<__nv_bfloat16*>(out), workspace, stream);
  }
  return LaunchPrefillBias128<__half, true>(
      static_cast<const __half*>(q), static_cast<const __half*>(k),
      static_cast<const __half*>(v), /*mask=*/nullptr, mask_bounds, mask_rows,
      heads, rows, seq, depth, static_cast<const __half*>(rel_bias), rel_len,
      static_cast<const __half*>(sink), pos, window, static_cast<__half*>(out),
      workspace, stream);
}
