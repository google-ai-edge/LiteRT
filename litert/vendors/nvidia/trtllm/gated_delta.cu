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

#include "litert/vendors/nvidia/trtllm/gated_delta.h"

#include <cuda_bf16.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

// The recurrent update. A block owns 32 value columns of one head (one per
// lane); its four warps split the key rows, so every thread keeps
// key_dim / 4 state values of its column in registers for all rows of the
// call. Per row: stage k_t and q_t, reduce S^T k over the warps, update,
// reduce S^T q over the warps.
constexpr int kColumns = 32;
constexpr int kWarps = 4;
constexpr int kThreads = kColumns * kWarps;

template <int kKeyDim>
__global__ void __launch_bounds__(kThreads)
    GatedDeltaUpdateKernel(const float* __restrict__ q,
                           const float* __restrict__ k,
                           const float* __restrict__ v,
                           const float* __restrict__ beta,
                           const float* __restrict__ g, const float* state,
                           const int32_t* __restrict__ valid_len,
                           LiteRtNvidiaGatedDeltaParams p,
                           float* __restrict__ out, float* new_state) {
  constexpr int kRows = kKeyDim / kWarps;
  __shared__ float key[2][kKeyDim];
  __shared__ float query[2][kKeyDim];
  __shared__ float key_partial[kWarps][kColumns];
  __shared__ float out_partial[2][kWarps][kColumns];

  const int head = blockIdx.x;
  const int lane = threadIdx.x % kColumns;
  const int warp = threadIdx.x / kColumns;
  const int column = blockIdx.y * kColumns + lane;
  const int key_head = head / (p.heads / p.key_heads);
  const int tokens = p.tokens;
  const int value_dim = p.value_dim;
  int active = tokens;
  if (valid_len != nullptr) {
    active = min(max(valid_len[0], 0), tokens);
  }

  // This thread's part of the state: rows [warp * kRows, + kRows) of
  // `column`, read before anything is written (in-place safe).
  const size_t state_base =
      (static_cast<size_t>(head) * kKeyDim + warp * kRows) * value_dim +
      column;
  float s[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    s[r] = state[state_base + static_cast<size_t>(r) * value_dim];
  }

  const float* q_head = q + static_cast<size_t>(key_head) * tokens * kKeyDim;
  const float* k_head = k + static_cast<size_t>(key_head) * tokens * kKeyDim;
  const float* v_head = v + static_cast<size_t>(head) * tokens * value_dim;
  const float* beta_head = beta + static_cast<size_t>(head) * tokens;
  const float* g_head = g + static_cast<size_t>(head) * tokens;
  float* out_head = out + static_cast<size_t>(head) * tokens * value_dim;

  for (int t = 0; t < active; ++t) {
    const int buffer = t & 1;
    for (int i = threadIdx.x; i < kKeyDim; i += kThreads) {
      key[buffer][i] = k_head[static_cast<size_t>(t) * kKeyDim + i];
      query[buffer][i] = q_head[static_cast<size_t>(t) * kKeyDim + i];
    }
    const float g_t = g_head[t];
    const float beta_t = beta_head[t];
    const float value = v_head[static_cast<size_t>(t) * value_dim + column];
    __syncthreads();  // A: k_t, q_t staged

    const float decay = g_t <= 0.0f ? expf(g_t) : 1.0f;
    const float rate = beta_t > 0.0f ? beta_t : 0.0f;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      s[r] *= decay;
      kv += s[r] * key[buffer][warp * kRows + r];
    }
    key_partial[warp][lane] = kv;
    __syncthreads();  // B: S^T k partials complete

    float memory = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) memory += key_partial[w][lane];
    const float delta = (value - memory) * rate;
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      s[r] += key[buffer][warp * kRows + r] * delta;
      o += s[r] * query[buffer][warp * kRows + r];
    }
    out_partial[buffer][warp][lane] = o;
    __syncthreads();  // C: S^T q partials complete; key_partial consumed
    if (warp == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) total += out_partial[buffer][w][lane];
      out_head[static_cast<size_t>(t) * value_dim + column] = total;
    }
  }
  for (int t = active + warp; t < tokens; t += kWarps) {
    out_head[static_cast<size_t>(t) * value_dim + column] = 0.0f;
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    new_state[state_base + static_cast<size_t>(r) * value_dim] = s[r];
  }
}

// Same recurrence as GatedDeltaUpdateKernel, additionally writing per-row
// state snapshots specified by `row_states` directly from registers `s[kRows]`
// before overwriting `new_state` in place.
template <int kKeyDim>
__global__ void __launch_bounds__(kThreads)
    GatedDeltaUpdateRowStatesKernel(const float* __restrict__ q,
                                    const float* __restrict__ k,
                                    const float* __restrict__ v,
                                    const float* __restrict__ beta,
                                    const float* __restrict__ g,
                                    const float* state,
                                    const int32_t* __restrict__ valid_len,
                                    LiteRtNvidiaGatedDeltaParams p,
                                    float* __restrict__ out, float* new_state,
                                    LiteRtNvidiaRowStateOutputs row_states) {
  constexpr int kRows = kKeyDim / kWarps;
  __shared__ float key[2][kKeyDim];
  __shared__ float query[2][kKeyDim];
  __shared__ float key_partial[kWarps][kColumns];
  __shared__ float out_partial[2][kWarps][kColumns];

  const int head = blockIdx.x;
  const int lane = threadIdx.x % kColumns;
  const int warp = threadIdx.x / kColumns;
  const int column = blockIdx.y * kColumns + lane;
  const int key_head = head / (p.heads / p.key_heads);
  const int tokens = p.tokens;
  const int value_dim = p.value_dim;
  int active = tokens;
  if (valid_len != nullptr) {
    active = min(max(valid_len[0], 0), tokens);
  }

  const size_t state_base =
      (static_cast<size_t>(head) * kKeyDim + warp * kRows) * value_dim +
      column;
  float s[kRows];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    s[r] = state[state_base + static_cast<size_t>(r) * value_dim];
  }

  const float* q_head = q + static_cast<size_t>(key_head) * tokens * kKeyDim;
  const float* k_head = k + static_cast<size_t>(key_head) * tokens * kKeyDim;
  const float* v_head = v + static_cast<size_t>(head) * tokens * value_dim;
  const float* beta_head = beta + static_cast<size_t>(head) * tokens;
  const float* g_head = g + static_cast<size_t>(head) * tokens;
  float* out_head = out + static_cast<size_t>(head) * tokens * value_dim;

  for (int t = 0; t < active; ++t) {
    const int buffer = t & 1;
    for (int i = threadIdx.x; i < kKeyDim; i += kThreads) {
      key[buffer][i] = k_head[static_cast<size_t>(t) * kKeyDim + i];
      query[buffer][i] = q_head[static_cast<size_t>(t) * kKeyDim + i];
    }
    const float g_t = g_head[t];
    const float beta_t = beta_head[t];
    const float value = v_head[static_cast<size_t>(t) * value_dim + column];
    __syncthreads();  // A: k_t, q_t staged

    const float decay = g_t <= 0.0f ? expf(g_t) : 1.0f;
    const float rate = beta_t > 0.0f ? beta_t : 0.0f;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      s[r] *= decay;
      kv += s[r] * key[buffer][warp * kRows + r];
    }
    key_partial[warp][lane] = kv;
    __syncthreads();  // B: S^T k partials complete

    float memory = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) memory += key_partial[w][lane];
    const float delta = (value - memory) * rate;
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      s[r] += key[buffer][warp * kRows + r] * delta;
      o += s[r] * query[buffer][warp * kRows + r];
    }
    out_partial[buffer][warp][lane] = o;
    __syncthreads();  // C: S^T q partials complete; key_partial consumed
    if (warp == 0) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) total += out_partial[buffer][w][lane];
      out_head[static_cast<size_t>(t) * value_dim + column] = total;
    }
    for (int rs = 0; rs < row_states.count; ++rs) {
      if (row_states.steps[rs] == t) {
        float* dst = row_states.ptrs[rs];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          dst[state_base + static_cast<size_t>(r) * value_dim] = s[r];
        }
      }
    }
  }
  for (int t = active + warp; t < tokens; t += kWarps) {
    out_head[static_cast<size_t>(t) * value_dim + column] = 0.0f;
  }
  for (int rs = 0; rs < row_states.count; ++rs) {
    if (row_states.steps[rs] >= active) {
      float* dst = row_states.ptrs[rs];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        dst[state_base + static_cast<size_t>(r) * value_dim] = s[r];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    new_state[state_base + static_cast<size_t>(r) * value_dim] = s[r];
  }
}

// Chunkwise WY tensor-core update for multi-row key_dim == 128 prefill steps
// (SM80+): processes 16 tokens per chunk using BF16 hi+lo split pairs on
// m16n8k16 FP32-accumulate tensor cores and 8x8 block-recursive FP32
// lower-triangular inversion, keeping all chunk intermediates inside 38,656 B
// of shared memory (zero extra DRAM workspace).
constexpr uint32_t kWyC = 16u;
constexpr uint32_t kWyV = 32u;
constexpr uint32_t kWyD = 128u;
constexpr uint32_t kWyWarps = 8u;
constexpr uint32_t kWyThreads = kWyWarps * 32u;
constexpr uint32_t kWyStateTiles = (kWyD / 16u) * (kWyV / 8u);
constexpr uint32_t kWyPerWarp = kWyStateTiles / kWyWarps;
static_assert(kWyV == kColumns, "WY value slice must match grid columns");

bool ChunkedPrefillEnabled() {
  static const bool enabled = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_GATED_DELTA_CHUNKED_PREFILL");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

bool DeviceSupportsTensorCoreWy() {
  static constexpr int kMaxDevices = 64;
  static std::atomic<int> cached[kMaxDevices]{};  // 0=unknown, 1=no, 2=yes
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  const int v = cached[dev].load(std::memory_order_acquire);
  if (v != 0) return v == 2;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  int major = 0;
  const bool ok = cudaDeviceGetAttribute(
                      &major, cudaDevAttrComputeCapabilityMajor, dev) ==
                  cudaSuccess;
  if (!ok) static_cast<void>(cudaGetLastError());
  if (swapped) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  const int state = (ok && major >= 8) ? 2 : 1;
  cached[dev].store(state, std::memory_order_release);
  return state == 2;
}

__device__ __forceinline__ void SplitBf16Pair(float a, float b, uint32_t& hi,
                                              uint32_t& lo) {
  const __nv_bfloat162 high = __floats2bfloat162_rn(a, b);
  const float2 back = __bfloat1622float2(high);
  const __nv_bfloat162 low = __floats2bfloat162_rn(a - back.x, b - back.y);
  hi = *reinterpret_cast<const uint32_t*>(&high);
  lo = *reinterpret_cast<const uint32_t*>(&low);
}

__device__ __forceinline__ float4 WyLoadFloat4(const float* ptr,
                                               bool aligned16) {
  if (aligned16) {
    return __ldg(reinterpret_cast<const float4*>(ptr));
  }
  return make_float4(__ldg(ptr), __ldg(ptr + 1u), __ldg(ptr + 2u),
                     __ldg(ptr + 3u));
}

__device__ __forceinline__ float2 WyLoadFloat2(const float* ptr,
                                               bool aligned8) {
  if (aligned8) {
    return __ldg(reinterpret_cast<const float2*>(ptr));
  }
  return make_float2(__ldg(ptr), __ldg(ptr + 1u));
}

__device__ __forceinline__ void WyStoreFloat2(float* ptr, float x, float y,
                                              bool aligned8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  // Use __stwb inline PTX on both arms so NVVM cannot fold the alignment branch
  // into an unconditional 64-bit st.global.v2.f32 on 4-byte-aligned pointers.
  if (aligned8) {
    __stwb(reinterpret_cast<float2*>(ptr), make_float2(x, y));
  } else {
    __stwb(ptr, x);
    __stwb(ptr + 1u, y);
  }
#else
  static_cast<void>(aligned8);
  ptr[0] = x;
  ptr[1] = y;
#endif
}

template <uint32_t kStridePairs>
__device__ __forceinline__ uint32_t WySwizzlePair(uint32_t pair_off,
                                                  uint32_t row) {
  constexpr uint32_t kStrideBytes = kStridePairs * 4u;
  if constexpr (kStrideBytes % 32u != 0u) {
    return pair_off;
  } else if constexpr (kStrideBytes % 64u != 0u) {
    return pair_off ^ (((row >> 2u) & 1u) << 2u);
  } else if constexpr (kStrideBytes % 128u != 0u) {
    return pair_off ^ (((row >> 1u) & 3u) << 2u);
  } else {
    return pair_off ^ ((row & 7u) << 2u);
  }
}

template <uint32_t kR, uint32_t kC>
struct WyMatrix {
  static constexpr uint32_t kPlaneBytes = kR * kC * sizeof(uint16_t);
  uint16_t hi[kR * kC];
  uint16_t lo[kR * kC];

  static __device__ __forceinline__ uint32_t Index(uint32_t r, uint32_t c) {
    const uint32_t pair_off = r * (kC / 2u) + (c >> 1u);
    const uint32_t swiz = WySwizzlePair<kC / 2u>(pair_off, r);
    return (swiz << 1u) + (c & 1u);
  }

  __device__ __forceinline__ void Store2(uint32_t r, uint32_t c_even, float x,
                                         float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t idx = Index(r, c_even);
    uint32_t h, l;
    SplitBf16Pair(x, y, h, l);
    *reinterpret_cast<uint32_t*>(hi + idx) = h;
    *reinterpret_cast<uint32_t*>(lo + idx) = l;
#else
    static_cast<void>(r);
    static_cast<void>(c_even);
    static_cast<void>(x);
    static_cast<void>(y);
#endif
  }

  __device__ __forceinline__ void Store4(uint32_t r, uint32_t c_quad, float x0,
                                         float x1, float x2, float x3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert((kC % 4u) == 0u, "Store4 requires kC multiple of 4");
    static_assert((kPlaneBytes % 8u) == 0u,
                  "Store4 requires 8-byte-aligned plane offset");
    const uint32_t idx = Index(r, c_quad);
    uint32_t h0, h1, l0, l1;
    SplitBf16Pair(x0, x1, h0, l0);
    SplitBf16Pair(x2, x3, h1, l1);
    *reinterpret_cast<uint2*>(hi + idx) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo + idx) = make_uint2(l0, l1);
#else
    static_cast<void>(r);
    static_cast<void>(c_quad);
    static_cast<void>(x0);
    static_cast<void>(x1);
    static_cast<void>(x2);
    static_cast<void>(x3);
#endif
  }
};

struct alignas(128) WyMmaShared {
  WyMatrix<kWyC, kWyD> q;
  WyMatrix<kWyC, kWyD> k;
  // The key products of a chunk, which depend on its keys, queries and gates
  // alone: p and inverse, one after the other, are what GatedDeltaWyPrepKernel
  // hands the update.
  WyMatrix<kWyC, kWyC> p;
  WyMatrix<kWyC, kWyC> inverse;

  float lower[kWyC * kWyC];
  float inv_diag[2u * 64u];
  float prefix[kWyC];
  float beta[kWyC];
  float exp_prefix[kWyC];
  float tail_decay[kWyC];

  // What only the update's block has: GatedDeltaWyPrepKernel's shared memory
  // ends here.
  WyMatrix<kWyC, kWyV> delta;

  union {
    WyMatrix<kWyD, kWyV> state;
    WyMatrix<kWyC, kWyV> solved;
  } scratch;
};

// The bytes of a chunk's key products in the update's workspace, both planes
// of p and of inverse, and the 8-byte pieces a thread of either kernel copies
// of them.
constexpr size_t kWyPrepChunkBytes = 2u * sizeof(WyMatrix<kWyC, kWyC>);
constexpr uint32_t kWyPrepPieces = kWyPrepChunkBytes / sizeof(uint2);
constexpr uint32_t kWyPrepThreads = 4u * 32u;
static_assert(offsetof(WyMmaShared, inverse) ==
                  offsetof(WyMmaShared, p) + sizeof(WyMatrix<kWyC, kWyC>),
              "p and inverse are copied as one");
static_assert(offsetof(WyMmaShared, p) % sizeof(uint2) == 0u,
              "p and inverse are copied in 8-byte pieces");
static_assert(kWyPrepPieces == kWyThreads &&
                  kWyPrepPieces == 2u * kWyPrepThreads,
              "a thread copies one piece, or two");
static_assert(offsetof(WyMmaShared, delta) % 128u == 0u &&
                  offsetof(WyMmaShared, scratch) % 128u == 0u,
              "tensor-core operands keep their alignment");

static_assert(sizeof(WyMatrix<kWyC, kWyD>) ==
                  2u * WyMatrix<kWyC, kWyD>::kPlaneBytes,
              "WyMatrix plane padding mismatch");
static_assert(sizeof(WyMatrix<kWyD, kWyV>) ==
                  2u * WyMatrix<kWyD, kWyV>::kPlaneBytes,
              "WyMatrix state plane padding mismatch");
static_assert(sizeof(WyMatrix<kWyC, kWyV>) ==
                  2u * WyMatrix<kWyC, kWyV>::kPlaneBytes,
              "WyMatrix delta plane padding mismatch");
static_assert(sizeof(WyMatrix<kWyC, kWyC>) ==
                  2u * WyMatrix<kWyC, kWyC>::kPlaneBytes,
              "WyMatrix square plane padding mismatch");
static_assert(sizeof(WyMmaShared) <= 38912u, "WyMmaShared exceeds launch smem");

template <bool kTrans, bool kIsLo, uint32_t kR, uint32_t kC>
__device__ __forceinline__ void WyLoadASingle(const WyMatrix<kR, kC>& m,
                                              uint32_t row, uint32_t k,
                                              uint32_t lane, uint32_t out[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kPlaneOff = kIsLo ? WyMatrix<kR, kC>::kPlaneBytes : 0u;
  const uint32_t i = lane & 15u;
  const uint32_t j = (lane >> 4u) * 4u;
  const uint32_t r_idx = kTrans ? (k + i) : (row + i);
  const uint32_t c_pair = (kTrans ? (row >> 1u) : (k >> 1u)) + j;
  const uint32_t swiz = WySwizzlePair<kC / 2u>(r_idx * (kC / 2u) + c_pair, r_idx);
  const uint32_t base_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(m.hi));
  const uint32_t addr = base_addr + (swiz << 2u) + kPlaneOff;
  if constexpr (kTrans) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, "
        "[%4];\n"
        : "=r"(out[0]), "=r"(out[2]), "=r"(out[1]), "=r"(out[3])
        : "r"(addr));
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
        : "r"(addr));
  }
#else
  static_cast<void>(m);
  static_cast<void>(row);
  static_cast<void>(k);
  static_cast<void>(lane);
  out[0] = out[1] = out[2] = out[3] = 0u;
#endif
}

template <bool kTrans, bool kIsLo, uint32_t kR, uint32_t kC>
__device__ __forceinline__ void WyLoadBSingle(const WyMatrix<kR, kC>& m,
                                              uint32_t col, uint32_t k,
                                              uint32_t lane, uint32_t out[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr uint32_t kPlaneOff = kIsLo ? WyMatrix<kR, kC>::kPlaneBytes : 0u;
  const uint32_t base_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(m.hi));
  if constexpr (kTrans) {
    const uint32_t r_idx = col + (lane & 7u);
    const uint32_t c_pair = (k >> 1u) + (((lane >> 3u) & 1u) * 4u);
    const uint32_t swiz =
        WySwizzlePair<kC / 2u>(r_idx * (kC / 2u) + c_pair, r_idx);
    const uint32_t addr = base_addr + (swiz << 2u) + kPlaneOff;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(out[0]), "=r"(out[1])
                 : "r"(addr));
  } else {
    const uint32_t r_idx = k + (lane & 15u);
    const uint32_t c_pair = col >> 1u;
    const uint32_t swiz =
        WySwizzlePair<kC / 2u>(r_idx * (kC / 2u) + c_pair, r_idx);
    const uint32_t addr = base_addr + (swiz << 2u) + kPlaneOff;
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(out[0]), "=r"(out[1])
        : "r"(addr));
  }
#else
  static_cast<void>(m);
  static_cast<void>(col);
  static_cast<void>(k);
  static_cast<void>(lane);
  out[0] = out[1] = 0u;
#endif
}

template <bool kTrans, uint32_t kR, uint32_t kC>
__device__ __forceinline__ void WyLoadAPair(const WyMatrix<kR, kC>& m,
                                            uint32_t row, uint32_t k,
                                            uint32_t lane, uint32_t hi_out[4],
                                            uint32_t lo_out[4]) {
  WyLoadASingle<kTrans, false>(m, row, k, lane, hi_out);
  WyLoadASingle<kTrans, true>(m, row, k, lane, lo_out);
}

template <bool kTrans, uint32_t kR, uint32_t kC>
__device__ __forceinline__ void WyLoadBPair(const WyMatrix<kR, kC>& m,
                                            uint32_t col, uint32_t k,
                                            uint32_t lane, uint32_t hi_out[2],
                                            uint32_t lo_out[2]) {
  WyLoadBSingle<kTrans, false>(m, col, k, lane, hi_out);
  WyLoadBSingle<kTrans, true>(m, col, k, lane, lo_out);
}

__device__ __forceinline__ void WyMmaBf16(float c[4], const uint32_t a[4],
                                          const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  static_cast<void>(c);
  static_cast<void>(a);
  static_cast<void>(b);
#endif
}

template <uint32_t kK, bool kTA, bool kTB, uint32_t kAR, uint32_t kAC,
          uint32_t kBR, uint32_t kBC>
__device__ __forceinline__ void WyProduct(float c[4],
                                          const WyMatrix<kAR, kAC>& a,
                                          const WyMatrix<kBR, kBC>& b,
                                          uint32_t row, uint32_t col,
                                          uint32_t lane) {
  uint32_t ah[4], al[4], bh[2], bl[2];
  WyLoadAPair<kTA>(a, row, 0u, lane, ah, al);
  WyLoadBPair<kTB>(b, col, 0u, lane, bh, bl);
  if constexpr (kK == 16u) {
    float c_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    WyMmaBf16(c, al, bh);
    WyMmaBf16(c_hi, ah, bh);
    WyMmaBf16(c, ah, bl);
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      c[i] += c_hi[i];
    }
  } else {
    float c_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t k = 0u; k < kK; k += 16u) {
      WyMmaBf16(c_lo, al, bh);
      if (k + 16u < kK) {
        WyLoadASingle<kTA, true>(a, row, k + 16u, lane, al);
      }
      WyMmaBf16(c_hi, ah, bh);
      if (k + 16u < kK) {
        WyLoadBSingle<kTB, false>(b, col, k + 16u, lane, bh);
      }
      WyMmaBf16(c_lo, ah, bl);
      if (k + 16u < kK) {
        WyLoadASingle<kTA, false>(a, row, k + 16u, lane, ah);
        WyLoadBSingle<kTB, true>(b, col, k + 16u, lane, bl);
      }
    }
#pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      c[i] += c_hi[i] + c_lo[i];
    }
  }
}

// Fuses Q * S and K * S sharing state ldmatrix (-50% state reads) and
// interleaving MMAs with reloads.
__device__ __forceinline__ void WyDualProductState(
    float qs[4], float ks[4], const WyMatrix<kWyC, kWyD>& q,
    const WyMatrix<kWyC, kWyD>& k_mat, const WyMatrix<kWyD, kWyV>& st_mat,
    uint32_t col, uint32_t lane) {
  uint32_t bh[2], bl[2], qh[4], ql[4], kh[4], kl[4];
  WyLoadBPair<false>(st_mat, col, 0u, lane, bh, bl);
  WyLoadAPair<false>(q, 0u, 0u, lane, qh, ql);
  WyLoadAPair<false>(k_mat, 0u, 0u, lane, kh, kl);
#pragma unroll
  for (uint32_t k = 0u; k < kWyD; k += 16u) {
    WyMmaBf16(qs, ql, bh);
    WyMmaBf16(ks, kl, bh);
    if (k + 16u < kWyD) {
      WyLoadASingle<false, true>(q, 0u, k + 16u, lane, ql);
      WyLoadASingle<false, true>(k_mat, 0u, k + 16u, lane, kl);
    }
    WyMmaBf16(qs, qh, bl);
    WyMmaBf16(ks, kh, bl);
    uint32_t nbh[2];
    if (k + 16u < kWyD) {
      WyLoadBSingle<false, true>(st_mat, col, k + 16u, lane, bl);
      WyLoadBSingle<false, false>(st_mat, col, k + 16u, lane, nbh);
    }
    WyMmaBf16(qs, qh, bh);
    WyMmaBf16(ks, kh, bh);
    if (k + 16u < kWyD) {
      bh[0] = nbh[0];
      bh[1] = nbh[1];
      WyLoadASingle<false, false>(q, 0u, k + 16u, lane, qh);
      WyLoadASingle<false, false>(k_mat, 0u, k + 16u, lane, kh);
    }
  }
}

// Exact FP32 1-level 8x8 block-recursive inversion of unit lower-triangular
// (I + L) executed by warps 0..3 (128 threads).
__device__ __forceinline__ void WyInvertLower16(WyMmaShared& s, uint32_t warp,
                                                uint32_t lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t qw = (warp << 2u) | (lane >> 3u);
  const uint32_t ql = lane & 7u;
  const uint32_t qmask = 0xFFu << (lane & 24u);
  const uint32_t blk = qw >> 3u;
  const uint32_t base = blk * 8u;
  const uint32_t lr = qw & 7u;

  float x = (ql == lr) ? 1.0f
                       : ((ql < lr) ? -s.lower[(base + lr) * kWyC + (base + ql)]
                                    : 0.0f);
  for (int pivot = static_cast<int>(lr) - 1; pivot > 0; --pivot) {
    const float xp = __shfl_sync(qmask, x, pivot, 8);
    if (ql < static_cast<uint32_t>(pivot)) {
      const uint32_t pr = base + static_cast<uint32_t>(pivot);
      x = __fmaf_rn(-xp, s.lower[pr * kWyC + (base + ql)], x);
    }
  }
  s.inv_diag[blk * 64u + lr * 8u + ql] = x;
  const float x_hi = __shfl_xor_sync(qmask, x, 1, 8);
  if ((ql & 1u) == 0u) {
    s.inverse.Store2(base + lr, base + ql, x, x_hi);
    if (blk == 0u) {
      s.inverse.Store2(lr, 8u + ql, 0.0f, 0.0f);
    }
  }
  asm volatile("bar.sync 1, 128;\n" ::: "memory");

  if (warp < 2u) {
    // Stage B: T = -C * A^-1 stored in unused upper-right of s.lower.
    float t_val = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      if (k >= ql) {
        t_val = __fmaf_rn(s.lower[(8u + lr) * kWyC + k],
                          s.inv_diag[k * 8u + ql], t_val);
      }
    }
    s.lower[lr * kWyC + (8u + ql)] = -t_val;
    asm volatile("bar.sync 2, 64;\n" ::: "memory");

    // Stage C: X = B^-1 * T written into lower-left of s.inverse.
    float x_val = 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
      if (k <= lr) {
        x_val = __fmaf_rn(s.inv_diag[64u + lr * 8u + k],
                          s.lower[k * kWyC + (8u + ql)], x_val);
      }
    }
    const float ll_hi = __shfl_xor_sync(qmask, x_val, 1, 8);
    if ((ql & 1u) == 0u) {
      s.inverse.Store2(8u + lr, ql, x_val, ll_hi);
    }
  }
#else
  static_cast<void>(s);
  static_cast<void>(warp);
  static_cast<void>(lane);
#endif
}

__device__ __forceinline__ void WyUpdateStateTiles(
    float st[kWyPerWarp][4], const WyMatrix<kWyC, kWyD>& k_mat,
    const WyMatrix<kWyC, kWyV>& delta_mat, uint32_t warp, uint32_t lane,
    float chunk_decay, bool scale_st) {
  const uint32_t d_col = (warp & 3u) * 8u;
  const uint32_t r0 = (warp >> 2u) * 16u;
  const uint32_t r1 = r0 + 32u;
  const uint32_t r2 = r0 + 64u;
  const uint32_t r3 = r0 + 96u;
  uint32_t dh[2], dl[2], kh0[4], kl0[4], kh1[4], kl1[4];
  WyLoadBPair<false>(delta_mat, d_col, 0u, lane, dh, dl);
  WyLoadAPair<true>(k_mat, r0, 0u, lane, kh0, kl0);
  WyLoadAPair<true>(k_mat, r1, 0u, lane, kh1, kl1);
  if (scale_st) {
#pragma unroll
    for (uint32_t j = 0u; j < kWyPerWarp; ++j) {
#pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        st[j][i] *= chunk_decay;
      }
    }
  }
  WyMmaBf16(st[0], kl0, dh);
  WyMmaBf16(st[1], kl1, dh);
  WyLoadASingle<true, true>(k_mat, r2, 0u, lane, kl0);
  WyLoadASingle<true, true>(k_mat, r3, 0u, lane, kl1);
  WyMmaBf16(st[0], kh0, dl);
  WyMmaBf16(st[1], kh1, dl);
  WyMmaBf16(st[0], kh0, dh);
  WyMmaBf16(st[1], kh1, dh);
  WyLoadASingle<true, false>(k_mat, r2, 0u, lane, kh0);
  WyLoadASingle<true, false>(k_mat, r3, 0u, lane, kh1);
  WyMmaBf16(st[2], kl0, dh);
  WyMmaBf16(st[3], kl1, dh);
  WyMmaBf16(st[2], kh0, dl);
  WyMmaBf16(st[3], kh1, dl);
  WyMmaBf16(st[2], kh0, dh);
  WyMmaBf16(st[3], kh1, dh);
}

template <uint32_t kR, uint32_t kC>
__device__ __forceinline__ void WyStoreAcc(WyMatrix<kR, kC>& m,
                                           const float x[4], uint32_t r,
                                           uint32_t c, uint32_t lane) {
  const uint32_t r0 = r + (lane >> 2u);
  const uint32_t r1 = r0 + 8u;
  const uint32_t c0 = c + (lane & 3u) * 2u;
  m.Store2(r0, c0, x[0], x[1]);
  m.Store2(r1, c0, x[2], x[3]);
}

__device__ __forceinline__ void WyLoadQkRow(
    const float* __restrict__ q_head, const float* __restrict__ k_head,
    uint32_t chunk_t0, uint32_t row_off, uint32_t chunk_rem, uint32_t lane,
    bool q_aligned16, bool k_aligned16, float4& qv, float4& kv) {
  if (row_off < chunk_rem) {
    const size_t off =
        (static_cast<size_t>(chunk_t0) + row_off) * kWyD + lane * 4u;
    qv = WyLoadFloat4(q_head + off, q_aligned16);
    kv = WyLoadFloat4(k_head + off, k_aligned16);
  } else {
    qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

// Warp 0 of a chunk's block, every lane of it: the chunk's decays and rates
// from the g and beta of its rows (lane i holds row i's; rows from `valid` on
// count for nothing), as the running sums and the factors its phases read.
__device__ __forceinline__ void WyStageDecays(WyMmaShared& s, float cur_g,
                                              float cur_beta, uint32_t lane,
                                              uint32_t valid) {
  float g_val = 0.0f;
  float b_val = 0.0f;
  if (lane < valid) {
    // Right-padding sentinels (g > 0 -> no decay, beta <= 0 -> no update)
    // and finite floor (-120 -> expf(-120) == 0.0f) so prefix diffs never
    // evaluate -INFINITY - (-INFINITY).
    g_val = (cur_g <= 0.0f) ? fmaxf(cur_g, -120.0f) : 0.0f;
    b_val = (cur_beta > 0.0f) ? cur_beta : 0.0f;
  }
#pragma unroll
  for (int off = 1; off < 16; off <<= 1) {
    const float prev = __shfl_up_sync(0xffffffffu, g_val, off, 32);
    if (lane >= static_cast<uint32_t>(off)) g_val += prev;
  }
  const float last_g =
      __shfl_sync(0xffffffffu, g_val, static_cast<int>(valid - 1u), 32);
  if (lane < kWyC) {
    const bool is_valid = (lane < valid);
    s.prefix[lane] = g_val;
    s.beta[lane] = b_val;
    s.exp_prefix[lane] = is_valid ? expf(g_val) : 0.0f;
    s.tail_decay[lane] = is_valid ? expf(last_g - g_val) : 0.0f;
  }
}

// Warps 0..3 of a chunk's block, with the chunk's Q, K and decays staged: the
// chunk's key products, K*K^T (warps 0 and 1) and Q*K^T (warps 2 and 3)
// under the decays between their rows, and (I + L)^-1, into s.p and
// s.inverse. Three barriers of these 128 threads; none of it reads the state.
__device__ __forceinline__ void WyKeyProducts(WyMmaShared& s, uint32_t warp,
                                              uint32_t lane, uint32_t valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t lr0 = lane >> 2u;
  const uint32_t lr1 = lr0 + 8u;
  const uint32_t lc0 = (lane & 3u) * 2u;
  const bool is_gram = (warp < 2u);
  const uint32_t c_off = (warp & 1u) * 8u;
  float acc_m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (is_gram) {
    WyProduct<kWyD, false, true>(acc_m, s.k, s.k, 0u, c_off, lane);
  } else {
    WyProduct<kWyD, false, true>(acc_m, s.q, s.k, 0u, c_off, lane);
  }
  const uint32_t cc0 = c_off + lc0;
  const uint32_t cc1 = cc0 + 1u;
  const float pr0 = s.prefix[lr0];
  const float pr1 = s.prefix[lr1];
  const float pc0 = s.prefix[cc0];
  const float pc1 = s.prefix[cc1];
  if (is_gram) {
    const float br0 = s.beta[lr0];
    const float br1 = s.beta[lr1];
    if (cc0 < lr0) {
      s.lower[lr0 * kWyC + cc0] =
          (lr0 < valid) ? (acc_m[0] * expf(pr0 - pc0) * br0) : 0.0f;
    }
    if (cc1 < lr0) {
      s.lower[lr0 * kWyC + cc1] =
          (lr0 < valid) ? (acc_m[1] * expf(pr0 - pc1) * br0) : 0.0f;
    }
    if (cc0 < lr1) {
      s.lower[lr1 * kWyC + cc0] =
          (lr1 < valid) ? (acc_m[2] * expf(pr1 - pc0) * br1) : 0.0f;
    }
    if (cc1 < lr1) {
      s.lower[lr1 * kWyC + cc1] =
          (lr1 < valid) ? (acc_m[3] * expf(pr1 - pc1) * br1) : 0.0f;
    }
  } else {
    const float p00 =
        (lr0 >= valid || cc0 > lr0)
            ? 0.0f
            : (cc0 == lr0 ? acc_m[0] : acc_m[0] * expf(pr0 - pc0));
    const float p01 =
        (lr0 >= valid || cc1 > lr0)
            ? 0.0f
            : (cc1 == lr0 ? acc_m[1] : acc_m[1] * expf(pr0 - pc1));
    const float p10 =
        (lr1 >= valid || cc0 > lr1)
            ? 0.0f
            : (cc0 == lr1 ? acc_m[2] : acc_m[2] * expf(pr1 - pc0));
    const float p11 =
        (lr1 >= valid || cc1 > lr1)
            ? 0.0f
            : (cc1 == lr1 ? acc_m[3] : acc_m[3] * expf(pr1 - pc1));
    const float pv[4] = {p00, p01, p10, p11};
    WyStoreAcc(s.p, pv, 0u, c_off, lane);
  }
  asm volatile("bar.sync 1, 128;\n" ::: "memory");
  WyInvertLower16(s, warp, lane);
#else
  static_cast<void>(s);
  static_cast<void>(warp);
  static_cast<void>(lane);
  static_cast<void>(valid);
#endif
}

// One of the two products of WyDualProductState, A * S for A the chunk's Q or
// K: the same tensor-core operations into its accumulator, in the same order.
__device__ __forceinline__ void WyProductState(
    float as[4], const WyMatrix<kWyC, kWyD>& a_mat,
    const WyMatrix<kWyD, kWyV>& st_mat, uint32_t col, uint32_t lane) {
  uint32_t bh[2], bl[2], ah[4], al[4];
  WyLoadBPair<false>(st_mat, col, 0u, lane, bh, bl);
  WyLoadAPair<false>(a_mat, 0u, 0u, lane, ah, al);
#pragma unroll
  for (uint32_t k = 0u; k < kWyD; k += 16u) {
    WyMmaBf16(as, al, bh);
    if (k + 16u < kWyD) {
      WyLoadASingle<false, true>(a_mat, 0u, k + 16u, lane, al);
    }
    WyMmaBf16(as, ah, bl);
    uint32_t nbh[2];
    if (k + 16u < kWyD) {
      WyLoadBSingle<false, true>(st_mat, col, k + 16u, lane, bl);
      WyLoadBSingle<false, false>(st_mat, col, k + 16u, lane, nbh);
    }
    WyMmaBf16(as, ah, bh);
    if (k + 16u < kWyD) {
      bh[0] = nbh[0];
      bh[1] = nbh[1];
      WyLoadASingle<false, false>(a_mat, 0u, k + 16u, lane, ah);
    }
  }
}

// A warp's two rows of the chunk's delta from its K * S and values, stored.
__device__ __forceinline__ void WyStoreDelta(WyMmaShared& s, const float ks[4],
                                             float2 vv0, float2 vv1,
                                             uint32_t c_off, uint32_t lane,
                                             uint32_t valid) {
  const uint32_t lr0 = lane >> 2u;
  const uint32_t lr1 = lr0 + 8u;
  const float d0 = s.exp_prefix[lr0];
  const float d1 = s.exp_prefix[lr1];
  const float b0 = s.beta[lr0];
  const float b1 = s.beta[lr1];
  const bool v0_ok = (lr0 < valid);
  const bool v1_ok = (lr1 < valid);
  const float dv[4] = {
      v0_ok ? b0 * __fmaf_rn(-d0, ks[0], vv0.x) : 0.0f,
      v0_ok ? b0 * __fmaf_rn(-d0, ks[1], vv0.y) : 0.0f,
      v1_ok ? b1 * __fmaf_rn(-d1, ks[2], vv1.x) : 0.0f,
      v1_ok ? b1 * __fmaf_rn(-d1, ks[3], vv1.y) : 0.0f,
  };
  WyStoreAcc(s.delta, dv, 0u, c_off, lane);
}

// A warp's two rows of the chunk's output before the chunk's own updates,
// from its Q * S.
__device__ __forceinline__ void WyBaseOut(const WyMmaShared& s,
                                          const float qs[4], uint32_t lane,
                                          uint32_t valid, float base_out[4]) {
  const uint32_t lr0 = lane >> 2u;
  const uint32_t lr1 = lr0 + 8u;
  const float d0 = s.exp_prefix[lr0];
  const float d1 = s.exp_prefix[lr1];
  const bool v0_ok = (lr0 < valid);
  const bool v1_ok = (lr1 < valid);
  base_out[0] = v0_ok ? (d0 * qs[0]) : 0.0f;
  base_out[1] = v0_ok ? (d0 * qs[1]) : 0.0f;
  base_out[2] = v1_ok ? (d1 * qs[2]) : 0.0f;
  base_out[3] = v1_ok ? (d1 * qs[3]) : 0.0f;
}

// grid (heads, ceil(tokens / kWyC)), four warps a block: the key products of
// one chunk of one value head, which GatedDeltaWyMmaKernel<true> reads from
// `prep` instead of computing them between the chunks' updates of the state,
// in every block of the head's columns. The chunk's Q, K and decays are
// staged and its products computed by the functions that kernel's other
// instance has for them, so the bits are the same. A chunk past the valid
// length is left alone: no update reads it.
__global__ void __launch_bounds__(kWyPrepThreads)
    GatedDeltaWyPrepKernel(const float* __restrict__ q,
                           const float* __restrict__ k,
                           const float* __restrict__ beta,
                           const float* __restrict__ g,
                           const int32_t* __restrict__ valid_len,
                           LiteRtNvidiaGatedDeltaParams p,
                           uint2* __restrict__ prep) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(128) uint8_t smem_bytes[];
  WyMmaShared& s = *reinterpret_cast<WyMmaShared*>(smem_bytes);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t h = blockIdx.x;
  const uint32_t chunk = blockIdx.y;
  const uint32_t t0 = chunk * kWyC;
  const uint32_t key_head =
      h / (static_cast<uint32_t>(p.heads) / static_cast<uint32_t>(p.key_heads));
  const uint32_t tokens = static_cast<uint32_t>(p.tokens);
  const uint32_t active =
      valid_len != nullptr
          ? static_cast<uint32_t>(min(max(valid_len[0], 0), p.tokens))
          : tokens;
  if (t0 >= active) return;
  const uint32_t rem = active - t0;
  const uint32_t valid = (rem > kWyC) ? kWyC : rem;

  {
    const size_t qk_head_off = static_cast<size_t>(key_head) * tokens * kWyD;
    const float* q_head = q + qk_head_off;
    const float* k_head = k + qk_head_off;
    const bool q_aligned16 = (reinterpret_cast<uintptr_t>(q_head) & 15u) == 0u;
    const bool k_aligned16 = (reinterpret_cast<uintptr_t>(k_head) & 15u) == 0u;
    const uint32_t d = 4u * lane;
#pragma unroll
    for (uint32_t i = 0u; i < kWyC / 4u; ++i) {
      const uint32_t row = warp + 4u * i;
      float4 qv, kv;
      WyLoadQkRow(q_head, k_head, t0, row, rem, lane, q_aligned16, k_aligned16,
                  qv, kv);
      s.q.Store4(row, d, qv.x, qv.y, qv.z, qv.w);
      s.k.Store4(row, d, kv.x, kv.y, kv.z, kv.w);
    }
  }
  if (warp == 0u) {
    float cur_g = 0.0f;
    float cur_beta = 0.0f;
    if (lane < valid) {
      const size_t gb_off = static_cast<size_t>(h) * tokens + t0 + lane;
      cur_g = __ldg(g + gb_off);
      cur_beta = __ldg(beta + gb_off);
    }
    WyStageDecays(s, cur_g, cur_beta, lane, valid);
  }
  __syncthreads();

  WyKeyProducts(s, warp, lane, valid);
  __syncthreads();

  const size_t chunks = (tokens + kWyC - 1u) / kWyC;
  const uint2* products = reinterpret_cast<const uint2*>(s.p.hi);
  uint2* chunk_prep =
      prep + (static_cast<size_t>(h) * chunks + chunk) * kWyPrepPieces;
  chunk_prep[tid] = products[tid];
  chunk_prep[tid + kWyPrepThreads] = products[tid + kWyPrepThreads];
#else
  static_cast<void>(q);
  static_cast<void>(k);
  static_cast<void>(beta);
  static_cast<void>(g);
  static_cast<void>(valid_len);
  static_cast<void>(p);
  static_cast<void>(prep);
#endif
}

// The chunks' updates of the state. With kPrep the key products of every
// chunk come from `prep` (GatedDeltaWyPrepKernel's, launched before): a chunk
// then has no product of its keys and no inversion between two updates of
// the state, and its two state products go to four warps each instead of
// both to warps 4..7. Each accumulator takes the same tensor-core operations
// in the same order either way, and the bits are the same.
template <bool kPrep>
__global__ void __launch_bounds__(kWyThreads, 2)
    GatedDeltaWyMmaKernel(const float* __restrict__ q,
                          const float* __restrict__ k,
                          const float* __restrict__ v,
                          const float* __restrict__ beta,
                          const float* __restrict__ g, const float* state,
                          const int32_t* __restrict__ valid_len,
                          const uint2* __restrict__ prep,
                          LiteRtNvidiaGatedDeltaParams p,
                          float* __restrict__ out, float* new_state) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(128) uint8_t smem_bytes[];
  WyMmaShared& s = *reinterpret_cast<WyMmaShared*>(smem_bytes);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5u;
  const uint32_t lane = tid & 31u;
  const uint32_t lr0 = lane >> 2u;
  const uint32_t lc0 = (lane & 3u) * 2u;

  const uint32_t h = blockIdx.x;
  const uint32_t v0 = blockIdx.y * kWyV;
  const uint32_t key_head =
      h / (static_cast<uint32_t>(p.heads) / static_cast<uint32_t>(p.key_heads));
  const uint32_t tokens = static_cast<uint32_t>(p.tokens);
  const uint32_t value_dim = static_cast<uint32_t>(p.value_dim);
  const uint32_t active =
      valid_len != nullptr
          ? static_cast<uint32_t>(min(max(valid_len[0], 0), p.tokens))
          : tokens;

  // Read initial state before writing anything (in-place safe). Compute
  // per-head base pointers locally inside each phase so constant-memory
  // parameters do not occupy live registers across tensor-core loops.
  float st[kWyPerWarp][4];
  {
    const float* state_head = state + static_cast<size_t>(h) * kWyD * value_dim;
    const bool state_aligned8 =
        (reinterpret_cast<uintptr_t>(state_head) & 7u) == 0u;
#pragma unroll
    for (uint32_t j = 0u; j < kWyPerWarp; ++j) {
      const uint32_t ti = warp + j * kWyWarps;
      const uint32_t r0 = (ti >> 2u) * 16u + lr0;
      const uint32_t r1 = r0 + 8u;
      const uint32_t c_even = (ti & 3u) * 8u + lc0;
      const size_t off0 = static_cast<size_t>(r0) * value_dim + v0 + c_even;
      const size_t off1 = static_cast<size_t>(r1) * value_dim + v0 + c_even;
      const float2 p0 = WyLoadFloat2(state_head + off0, state_aligned8);
      const float2 p1 = WyLoadFloat2(state_head + off1, state_aligned8);
      st[j][0] = p0.x;
      st[j][1] = p0.y;
      st[j][2] = p1.x;
      st[j][3] = p1.y;
    }
  }

  for (uint32_t t0 = 0u; t0 < active; t0 += kWyC) {
    // Keep per-thread shared-memory address derivations inside the chunk loop
    // so LICM does not hoist dozens of swizzled offsets live across the loop
    // and force register spills under __launch_bounds__(256, 2).
    uint32_t loop_tid = tid;
    asm volatile("" : "+r"(loop_tid));
    const uint32_t loop_warp = loop_tid >> 5u;
    const uint32_t loop_lane = loop_tid & 31u;
    const uint32_t loop_lr0 = loop_lane >> 2u;
    const uint32_t loop_lr1 = loop_lr0 + 8u;
    const uint32_t loop_lc0 = (loop_lane & 3u) * 2u;

    const uint32_t rem = active - t0;
    const uint32_t valid = (rem > kWyC) ? kWyC : rem;
    const bool has_next = (rem > kWyC);

    // Issue non-blocking chunk Q/K and g/beta global loads first so their
    // latency hides behind staging `st` into shared memory, without keeping
    // 16 float4 prefetch registers live across Phases 2 & 3.
    float4 cur_q0, cur_k0, cur_q1, cur_k1;
    {
      const size_t qk_head_off = static_cast<size_t>(key_head) * tokens * kWyD;
      const float* q_head = q + qk_head_off;
      const float* k_head = k + qk_head_off;
      const bool q_aligned16 = (reinterpret_cast<uintptr_t>(q_head) & 15u) == 0u;
      const bool k_aligned16 = (reinterpret_cast<uintptr_t>(k_head) & 15u) == 0u;
      WyLoadQkRow(q_head, k_head, t0, loop_warp, rem, loop_lane, q_aligned16,
                  k_aligned16, cur_q0, cur_k0);
      WyLoadQkRow(q_head, k_head, t0, loop_warp + 8u, rem, loop_lane,
                  q_aligned16, k_aligned16, cur_q1, cur_k1);
    }
    float cur_g = 0.0f;
    float cur_beta = 0.0f;
    if (loop_warp == 0u && loop_lane < valid) {
      const size_t gb_off = static_cast<size_t>(h) * tokens + t0 + loop_lane;
      cur_g = __ldg(g + gb_off);
      cur_beta = __ldg(beta + gb_off);
    }
    uint2 cur_prep = make_uint2(0u, 0u);
    if constexpr (kPrep) {
      const size_t chunks = (tokens + kWyC - 1u) / kWyC;
      cur_prep = __ldg(prep +
                       (static_cast<size_t>(h) * chunks + t0 / kWyC) *
                           kWyPrepPieces +
                       loop_tid);
    }

#pragma unroll
    for (uint32_t j = 0u; j < kWyPerWarp; ++j) {
      const uint32_t ti = loop_warp + j * kWyWarps;
      WyStoreAcc(s.scratch.state, st[j], (ti >> 2u) * 16u, (ti & 3u) * 8u,
                 loop_lane);
    }
    if constexpr (kPrep) {
      reinterpret_cast<uint2*>(s.p.hi)[loop_tid] = cur_prep;
    }

    const uint32_t d = 4u * loop_lane;
    s.q.Store4(loop_warp, d, cur_q0.x, cur_q0.y, cur_q0.z, cur_q0.w);
    s.k.Store4(loop_warp, d, cur_k0.x, cur_k0.y, cur_k0.z, cur_k0.w);
    s.q.Store4(loop_warp + 8u, d, cur_q1.x, cur_q1.y, cur_q1.z, cur_q1.w);
    s.k.Store4(loop_warp + 8u, d, cur_k1.x, cur_k1.y, cur_k1.z, cur_k1.w);

    if (loop_warp == 0u) {
      WyStageDecays(s, cur_g, cur_beta, loop_lane, valid);
    }
    __syncthreads();

    // Phase 1, the chunk's products with the state, its delta and the part
    // of its output that does not depend on its own updates. Without kPrep
    // warps 0..3 compute the key products meanwhile and warps 4..7 both state
    // products; with it warps 0..3 compute K*S and the delta, and warps 4..7
    // Q*S.
    float base_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
      const uint32_t c_off = (loop_warp & 3u) * 8u;
      const bool takes_delta = kPrep ? (loop_warp < 4u) : (loop_warp >= 4u);
      float2 vv0 = make_float2(0.0f, 0.0f);
      float2 vv1 = make_float2(0.0f, 0.0f);
      if (takes_delta) {
        const uint32_t c_even = c_off + loop_lc0;
        const float* v_head = v + static_cast<size_t>(h) * tokens * value_dim;
        const bool v_aligned8 =
            (reinterpret_cast<uintptr_t>(v_head) & 7u) == 0u;
        if (loop_lr0 < valid) {
          const size_t o0 =
              (static_cast<size_t>(t0) + loop_lr0) * value_dim + v0 + c_even;
          vv0 = WyLoadFloat2(v_head + o0, v_aligned8);
        }
        if (loop_lr1 < valid) {
          const size_t o1 =
              (static_cast<size_t>(t0) + loop_lr1) * value_dim + v0 + c_even;
          vv1 = WyLoadFloat2(v_head + o1, v_aligned8);
        }
      }
      if constexpr (kPrep) {
        if (loop_warp < 4u) {
          float ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          WyProductState(ks, s.k, s.scratch.state, c_off, loop_lane);
          WyStoreDelta(s, ks, vv0, vv1, c_off, loop_lane, valid);
        } else {
          float qs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          WyProductState(qs, s.q, s.scratch.state, c_off, loop_lane);
          WyBaseOut(s, qs, loop_lane, valid, base_out);
        }
      } else {
        if (loop_warp < 4u) {
          WyKeyProducts(s, loop_warp, loop_lane, valid);
        } else {
          float qs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          float ks[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          WyDualProductState(qs, ks, s.q, s.k, s.scratch.state, c_off,
                             loop_lane);
          WyStoreDelta(s, ks, vv0, vv1, c_off, loop_lane, valid);
          WyBaseOut(s, qs, loop_lane, valid, base_out);
        }
      }
    }
    __syncthreads();

    // Phase 2: warps 0..3 compute solved = inverse * delta and repack
    // tail-decay-scaled delta; warps 4..7 pre-scale their state tiles.
    const float chunk_decay = s.exp_prefix[valid - 1u];
    if (loop_warp < 4u) {
      const uint32_t c_off = loop_warp * 8u;
      float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      WyProduct<kWyC, false, false>(sv, s.inverse, s.delta, 0u, c_off,
                                    loop_lane);
      __syncwarp();
      WyStoreAcc(s.scratch.solved, sv, 0u, c_off, loop_lane);
      const float td0 = s.tail_decay[loop_lr0];
      const float td1 = s.tail_decay[loop_lr1];
      const bool v0_ok = (loop_lr0 < valid);
      const bool v1_ok = (loop_lr1 < valid);
      const float sd[4] = {
          v0_ok ? (sv[0] * td0) : 0.0f,
          v0_ok ? (sv[1] * td0) : 0.0f,
          v1_ok ? (sv[2] * td1) : 0.0f,
          v1_ok ? (sv[3] * td1) : 0.0f,
      };
      WyStoreAcc(s.delta, sd, 0u, c_off, loop_lane);
    } else {
#pragma unroll
      for (uint32_t j = 0u; j < kWyPerWarp; ++j) {
#pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
          st[j][i] *= chunk_decay;
        }
      }
    }
    asm volatile("bar.sync %0, 64;\n" : : "r"(3u + (loop_warp & 3u)) : "memory");

    // Phase 3: warps 4..7 write out = base_out + P * solved; all 8 warps
    // update st += K^T * delta.
    if (loop_warp >= 4u) {
      const uint32_t c_off = (loop_warp - 4u) * 8u;
      const uint32_t c_even = c_off + loop_lc0;
      float px[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      WyProduct<kWyC, false, false>(px, s.p, s.scratch.solved, 0u, c_off,
                                    loop_lane);
      float* out_head = out + static_cast<size_t>(h) * tokens * value_dim;
      const bool out_aligned8 =
          (reinterpret_cast<uintptr_t>(out_head) & 7u) == 0u;
      if (loop_lr0 < valid) {
        const size_t o0 =
            (static_cast<size_t>(t0) + loop_lr0) * value_dim + v0 + c_even;
        WyStoreFloat2(out_head + o0, base_out[0] + px[0], base_out[1] + px[1],
                      out_aligned8);
      }
      if (loop_lr1 < valid) {
        const size_t o1 =
            (static_cast<size_t>(t0) + loop_lr1) * value_dim + v0 + c_even;
        WyStoreFloat2(out_head + o1, base_out[2] + px[2], base_out[3] + px[3],
                      out_aligned8);
      }
    }

    WyUpdateStateTiles(st, s.k, s.delta, loop_warp, loop_lane, chunk_decay,
                       loop_warp < 4u);
    if (has_next) {
      __syncthreads();
    }
  }

  // Zero trailing rows past `active` (including all rows when active == 0).
  if (active < tokens) {
    float* out_head = out + static_cast<size_t>(h) * tokens * value_dim;
    const bool out_aligned8 =
        (reinterpret_cast<uintptr_t>(out_head) & 7u) == 0u;
    for (uint32_t t = active + (tid >> 4u); t < tokens; t += 16u) {
      const uint32_t c_even = (tid & 15u) * 2u;
      const size_t off = static_cast<size_t>(t) * value_dim + v0 + c_even;
      WyStoreFloat2(out_head + off, 0.0f, 0.0f, out_aligned8);
    }
  }

  {
    float* new_state_head =
        new_state + static_cast<size_t>(h) * kWyD * value_dim;
    const bool new_state_aligned8 =
        (reinterpret_cast<uintptr_t>(new_state_head) & 7u) == 0u;
#pragma unroll
    for (uint32_t j = 0u; j < kWyPerWarp; ++j) {
      const uint32_t ti = warp + j * kWyWarps;
      const uint32_t r0 = (ti >> 2u) * 16u + lr0;
      const uint32_t r1 = r0 + 8u;
      const uint32_t c_even = (ti & 3u) * 8u + lc0;
      const size_t off0 = static_cast<size_t>(r0) * value_dim + v0 + c_even;
      const size_t off1 = static_cast<size_t>(r1) * value_dim + v0 + c_even;
      WyStoreFloat2(new_state_head + off0, st[j][0], st[j][1],
                    new_state_aligned8);
      WyStoreFloat2(new_state_head + off1, st[j][2], st[j][3],
                    new_state_aligned8);
    }
  }
#else
  static_cast<void>(q);
  static_cast<void>(k);
  static_cast<void>(v);
  static_cast<void>(beta);
  static_cast<void>(g);
  static_cast<void>(state);
  static_cast<void>(valid_len);
  static_cast<void>(prep);
  static_cast<void>(p);
  static_cast<void>(out);
  static_cast<void>(new_state);
#endif
}

// LiteRtNvidiaSetGatedDeltaWyPrepForTest: 1, a launch with a workspace
// computes the chunks' key products in the update's kernel all the same.
std::atomic<int32_t> g_wy_prep_for_test{0};

// The chunks whose key products a workspace holds.
size_t WyPrepChunks(const LiteRtNvidiaGatedDeltaParams& p) {
  return (static_cast<size_t>(p.tokens) + kWyC - 1u) / kWyC;
}

// Whether the parameters are those of the chunked update, device and
// environment aside.
bool WyShape(const LiteRtNvidiaGatedDeltaParams& p) {
  return p.key_dim == static_cast<int32_t>(kWyD) &&
         p.tokens >= static_cast<int32_t>(kWyC);
}

constexpr int kConvThreads = 256;
// Up to 8 taps (Qwen 3.5's 4) take the state kernel's 8-register copy; up to
// 16 (Qwen 4's PLE convolution, 4 taps at dilation 3 as 10) the wider one.
constexpr int kMaxTaps = 16;

// Where entry `j` of channel c is in a state (`per_channel` taps - 1 entries)
// or a weight (taps of them): a row per channel, or with channels_last a row
// of channels per entry.
__device__ __forceinline__ size_t ConvIndex(
    const LiteRtNvidiaShortConvParams& p, int per_channel, int c, int j) {
  return litert_nvidia_gated_delta_detail::ShortConvIndex(
      p.channels_last, p.channels, per_channel, c, j);
}

__device__ __forceinline__ float ConvWindow(
    const float* __restrict__ x, const float* state,
    const LiteRtNvidiaShortConvParams& p, int c, int position) {
  // Position `position` of xx = state ++ x along time, for channel c.
  const int history = p.taps - 1;
  return position < history
             ? state[ConvIndex(p, history, c, position)]
             : x[static_cast<size_t>(position - history) * p.channels + c];
}

// grid (ceil(channels / 256), tokens): y_t of 256 channels.
__global__ void __launch_bounds__(kConvThreads)
    ShortConvOutputKernel(const float* __restrict__ x, const float* state,
                          const float* __restrict__ weight,
                          const float* __restrict__ dyn_weight,
                          LiteRtNvidiaShortConvParams p,
                          float* __restrict__ y) {
  const int c = blockIdx.x * kConvThreads + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= p.channels) return;
  float acc;
  if (p.num_heads > 0 && dyn_weight != nullptr) {
    const int head = c / (p.channels / p.num_heads);
    const size_t dw_base =
        (static_cast<size_t>(t) * p.num_heads + head) * p.taps;
    acc = 0.0f;
    for (int j = 0; j < p.taps; ++j) {
      // Dynamic weights are lag-indexed (0 = current token, taps - 1 = oldest),
      // while static weights and window samples are tap-indexed (0 = oldest).
      const float w =
          weight[ConvIndex(p, p.taps, c, j)] +
          dyn_weight[dw_base + static_cast<size_t>(p.taps - 1 - j)];
      acc += w * ConvWindow(x, state, p, c, t + j);
    }
    if (p.silu != 0) acc = acc / (1.0f + expf(-acc));
  } else {
    acc = litert_nvidia_gated_delta_detail::EvalShortConv(
        weight, p.channels_last, p.channels, p.taps, p.silu, c,
        [&](int32_t j) { return ConvWindow(x, state, p, c, t + j); });
  }
  const size_t out_idx = static_cast<size_t>(t) * p.channels + c;
  if (p.residual_scale > 0.0f) {
    acc = (acc + x[out_idx]) * p.residual_scale;
  }
  y[out_idx] = acc;
}

// One thread per channel: the last taps - 1 valid inputs, read before the
// state is overwritten (in-place safe; runs after ShortConvOutputKernel).
template <int kKept>
__global__ void __launch_bounds__(kConvThreads)
    ShortConvStateKernel(const float* __restrict__ x, const float* state,
                         const int32_t* __restrict__ valid_len,
                         LiteRtNvidiaShortConvParams p, float* new_state) {
  const int c = blockIdx.x * kConvThreads + threadIdx.x;
  if (c >= p.channels) return;
  const int history = p.taps - 1;
  int valid = p.tokens;
  if (valid_len != nullptr) valid = min(max(valid_len[0], 0), p.tokens);
  float kept[kKept];
  for (int j = 0; j < history; ++j) {
    kept[j] = ConvWindow(x, state, p, c, valid + j);
  }
  for (int j = 0; j < history; ++j) {
    new_state[ConvIndex(p, history, c, j)] = kept[j];
  }
}

// Same as ShortConvStateKernel, additionally writing per-row window slices
// from `old_hist ++ x` before overwriting `new_state` in place.
template <int kKept>
__global__ void __launch_bounds__(kConvThreads)
    ShortConvStateWithRowStatesKernel(
        const float* __restrict__ x, const float* state,
        const int32_t* __restrict__ valid_len, LiteRtNvidiaShortConvParams p,
        float* new_state, LiteRtNvidiaRowStateOutputs row_states) {
  const int c = blockIdx.x * kConvThreads + threadIdx.x;
  if (c >= p.channels) return;
  const int history = p.taps - 1;
  int valid = p.tokens;
  if (valid_len != nullptr) valid = min(max(valid_len[0], 0), p.tokens);
  float old_hist[kKept];
  for (int j = 0; j < history; ++j) {
    old_hist[j] = state[ConvIndex(p, history, c, j)];
  }
  auto window_at = [&](int pos) -> float {
    return pos < history ? old_hist[pos]
                         : x[static_cast<size_t>(pos - history) * p.channels +
                             c];
  };
  for (int rs = 0; rs < row_states.count; ++rs) {
    const int begin = row_states.steps[rs];
    float* dst = row_states.ptrs[rs];
    for (int j = 0; j < history; ++j) {
      dst[ConvIndex(p, history, c, j)] = window_at(begin + j);
    }
  }
  for (int j = 0; j < history; ++j) {
    new_state[ConvIndex(p, history, c, j)] = window_at(valid + j);
  }
}

bool ValidateRowStates(const LiteRtNvidiaRowStateOutputs& rs, int32_t max_step,
                       const void* state, const void* new_state,
                       const void* out) {
  if (rs.count < 0 || rs.count > kLiteRtNvidiaMaxRowStateOutputs) {
    return false;
  }
  for (int32_t i = 0; i < rs.count; ++i) {
    if (rs.ptrs[i] == nullptr || rs.steps[i] < 0 || rs.steps[i] > max_step ||
        rs.ptrs[i] == state || rs.ptrs[i] == new_state || rs.ptrs[i] == out) {
      return false;
    }
    for (int32_t j = 0; j < i; ++j) {
      if (rs.ptrs[i] == rs.ptrs[j]) return false;
    }
  }
  return true;
}

}  // namespace

extern "C" bool LiteRtNvidiaGatedDeltaSupports(
    const LiteRtNvidiaGatedDeltaParams* params) {
  return params != nullptr && params->heads >= 1 && params->key_heads >= 1 &&
         params->heads % params->key_heads == 0 && params->tokens >= 1 &&
         (params->key_dim == 64 || params->key_dim == 128 ||
          params->key_dim == 256) &&
         params->value_dim >= kColumns && params->value_dim % kColumns == 0;
}

extern "C" size_t LiteRtNvidiaGatedDeltaUpdateWorkspaceBytes(
    const LiteRtNvidiaGatedDeltaParams* params) {
  if (!LiteRtNvidiaGatedDeltaSupports(params) || !WyShape(*params)) return 0;
  return static_cast<size_t>(params->heads) * WyPrepChunks(*params) *
         kWyPrepChunkBytes;
}

extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaUpdate(
    const LiteRtNvidiaGatedDeltaParams* params, const float* q, const float* k,
    const float* v, const float* beta, const float* g, const float* state,
    const int32_t* valid_len, float* out, float* new_state,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace(
      params, q, k, v, beta, g, state, valid_len, out, new_state,
      /*workspace=*/nullptr, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace(
    const LiteRtNvidiaGatedDeltaParams* params, const float* q, const float* k,
    const float* v, const float* beta, const float* g, const float* state,
    const int32_t* valid_len, float* out, float* new_state, void* workspace,
    cudaStream_t stream) {
  if (!LiteRtNvidiaGatedDeltaSupports(params) || q == nullptr ||
      k == nullptr || v == nullptr || beta == nullptr || g == nullptr ||
      state == nullptr || out == nullptr || new_state == nullptr) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(params->heads, params->value_dim / kColumns);
  switch (params->key_dim) {
    case 64:
      GatedDeltaUpdateKernel<64><<<grid, kThreads, 0, stream>>>(
          q, k, v, beta, g, state, valid_len, *params, out, new_state);
      break;
    case 128:
      if (ChunkedPrefillEnabled() && WyShape(*params) &&
          DeviceSupportsTensorCoreWy()) {
        // The chunks' key products ahead of the update, into a workspace
        // whose 8-byte pieces the kernels can load and store.
        const bool prep =
            workspace != nullptr &&
            reinterpret_cast<uintptr_t>(workspace) % sizeof(uint2) == 0 &&
            g_wy_prep_for_test.load(std::memory_order_relaxed) != 1;
        if (prep) {
          uint2* products = static_cast<uint2*>(workspace);
          const dim3 prep_grid(params->heads,
                               static_cast<unsigned>(WyPrepChunks(*params)));
          GatedDeltaWyPrepKernel<<<prep_grid, kWyPrepThreads,
                                   offsetof(WyMmaShared, delta), stream>>>(
              q, k, beta, g, valid_len, *params, products);
          GatedDeltaWyMmaKernel<true><<<grid, kWyThreads, sizeof(WyMmaShared),
                                        stream>>>(
              q, k, v, beta, g, state, valid_len, products, *params, out,
              new_state);
        } else {
          GatedDeltaWyMmaKernel<false><<<grid, kWyThreads, sizeof(WyMmaShared),
                                         stream>>>(
              q, k, v, beta, g, state, valid_len, /*prep=*/nullptr, *params,
              out, new_state);
        }
      } else {
        GatedDeltaUpdateKernel<128><<<grid, kThreads, 0, stream>>>(
            q, k, v, beta, g, state, valid_len, *params, out, new_state);
      }
      break;
    default:
      GatedDeltaUpdateKernel<256><<<grid, kThreads, 0, stream>>>(
          q, k, v, beta, g, state, valid_len, *params, out, new_state);
      break;
  }
  return cudaPeekAtLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchGatedDeltaUpdateWithRowStates(
    const LiteRtNvidiaGatedDeltaParams* params, const float* q, const float* k,
    const float* v, const float* beta, const float* g, const float* state,
    const int32_t* valid_len, float* out, float* new_state,
    const LiteRtNvidiaRowStateOutputs* row_states, void* workspace,
    cudaStream_t stream) {
  if (row_states == nullptr || row_states->count == 0) {
    return LiteRtNvidiaLaunchGatedDeltaUpdateWithWorkspace(
        params, q, k, v, beta, g, state, valid_len, out, new_state, workspace,
        stream);
  }
  if (!LiteRtNvidiaGatedDeltaSupports(params) || q == nullptr ||
      k == nullptr || v == nullptr || beta == nullptr || g == nullptr ||
      state == nullptr || out == nullptr || new_state == nullptr ||
      !ValidateRowStates(*row_states, params->tokens - 1, state, new_state,
                         out)) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(params->heads, params->value_dim / kColumns);
  switch (params->key_dim) {
    case 64:
      GatedDeltaUpdateRowStatesKernel<64><<<grid, kThreads, 0, stream>>>(
          q, k, v, beta, g, state, valid_len, *params, out, new_state,
          *row_states);
      break;
    case 128:
      GatedDeltaUpdateRowStatesKernel<128><<<grid, kThreads, 0, stream>>>(
          q, k, v, beta, g, state, valid_len, *params, out, new_state,
          *row_states);
      break;
    default:
      GatedDeltaUpdateRowStatesKernel<256><<<grid, kThreads, 0, stream>>>(
          q, k, v, beta, g, state, valid_len, *params, out, new_state,
          *row_states);
      break;
  }
  return cudaPeekAtLastError();
}

extern "C" bool LiteRtNvidiaShortConvSupports(
    const LiteRtNvidiaShortConvParams* params) {
  return params != nullptr && params->channels >= 1 && params->tokens >= 1 &&
         params->tokens <= 65535 && params->taps >= 2 &&
         params->taps <= kMaxTaps && std::isfinite(params->residual_scale) &&
         params->residual_scale >= 0.0f && params->num_heads >= 0 &&
         (params->num_heads == 0 || params->channels % params->num_heads == 0);
}

extern "C" cudaError_t LiteRtNvidiaLaunchShortConvWithDynamic(
    const LiteRtNvidiaShortConvParams* params, const float* x,
    const float* state, const float* weight, const float* dyn_weight,
    const int32_t* valid_len, float* y, float* new_state, cudaStream_t stream) {
  if (!LiteRtNvidiaShortConvSupports(params) || x == nullptr ||
      state == nullptr || weight == nullptr || y == nullptr ||
      new_state == nullptr ||
      ((params->num_heads > 0) != (dyn_weight != nullptr))) {
    return cudaErrorInvalidValue;
  }
  const int blocks = (params->channels + kConvThreads - 1) / kConvThreads;
  ShortConvOutputKernel<<<dim3(blocks, params->tokens), kConvThreads, 0,
                          stream>>>(x, state, weight, dyn_weight, *params, y);
  if (params->taps <= 8) {
    ShortConvStateKernel<8><<<blocks, kConvThreads, 0, stream>>>(
        x, state, valid_len, *params, new_state);
  } else {
    ShortConvStateKernel<kMaxTaps><<<blocks, kConvThreads, 0, stream>>>(
        x, state, valid_len, *params, new_state);
  }
  return cudaPeekAtLastError();
}

extern "C" void LiteRtNvidiaSetGatedDeltaWyPrepForTest(int32_t mode) {
  g_wy_prep_for_test.store(mode, std::memory_order_relaxed);
}

extern "C" cudaError_t LiteRtNvidiaLaunchShortConv(
    const LiteRtNvidiaShortConvParams* params, const float* x,
    const float* state, const float* weight, const int32_t* valid_len,
    float* y, float* new_state, cudaStream_t stream) {
  return LiteRtNvidiaLaunchShortConvWithDynamic(
      params, x, state, weight, /*dyn_weight=*/nullptr, valid_len, y, new_state,
      stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchShortConvWithRowStates(
    const LiteRtNvidiaShortConvParams* params, const float* x,
    const float* state, const float* weight, const float* dyn_weight,
    const int32_t* valid_len, float* y, float* new_state,
    const LiteRtNvidiaRowStateOutputs* row_states, cudaStream_t stream) {
  if (row_states == nullptr || row_states->count == 0) {
    return LiteRtNvidiaLaunchShortConvWithDynamic(
        params, x, state, weight, dyn_weight, valid_len, y, new_state, stream);
  }
  if (!LiteRtNvidiaShortConvSupports(params) || x == nullptr ||
      state == nullptr || weight == nullptr || y == nullptr ||
      new_state == nullptr ||
      ((params->num_heads > 0) != (dyn_weight != nullptr)) ||
      !ValidateRowStates(*row_states, params->tokens, state, new_state, y)) {
    return cudaErrorInvalidValue;
  }
  const int blocks = (params->channels + kConvThreads - 1) / kConvThreads;
  ShortConvOutputKernel<<<dim3(blocks, params->tokens), kConvThreads, 0,
                          stream>>>(x, state, weight, dyn_weight, *params, y);
  if (params->taps <= 8) {
    ShortConvStateWithRowStatesKernel<8><<<blocks, kConvThreads, 0, stream>>>(
        x, state, valid_len, *params, new_state, *row_states);
  } else {
    ShortConvStateWithRowStatesKernel<kMaxTaps>
        <<<blocks, kConvThreads, 0, stream>>>(x, state, valid_len, *params,
                                              new_state, *row_states);
  }
  return cudaPeekAtLastError();
}
