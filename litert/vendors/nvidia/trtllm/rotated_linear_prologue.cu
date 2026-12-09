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

#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace litert::nvidia::rotated_linear_prologue {
namespace {

constexpr int kWarpSize = 32;
constexpr int kReduceThreads = 256;
constexpr int kReduceWarps = kReduceThreads / kWarpSize;
constexpr unsigned kFullWarpMask = 0xffffffffu;
constexpr int32_t kMaxInputSize = 8192;
constexpr int32_t kMaxFactor = 256;
// Default per-block dynamic shared memory threshold before opting in to the
// extended per-block shared memory limit (static smem is <= 1.1 KiB, so 44 KiB
// dynamic stays safely below the 48 KiB default across SM 8.x/12.0).
constexpr size_t kDefaultSafeDynamicSmem = 44 * 1024;
constexpr size_t kMaxDynamicSmem =
    2 * static_cast<size_t>(kMaxInputSize) * sizeof(float);

__device__ __forceinline__ float Bf16BitsToFloat(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ float4 UnpackBf16x4(uint2 packed) {
  float4 v;
  v.x = Bf16BitsToFloat(static_cast<uint16_t>(packed.x & 0xffffu));
  v.y = Bf16BitsToFloat(static_cast<uint16_t>(packed.x >> 16));
  v.z = Bf16BitsToFloat(static_cast<uint16_t>(packed.y & 0xffffu));
  v.w = Bf16BitsToFloat(static_cast<uint16_t>(packed.y >> 16));
  return v;
}

__device__ __forceinline__ uint2 PackBf16x4(float a, float b, float c,
                                            float d) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
  uint2 packed;
  packed.x = *reinterpret_cast<const uint32_t*>(&lo);
  packed.y = *reinterpret_cast<const uint32_t*>(&hi);
  return packed;
}

// Rounds to nearest integer with ties to even, canonicalizing -0.0f to +0.0f
// so quantized integers match the host reference bit-for-bit.
__device__ __forceinline__ float RoundHalfToEven(float value) {
  const float rounded = rintf(value);
  return rounded == 0.0f ? 0.0f : rounded;
}

__device__ __forceinline__ float ClampInt8(float value) {
  return fminf(fmaxf(value, -128.0f), 127.0f);
}

// Accumulates four consecutive products in exact ascending i order.
__device__ __forceinline__ void Dot4Accum(float& acc, float4 x, float4 w) {
  acc = fmaf(x.x, w.x, acc);
  acc = fmaf(x.y, w.y, acc);
  acc = fmaf(x.z, w.z, acc);
  acc = fmaf(x.w, w.w, acc);
}

// Outer-product accumulation over 4 consecutive k values x 4 contiguous j
// columns in exact ascending k order.
__device__ __forceinline__ void Scale4Accum(float4& acc, float4 w, float4 x0,
                                            float4 x1, float4 x2, float4 x3) {
  acc.x = fmaf(w.x, x0.x, acc.x);
  acc.y = fmaf(w.x, x0.y, acc.y);
  acc.z = fmaf(w.x, x0.z, acc.z);
  acc.w = fmaf(w.x, x0.w, acc.w);
  acc.x = fmaf(w.y, x1.x, acc.x);
  acc.y = fmaf(w.y, x1.y, acc.y);
  acc.z = fmaf(w.y, x1.z, acc.z);
  acc.w = fmaf(w.y, x1.w, acc.w);
  acc.x = fmaf(w.z, x2.x, acc.x);
  acc.y = fmaf(w.z, x2.y, acc.y);
  acc.z = fmaf(w.z, x2.z, acc.z);
  acc.w = fmaf(w.z, x2.w, acc.w);
  acc.x = fmaf(w.w, x3.x, acc.x);
  acc.y = fmaf(w.w, x3.y, acc.y);
  acc.z = fmaf(w.w, x3.z, acc.z);
  acc.w = fmaf(w.w, x3.w, acc.w);
}

// Swizzled float4 shared-memory index for [m, d] matrices.
// When kSwizzle is true, d % 32 == 0 so d4 = d / 4 is a multiple of 8; XORing
// the low 3 bits of c4 with (r & 7) is a zero-overhead bijection eliminating
// all LDS.128 / STS.128 and stride-256 LDS.32 bank conflicts.
// When kSwizzle is false, stride4 is odd (d4 or d4 + 1), which is coprime to
// 8 and likewise bank-conflict-free for LDS.128 / STS.128.
template <bool kSwizzle>
__device__ __forceinline__ int SmemIdx4(int r, int c4, int stride4) {
  if constexpr (kSwizzle) {
    return r * stride4 + (c4 ^ (r & 7));
  } else {
    return r * stride4 + c4;
  }
}

// Fast unrotated (d == 0) vectorized kernel for row_sum == nullptr,
// input_size % 4 == 0, and 8-byte aligned x/activation. Zero dynamic shared
// memory, single global read pass cached in registers (<= 16 floats/thread).
template <int kBlockThreads, int kMaxVecs>
__global__ void __launch_bounds__(kBlockThreads)
    UnrotatedPrologueVecKernel(const uint2* __restrict__ x,
                               uint2* __restrict__ activation,
                               float* __restrict__ row_scale,
                               int32_t input_size, int32_t quant,
                               int32_t emit) {
  constexpr int kBlockWarps = kBlockThreads / kWarpSize;
  __shared__ float warp_min[kBlockWarps];
  __shared__ float warp_max[kBlockWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int total4 = input_size >> 2;
  const size_t row = static_cast<size_t>(blockIdx.x);
  const size_t row_offset4 = row * static_cast<size_t>(total4);
  const uint2* x_row = x + row_offset4;
  uint2* out_row = activation + row_offset4;

  if (quant == kLiteRtNvidiaRotatedLinearQuantNone) {
    if (row_scale != nullptr && tid == 0) {
      row_scale[row] = 1.0f;
    }
#pragma unroll
    for (int step = 0; step < kMaxVecs; ++step) {
      const int idx4 = tid + step * kBlockThreads;
      if (idx4 < total4) {
        const float4 v = UnpackBf16x4(__ldg(x_row + idx4));
        out_row[idx4] = PackBf16x4(v.x, v.y, v.z, v.w);
      }
    }
    return;
  }

  float4 vals[kMaxVecs];
  float t_min = 0.0f;
  float t_max = 0.0f;
#pragma unroll
  for (int step = 0; step < kMaxVecs; ++step) {
    const int idx4 = tid + step * kBlockThreads;
    if (idx4 < total4) {
      const float4 v = UnpackBf16x4(__ldg(x_row + idx4));
      vals[step] = v;
      t_min = fminf(t_min, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
      t_max = fmaxf(t_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
  }

#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
    t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
  }
  if (lane == 0) {
    warp_min[warp] = t_min;
    warp_max[warp] = t_max;
  }
  __syncthreads();

  float rmin = 0.0f;
  float rmax = 0.0f;
#pragma unroll
  for (int w = 0; w < kBlockWarps; ++w) {
    rmin = fminf(rmin, warp_min[w]);
    rmax = fmaxf(rmax, warp_max[w]);
  }

  const float range = rmax - rmin;
  const float scale = __fdiv_rn(range, 255.0f);
  const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
  const float zp = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
  if (row_scale != nullptr && tid == 0) {
    row_scale[row] = scale;
  }
  const bool emit_int = (emit == kLiteRtNvidiaRotatedLinearEmitInteger);
#pragma unroll
  for (int step = 0; step < kMaxVecs; ++step) {
    const int idx4 = tid + step * kBlockThreads;
    if (idx4 < total4) {
      const float4 v = vals[step];
      const float dx = ClampInt8(RoundHalfToEven(fmaf(v.x, inv, zp))) - zp;
      const float dy = ClampInt8(RoundHalfToEven(fmaf(v.y, inv, zp))) - zp;
      const float dz = ClampInt8(RoundHalfToEven(fmaf(v.z, inv, zp))) - zp;
      const float dw = ClampInt8(RoundHalfToEven(fmaf(v.w, inv, zp))) - zp;
      out_row[idx4] = PackBf16x4(
          emit_int ? dx : (dx * scale), emit_int ? dy : (dy * scale),
          emit_int ? dz : (dz * scale), emit_int ? dw : (dw * scale));
    }
  }
}

// Unrotated (d == 0) scalar kernel preserving exact 256-thread row_sum order
// (and supporting odd input_size or unaligned pointers) with zero dynamic
// shared memory. kMaxPerThread > 0 caches elements in registers (single global
// read pass); kMaxPerThread == 0 uses a 2-pass L1-cached read for I > 4096.
template <int kMaxPerThread>
__global__ void __launch_bounds__(kReduceThreads)
    UnrotatedPrologueScalarKernel(const uint16_t* __restrict__ x,
                                  __nv_bfloat16* __restrict__ activation,
                                  float* __restrict__ row_scale,
                                  float* __restrict__ row_sum,
                                  int32_t input_size, int32_t quant,
                                  int32_t emit) {
  __shared__ float warp_min[kReduceWarps];
  __shared__ float warp_max[kReduceWarps];
  __shared__ float warp_sum[kReduceWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t row = static_cast<size_t>(blockIdx.x);
  const size_t row_offset = row * static_cast<size_t>(input_size);
  const uint16_t* x_row = x + row_offset;
  __nv_bfloat16* out_row = activation + row_offset;

  float vals[kMaxPerThread > 0 ? kMaxPerThread : 1];
  float t_min = 0.0f;
  float t_max = 0.0f;
  float t_sum = 0.0f;
  if constexpr (kMaxPerThread > 0) {
#pragma unroll
    for (int step = 0; step < kMaxPerThread; ++step) {
      const int k = tid + step * kReduceThreads;
      if (k < input_size) {
        const float val = Bf16BitsToFloat(__ldg(x_row + k));
        vals[step] = val;
        t_min = fminf(t_min, val);
        t_max = fmaxf(t_max, val);
        t_sum += val;
      }
    }
  } else {
    static_cast<void>(vals);
    for (int k = tid; k < input_size; k += kReduceThreads) {
      const float val = Bf16BitsToFloat(__ldg(x_row + k));
      t_min = fminf(t_min, val);
      t_max = fmaxf(t_max, val);
      t_sum += val;
    }
  }

  const bool need_sum = (row_sum != nullptr);
  const bool need_quant = (quant != kLiteRtNvidiaRotatedLinearQuantNone);
  if (need_sum || need_quant) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      if (need_quant) {
        t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
        t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
      }
      if (need_sum) {
        t_sum += __shfl_down_sync(kFullWarpMask, t_sum, offset);
      }
    }
    if (lane == 0) {
      if (need_quant) {
        warp_min[warp] = t_min;
        warp_max[warp] = t_max;
      }
      if (need_sum) {
        warp_sum[warp] = t_sum;
      }
    }
    __syncthreads();
  }

  if (need_sum && tid == 0) {
    float total_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kReduceWarps; ++w) {
      total_sum += warp_sum[w];
    }
    row_sum[row] = total_sum;
  }

  if (!need_quant) {
    if (row_scale != nullptr && tid == 0) {
      row_scale[row] = 1.0f;
    }
    if constexpr (kMaxPerThread > 0) {
#pragma unroll
      for (int step = 0; step < kMaxPerThread; ++step) {
        const int k = tid + step * kReduceThreads;
        if (k < input_size) {
          out_row[k] = __float2bfloat16_rn(vals[step]);
        }
      }
    } else {
      for (int k = tid; k < input_size; k += kReduceThreads) {
        out_row[k] = __float2bfloat16_rn(Bf16BitsToFloat(__ldg(x_row + k)));
      }
    }
    return;
  }

  float rmin = 0.0f;
  float rmax = 0.0f;
#pragma unroll
  for (int w = 0; w < kReduceWarps; ++w) {
    rmin = fminf(rmin, warp_min[w]);
    rmax = fmaxf(rmax, warp_max[w]);
  }
  const float range = rmax - rmin;
  const float scale = __fdiv_rn(range, 255.0f);
  const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
  const float zp = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
  if (row_scale != nullptr && tid == 0) {
    row_scale[row] = scale;
  }
  const bool emit_int = (emit == kLiteRtNvidiaRotatedLinearEmitInteger);
  if constexpr (kMaxPerThread > 0) {
#pragma unroll
    for (int step = 0; step < kMaxPerThread; ++step) {
      const int k = tid + step * kReduceThreads;
      if (k < input_size) {
        const float q = ClampInt8(RoundHalfToEven(fmaf(vals[step], inv, zp)));
        const float diff = q - zp;
        out_row[k] = __float2bfloat16_rn(emit_int ? diff : (diff * scale));
      }
    }
  } else {
    static_cast<void>(vals);
    for (int k = tid; k < input_size; k += kReduceThreads) {
      const float val = Bf16BitsToFloat(__ldg(x_row + k));
      const float q = ClampInt8(RoundHalfToEven(fmaf(val, inv, zp)));
      const float diff = q - zp;
      out_row[k] = __float2bfloat16_rn(emit_int ? diff : (diff * scale));
    }
  }
}

// High-throughput bank-conflict-free rotated prologue kernel for
// quant != QuantAll, d % 4 == 0, (!kTwoStage || m % 4 == 0), and aligned
// float4/uint2 operands. Preserves exact FP32 fmaf and 256-thread row_sum
// reduction order bit-for-bit with rotated_linear_prologue_reference.h.
template <bool kSwizzle, bool kTwoStage, int kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads)
    RotatedLinearPrologueFastKernel(const uint2* __restrict__ x,
                                    const float4* __restrict__ rot_d4,
                                    const float4* __restrict__ rot_m4,
                                    uint2* __restrict__ activation,
                                    float* __restrict__ row_scale,
                                    float* __restrict__ row_sum,
                                    int32_t input_size, int32_t d,
                                    int32_t stride4, int32_t quant,
                                    int32_t emit) {
  constexpr int kBlockWarps = kBlockThreads / kWarpSize;
  extern __shared__ float4 smem4[];
  __shared__ float warp_min[kBlockWarps];
  __shared__ float warp_max[kBlockWarps];
  __shared__ float warp_sum[kReduceWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int d4 = d >> 2;
  const int m = input_size / d;
  const int total4 = input_size >> 2;
  const size_t row = static_cast<size_t>(blockIdx.x);
  const size_t row_offset4 = row * static_cast<size_t>(total4);

  float4* buf_a4 = smem4;
  float4* buf_b4 = smem4 + static_cast<size_t>(m) * stride4;

  // Step 1: Load BF16 row as coalesced uint2 chunks into swizzled/padded smem.
  const uint2* x_row = x + row_offset4;
  const int step_r4 = kBlockThreads / d4;
  const int step_c4 = kBlockThreads - step_r4 * d4;
  {
    int r = tid / d4;
    int c4 = tid - r * d4;
    for (int idx4 = tid; idx4 < total4; idx4 += kBlockThreads) {
      buf_a4[SmemIdx4<kSwizzle>(r, c4, stride4)] =
          UnpackBf16x4(__ldg(x_row + idx4));
      r += step_r4;
      c4 += step_c4;
      if (c4 >= d4) {
        c4 -= d4;
        ++r;
      }
    }
  }
  __syncthreads();

  // Step 2: Stage d -- y[b][o] = sum_{i=0..d-1} buf_a[b][i] * rot_d[o*d + i].
  // Register-blocked over (blocks x outputs) with double-buffered float4 rot_d
  // loads so every SM stays FP32-FMA-bound with zero shared bank conflicts.
  if ((d & 7) == 0 && (m & 15) == 0 && (m >> 1) * (d >> 3) >= kBlockThreads) {
    // 2 blocks x 8 outputs per thread (64 FMAs per i4 step).
    const int m_half = m >> 1;
    const int o_tiles8 = d >> 3;
    const int total_tiles = m_half * o_tiles8;
    for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
      const int o_tile8 = idx / m_half;
      const int lb = idx - o_tile8 * m_half;
      const int b0 = lb;
      const int b1 = lb + m_half;
      const int b0_base = b0 * stride4;
      const int b1_base = b1 * stride4;
      const int b_xor = b0 & 7;  // m_half % 8 == 0 => (b1 & 7) == (b0 & 7).
      const int o0 = o_tile8 << 3;
      const float4* r_base = rot_d4 + static_cast<size_t>(o0) * d4;

      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;

      for (int i4 = 0; i4 < d4; ++i4) {
        const int col = kSwizzle ? (i4 ^ b_xor) : i4;
        const float4 x0 = buf_a4[b0_base + col];
        const float4 x1 = buf_a4[b1_base + col];
        const float4* r_cur = r_base + i4;
        float4 w0 = __ldg(r_cur);
        float4 w1 = __ldg(r_cur + d4);
        r_cur += 2 * d4;
        Dot4Accum(a0, x0, w0);
        Dot4Accum(c0, x1, w0);
        w0 = __ldg(r_cur);
        Dot4Accum(a1, x0, w1);
        Dot4Accum(c1, x1, w1);
        w1 = __ldg(r_cur + d4);
        r_cur += 2 * d4;
        Dot4Accum(a2, x0, w0);
        Dot4Accum(c2, x1, w0);
        w0 = __ldg(r_cur);
        Dot4Accum(a3, x0, w1);
        Dot4Accum(c3, x1, w1);
        w1 = __ldg(r_cur + d4);
        r_cur += 2 * d4;
        Dot4Accum(a4, x0, w0);
        Dot4Accum(c4, x1, w0);
        w0 = __ldg(r_cur);
        Dot4Accum(a5, x0, w1);
        Dot4Accum(c5, x1, w1);
        w1 = __ldg(r_cur + d4);
        Dot4Accum(a6, x0, w0);
        Dot4Accum(c6, x1, w0);
        Dot4Accum(a7, x0, w1);
        Dot4Accum(c7, x1, w1);
      }
      const int out_c0 = o_tile8 << 1;
      const int out_c1 = out_c0 + 1;
      const int col_o0 = kSwizzle ? (out_c0 ^ b_xor) : out_c0;
      const int col_o1 = kSwizzle ? (out_c1 ^ b_xor) : out_c1;
      buf_b4[b0_base + col_o0] = make_float4(a0, a1, a2, a3);
      buf_b4[b0_base + col_o1] = make_float4(a4, a5, a6, a7);
      buf_b4[b1_base + col_o0] = make_float4(c0, c1, c2, c3);
      buf_b4[b1_base + col_o1] = make_float4(c4, c5, c6, c7);
    }
  } else if ((m & 15) == 0 && (m >> 1) * d4 >= kBlockThreads) {
    // 2 blocks x 4 outputs per thread (32 FMAs per i4 step).
    const int m_half = m >> 1;
    const int total_tiles = m_half * d4;
    for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
      const int o_tile4 = idx / m_half;
      const int lb = idx - o_tile4 * m_half;
      const int b0 = lb;
      const int b1 = lb + m_half;
      const int b0_base = b0 * stride4;
      const int b1_base = b1 * stride4;
      const int b_xor = b0 & 7;
      const int o0 = o_tile4 << 2;
      const float4* r_base = rot_d4 + static_cast<size_t>(o0) * d4;

      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

      for (int i4 = 0; i4 < d4; ++i4) {
        const int col = kSwizzle ? (i4 ^ b_xor) : i4;
        const float4 x0 = buf_a4[b0_base + col];
        const float4 x1 = buf_a4[b1_base + col];
        const float4* r_cur = r_base + i4;
        float4 w0 = __ldg(r_cur);
        float4 w1 = __ldg(r_cur + d4);
        r_cur += 2 * d4;
        Dot4Accum(a0, x0, w0);
        Dot4Accum(c0, x1, w0);
        w0 = __ldg(r_cur);
        Dot4Accum(a1, x0, w1);
        Dot4Accum(c1, x1, w1);
        w1 = __ldg(r_cur + d4);
        Dot4Accum(a2, x0, w0);
        Dot4Accum(c2, x1, w0);
        Dot4Accum(a3, x0, w1);
        Dot4Accum(c3, x1, w1);
      }
      const int col_o = kSwizzle ? (o_tile4 ^ b_xor) : o_tile4;
      buf_b4[b0_base + col_o] = make_float4(a0, a1, a2, a3);
      buf_b4[b1_base + col_o] = make_float4(c0, c1, c2, c3);
    }
  } else {
    // 1 block x 4 outputs per thread (small or non-multiple-of-16 m).
    const int total_tiles = m * d4;
    for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
      const int o_tile4 = idx / m;
      const int b = idx - o_tile4 * m;
      const int b_base = b * stride4;
      const int b_xor = b & 7;
      const int o0 = o_tile4 << 2;
      const float4* r_base = rot_d4 + static_cast<size_t>(o0) * d4;

      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

      for (int i4 = 0; i4 < d4; ++i4) {
        const int col = kSwizzle ? (i4 ^ b_xor) : i4;
        const float4 x0 = buf_a4[b_base + col];
        const float4* r_cur = r_base + i4;
        float4 w0 = __ldg(r_cur);
        float4 w1 = __ldg(r_cur + d4);
        r_cur += 2 * d4;
        Dot4Accum(a0, x0, w0);
        w0 = __ldg(r_cur);
        Dot4Accum(a1, x0, w1);
        w1 = __ldg(r_cur + d4);
        Dot4Accum(a2, x0, w0);
        Dot4Accum(a3, x0, w1);
      }
      const int col_o = kSwizzle ? (o_tile4 ^ b_xor) : o_tile4;
      buf_b4[b_base + col_o] = make_float4(a0, a1, a2, a3);
    }
  }
  __syncthreads();

  // Step 3: Stage m -- z[p][j] = sum_{k=0..m-1} rot_m[p*m + k] * buf_b[k][j].
  if constexpr (kTwoStage) {
    const int m4 = m >> 2;
    if (d4 * m4 >= kBlockThreads) {
      // 4 columns (1 float4) x 4 output rows per thread (64 FMAs per k4 step).
      const int total_tiles = d4 * m4;
      for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
        const int p_tile4 = idx / d4;
        const int j4 = idx - p_tile4 * d4;
        const int p0 = p_tile4 << 2;
        const float4* rm_base = rot_m4 + static_cast<size_t>(p0) * m4;

        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 x0 = buf_b4[SmemIdx4<kSwizzle>(k0 + 0, j4, stride4)];
          const float4 x1 = buf_b4[SmemIdx4<kSwizzle>(k0 + 1, j4, stride4)];
          const float4 x2 = buf_b4[SmemIdx4<kSwizzle>(k0 + 2, j4, stride4)];
          const float4 x3 = buf_b4[SmemIdx4<kSwizzle>(k0 + 3, j4, stride4)];
          const float4* rm_cur = rm_base + k4;
          float4 w0 = __ldg(rm_cur);
          float4 w1 = __ldg(rm_cur + m4);
          rm_cur += 2 * m4;
          Scale4Accum(acc0, w0, x0, x1, x2, x3);
          w0 = __ldg(rm_cur);
          Scale4Accum(acc1, w1, x0, x1, x2, x3);
          w1 = __ldg(rm_cur + m4);
          Scale4Accum(acc2, w0, x0, x1, x2, x3);
          Scale4Accum(acc3, w1, x0, x1, x2, x3);
        }
        buf_a4[SmemIdx4<kSwizzle>(p0 + 0, j4, stride4)] = acc0;
        buf_a4[SmemIdx4<kSwizzle>(p0 + 1, j4, stride4)] = acc1;
        buf_a4[SmemIdx4<kSwizzle>(p0 + 2, j4, stride4)] = acc2;
        buf_a4[SmemIdx4<kSwizzle>(p0 + 3, j4, stride4)] = acc3;
      }
    } else if (d4 * (m >> 1) >= kBlockThreads) {
      // 4 columns x 2 output rows per thread (32 FMAs per k4 step).
      const int m_half = m >> 1;
      const int total_tiles = d4 * m_half;
      for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
        const int p_tile2 = idx / d4;
        const int j4 = idx - p_tile2 * d4;
        const int p0 = p_tile2 << 1;
        const float4* rm_base = rot_m4 + static_cast<size_t>(p0) * m4;

        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 x0 = buf_b4[SmemIdx4<kSwizzle>(k0 + 0, j4, stride4)];
          const float4 x1 = buf_b4[SmemIdx4<kSwizzle>(k0 + 1, j4, stride4)];
          const float4 x2 = buf_b4[SmemIdx4<kSwizzle>(k0 + 2, j4, stride4)];
          const float4 x3 = buf_b4[SmemIdx4<kSwizzle>(k0 + 3, j4, stride4)];
          const float4* rm_cur = rm_base + k4;
          const float4 w0 = __ldg(rm_cur);
          const float4 w1 = __ldg(rm_cur + m4);
          Scale4Accum(acc0, w0, x0, x1, x2, x3);
          Scale4Accum(acc1, w1, x0, x1, x2, x3);
        }
        buf_a4[SmemIdx4<kSwizzle>(p0 + 0, j4, stride4)] = acc0;
        buf_a4[SmemIdx4<kSwizzle>(p0 + 1, j4, stride4)] = acc1;
      }
    } else {
      // 4 columns x 1 output row per thread (small I < 2048).
      const int total_tiles = d4 * m;
      for (int idx = tid; idx < total_tiles; idx += kBlockThreads) {
        const int p = idx / d4;
        const int j4 = idx - p * d4;
        const float4* rm_base = rot_m4 + static_cast<size_t>(p) * m4;

        float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k4 = 0; k4 < m4; ++k4) {
          const int k0 = k4 << 2;
          const float4 x0 = buf_b4[SmemIdx4<kSwizzle>(k0 + 0, j4, stride4)];
          const float4 x1 = buf_b4[SmemIdx4<kSwizzle>(k0 + 1, j4, stride4)];
          const float4 x2 = buf_b4[SmemIdx4<kSwizzle>(k0 + 2, j4, stride4)];
          const float4 x3 = buf_b4[SmemIdx4<kSwizzle>(k0 + 3, j4, stride4)];
          Scale4Accum(acc0, __ldg(rm_base + k4), x0, x1, x2, x3);
        }
        buf_a4[SmemIdx4<kSwizzle>(p, j4, stride4)] = acc0;
      }
    }
    __syncthreads();
  }

  const float4* final_buf4 = kTwoStage ? buf_a4 : buf_b4;
  uint2* out_row = activation + row_offset4;
  const bool need_sum = (row_sum != nullptr);
  const bool need_quant = (quant != kLiteRtNvidiaRotatedLinearQuantNone);

  // Fast exit when neither dynamic quantization nor row_sum is requested.
  if (!need_quant && !need_sum) {
    if (row_scale != nullptr && tid == 0) {
      row_scale[row] = 1.0f;
    }
    int r = tid / d4;
    int c4 = tid - r * d4;
    for (int idx4 = tid; idx4 < total4; idx4 += kBlockThreads) {
      const float4 v = final_buf4[SmemIdx4<kSwizzle>(r, c4, stride4)];
      out_row[idx4] = PackBf16x4(v.x, v.y, v.z, v.w);
      r += step_r4;
      c4 += step_c4;
      if (c4 >= d4) {
        c4 -= d4;
        ++r;
      }
    }
    return;
  }

  // Step 4: CTA reduction for rmin/rmax (and exact 256-thread row_sum when
  // row_sum != nullptr).
  float rmin = 0.0f;
  float rmax = 0.0f;
  if (need_sum) {
    if (tid < kReduceThreads) {
      const float* final_buf = reinterpret_cast<const float*>(final_buf4);
      const int step_r = kReduceThreads / d;
      const int step_c = kReduceThreads - step_r * d;
      int r = tid / d;
      int c = tid - r * d;
      float t_min = 0.0f;
      float t_max = 0.0f;
      float t_sum = 0.0f;
      for (int k = tid; k < input_size; k += kReduceThreads) {
        const int idx4 = SmemIdx4<kSwizzle>(r, c >> 2, stride4);
        const float val = final_buf[(idx4 << 2) + (c & 3)];
        t_min = fminf(t_min, val);
        t_max = fmaxf(t_max, val);
        t_sum += val;
        r += step_r;
        c += step_c;
        if (c >= d) {
          c -= d;
          ++r;
        }
      }
#pragma unroll
      for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
        t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
        t_sum += __shfl_down_sync(kFullWarpMask, t_sum, offset);
      }
      if (lane == 0) {
        warp_min[warp] = t_min;
        warp_max[warp] = t_max;
        warp_sum[warp] = t_sum;
      }
    }
    __syncthreads();
    if (tid == 0) {
      float total_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kReduceWarps; ++w) {
        total_sum += warp_sum[w];
      }
      row_sum[row] = total_sum;
    }
    if (need_quant) {
#pragma unroll
      for (int w = 0; w < kReduceWarps; ++w) {
        rmin = fminf(rmin, warp_min[w]);
        rmax = fmaxf(rmax, warp_max[w]);
      }
    }
  } else {
    // row_sum == nullptr && need_quant: vectorized float4 min/max across all
    // kBlockThreads (fminf/fmaxf are associative and commutative).
    float t_min = 0.0f;
    float t_max = 0.0f;
    int r = tid / d4;
    int c4 = tid - r * d4;
    for (int idx4 = tid; idx4 < total4; idx4 += kBlockThreads) {
      const float4 v = final_buf4[SmemIdx4<kSwizzle>(r, c4, stride4)];
      t_min = fminf(t_min, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
      t_max = fmaxf(t_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
      r += step_r4;
      c4 += step_c4;
      if (c4 >= d4) {
        c4 -= d4;
        ++r;
      }
    }
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
      t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
    }
    if (lane == 0) {
      warp_min[warp] = t_min;
      warp_max[warp] = t_max;
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kBlockWarps; ++w) {
      rmin = fminf(rmin, warp_min[w]);
      rmax = fmaxf(rmax, warp_max[w]);
    }
  }

  // Step 5: Vectorized quantize & coalesced uint2 BF16 store.
  if (!need_quant) {
    if (row_scale != nullptr && tid == 0) {
      row_scale[row] = 1.0f;
    }
    int r = tid / d4;
    int c4 = tid - r * d4;
    for (int idx4 = tid; idx4 < total4; idx4 += kBlockThreads) {
      const float4 v = final_buf4[SmemIdx4<kSwizzle>(r, c4, stride4)];
      out_row[idx4] = PackBf16x4(v.x, v.y, v.z, v.w);
      r += step_r4;
      c4 += step_c4;
      if (c4 >= d4) {
        c4 -= d4;
        ++r;
      }
    }
    return;
  }

  const float range = rmax - rmin;
  const float scale = __fdiv_rn(range, 255.0f);
  const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
  const float zp = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
  if (row_scale != nullptr && tid == 0) {
    row_scale[row] = scale;
  }
  const bool emit_int = (emit == kLiteRtNvidiaRotatedLinearEmitInteger);
  int r = tid / d4;
  int c4 = tid - r * d4;
  for (int idx4 = tid; idx4 < total4; idx4 += kBlockThreads) {
    const float4 v = final_buf4[SmemIdx4<kSwizzle>(r, c4, stride4)];
    const float dx = ClampInt8(RoundHalfToEven(fmaf(v.x, inv, zp))) - zp;
    const float dy = ClampInt8(RoundHalfToEven(fmaf(v.y, inv, zp))) - zp;
    const float dz = ClampInt8(RoundHalfToEven(fmaf(v.z, inv, zp))) - zp;
    const float dw = ClampInt8(RoundHalfToEven(fmaf(v.w, inv, zp))) - zp;
    out_row[idx4] = PackBf16x4(
        emit_int ? dx : (dx * scale), emit_int ? dy : (dy * scale),
        emit_int ? dz : (dz * scale), emit_int ? dw : (dw * scale));
    r += step_r4;
    c4 += step_c4;
    if (c4 >= d4) {
      c4 -= d4;
      ++r;
    }
  }
}

// General rotated kernel handling QuantAll, non-multiple-of-4 d or m,
// unaligned pointers, and large-m padded-smem fallbacks. Uses padded stride
// (d + 1 when d is even and fits in kMaxDynamicSmem) to avoid bank conflicts
// on power-of-2 d while staying bit-exact with the host reference.
__global__ void __launch_bounds__(kReduceThreads)
    RotatedLinearPrologueGeneralKernel(
        const uint16_t* __restrict__ x, const float* __restrict__ rot_d,
        const float* __restrict__ rot_m, __nv_bfloat16* __restrict__ activation,
        float* __restrict__ row_scale, float* __restrict__ row_sum,
        int32_t input_size, int32_t d, int32_t stride, int32_t two_stage,
        int32_t quant, int32_t emit) {
  extern __shared__ float smem[];
  __shared__ float stage_scales[kMaxFactor];
  __shared__ float warp_min[kReduceWarps];
  __shared__ float warp_max[kReduceWarps];
  __shared__ float warp_sum[kReduceWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int m = input_size / d;
  const size_t row = static_cast<size_t>(blockIdx.x);
  const size_t row_offset = row * static_cast<size_t>(input_size);

  float* buf_a = smem;
  float* buf_b = smem + static_cast<size_t>(m) * stride;

  // Load BF16 row into padded FP32 shared memory.
  const uint16_t* x_row = x + row_offset;
  for (int k = tid; k < input_size; k += kReduceThreads) {
    const int r = k / d;
    const int c = k - r * d;
    buf_a[r * stride + c] = Bf16BitsToFloat(__ldg(x_row + k));
  }
  __syncthreads();

  // Stage d in strips of at most kMaxFactor blocks so QuantAll scales fit in
  // stage_scales[kMaxFactor] even when two_stage == 0 and m > kMaxFactor.
  for (int b0 = 0; b0 < m; b0 += kMaxFactor) {
    const int rem = m - b0;
    const int strip_blocks = rem < kMaxFactor ? rem : kMaxFactor;
    if (quant == kLiteRtNvidiaRotatedLinearQuantAll) {
      for (int lb = tid; lb < strip_blocks; lb += kReduceThreads) {
        float* block_ptr = buf_a + (b0 + lb) * stride;
        float b_min = 0.0f;
        float b_max = 0.0f;
        for (int i = 0; i < d; ++i) {
          const float val = block_ptr[i];
          b_min = fminf(b_min, val);
          b_max = fmaxf(b_max, val);
        }
        const float range = b_max - b_min;
        const float scale = __fdiv_rn(range, 255.0f);
        const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
        const float zp =
            ClampInt8(RoundHalfToEven(fmaf(-b_min, inv, -128.0f)));
        stage_scales[lb] = scale;
        for (int i = 0; i < d; ++i) {
          const float q =
              ClampInt8(RoundHalfToEven(fmaf(block_ptr[i], inv, zp)));
          block_ptr[i] = q - zp;
        }
      }
      __syncthreads();
    }

    const int strip_elems = strip_blocks * d;
    for (int idx = tid; idx < strip_elems; idx += kReduceThreads) {
      const int o = idx / strip_blocks;
      const int lb = idx - o * strip_blocks;
      const int b = b0 + lb;
      const float* block_ptr = buf_a + b * stride;
      const float* rot_row = rot_d + o * d;
      float acc = 0.0f;
      for (int i = 0; i < d; ++i) {
        acc = fmaf(block_ptr[i], __ldg(rot_row + i), acc);
      }
      if (quant == kLiteRtNvidiaRotatedLinearQuantAll) {
        acc *= stage_scales[lb];
      }
      buf_b[b * stride + o] = acc;
    }
    __syncthreads();
  }

  float* final_buf = buf_b;
  if (two_stage != 0) {
    if (quant == kLiteRtNvidiaRotatedLinearQuantAll) {
      for (int j = tid; j < d; j += kReduceThreads) {
        float c_min = 0.0f;
        float c_max = 0.0f;
        for (int k = 0; k < m; ++k) {
          const float val = buf_b[k * stride + j];
          c_min = fminf(c_min, val);
          c_max = fmaxf(c_max, val);
        }
        const float range = c_max - c_min;
        const float scale = __fdiv_rn(range, 255.0f);
        const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
        const float zp =
            ClampInt8(RoundHalfToEven(fmaf(-c_min, inv, -128.0f)));
        stage_scales[j] = scale;
        for (int k = 0; k < m; ++k) {
          const float q =
              ClampInt8(RoundHalfToEven(fmaf(buf_b[k * stride + j], inv, zp)));
          buf_b[k * stride + j] = q - zp;
        }
      }
      __syncthreads();
    }

    for (int idx = tid; idx < input_size; idx += kReduceThreads) {
      const int p = idx / d;
      const int j = idx - p * d;
      const float* rot_row = rot_m + p * m;
      float acc = 0.0f;
      for (int k = 0; k < m; ++k) {
        acc = fmaf(__ldg(rot_row + k), buf_b[k * stride + j], acc);
      }
      if (quant == kLiteRtNvidiaRotatedLinearQuantAll) {
        acc *= stage_scales[j];
      }
      buf_a[p * stride + j] = acc;
    }
    __syncthreads();
    final_buf = buf_a;
  }

  const bool need_sum = (row_sum != nullptr);
  const bool need_quant = (quant != kLiteRtNvidiaRotatedLinearQuantNone);
  float rmin = 0.0f;
  float rmax = 0.0f;
  if (need_sum || need_quant) {
    float t_min = 0.0f;
    float t_max = 0.0f;
    float t_sum = 0.0f;
    for (int k = tid; k < input_size; k += kReduceThreads) {
      const int r = k / d;
      const int c = k - r * d;
      const float val = final_buf[r * stride + c];
      t_min = fminf(t_min, val);
      t_max = fmaxf(t_max, val);
      t_sum += val;
    }
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
      if (need_quant) {
        t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
        t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
      }
      if (need_sum) {
        t_sum += __shfl_down_sync(kFullWarpMask, t_sum, offset);
      }
    }
    if (lane == 0) {
      if (need_quant) {
        warp_min[warp] = t_min;
        warp_max[warp] = t_max;
      }
      if (need_sum) {
        warp_sum[warp] = t_sum;
      }
    }
    __syncthreads();
    if (need_quant) {
#pragma unroll
      for (int w = 0; w < kReduceWarps; ++w) {
        rmin = fminf(rmin, warp_min[w]);
        rmax = fmaxf(rmax, warp_max[w]);
      }
    }
    if (need_sum && tid == 0) {
      float total_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kReduceWarps; ++w) {
        total_sum += warp_sum[w];
      }
      row_sum[row] = total_sum;
    }
  }

  __nv_bfloat16* out_row = activation + row_offset;
  if (!need_quant) {
    if (row_scale != nullptr && tid == 0) {
      row_scale[row] = 1.0f;
    }
    for (int k = tid; k < input_size; k += kReduceThreads) {
      const int r = k / d;
      const int c = k - r * d;
      out_row[k] = __float2bfloat16_rn(final_buf[r * stride + c]);
    }
    return;
  }

  const float range = rmax - rmin;
  const float scale = __fdiv_rn(range, 255.0f);
  const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
  const float zp = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
  if (row_scale != nullptr && tid == 0) {
    row_scale[row] = scale;
  }
  const bool emit_int = (emit == kLiteRtNvidiaRotatedLinearEmitInteger);
  for (int k = tid; k < input_size; k += kReduceThreads) {
    const int r = k / d;
    const int c = k - r * d;
    const float q =
        ClampInt8(RoundHalfToEven(fmaf(final_buf[r * stride + c], inv, zp)));
    const float diff = q - zp;
    out_row[k] = __float2bfloat16_rn(emit_int ? diff : (diff * scale));
  }
}

// Opts in to extended dynamic shared memory once per (kernel slot, device)
// when needed, using relaxed capture mode so first-time launch during CUDA
// graph capture remains capture-safe (matching subbyte_gemm.cu).
constexpr int kMaxKernelSlots = 8;

cudaError_t EnsureDynamicSharedMemory(int slot, const void* func,
                                      size_t smem_bytes) {
  if (smem_bytes <= kDefaultSafeDynamicSmem) {
    return cudaSuccess;
  }
  int device = 0;
  const cudaError_t dev_status = cudaGetDevice(&device);
  if (dev_status != cudaSuccess) {
    return dev_status;
  }
  constexpr int kMaxDevices = 64;
  static std::atomic<int> attribute_set[kMaxKernelSlots][kMaxDevices]{};
  const bool cacheable =
      slot >= 0 && slot < kMaxKernelSlots && device >= 0 && device < kMaxDevices;
  if (!cacheable ||
      attribute_set[slot][device].load(std::memory_order_acquire) == 0) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped =
        cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    const cudaError_t status = cudaFuncSetAttribute(
        func, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kMaxDynamicSmem));
    if (swapped) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    if (status != cudaSuccess) {
      return status;
    }
    if (cacheable) {
      attribute_set[slot][device].store(1, std::memory_order_release);
    }
  }
  return cudaSuccess;
}

bool IsAligned(const void* ptr, size_t alignment) {
  return (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1)) == 0;
}

}  // namespace
}  // namespace litert::nvidia::rotated_linear_prologue

extern "C" bool LiteRtNvidiaRotatedLinearPrologueSupports(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (shape == nullptr || shape->rows < 1 || shape->input_size < 1 ||
      shape->input_size > kMaxInputSize ||
      (shape->two_stage != 0 && shape->two_stage != 1) ||
      shape->quant < kLiteRtNvidiaRotatedLinearQuantNone ||
      shape->quant > kLiteRtNvidiaRotatedLinearQuantAll ||
      (shape->emit != kLiteRtNvidiaRotatedLinearEmitDequantized &&
       shape->emit != kLiteRtNvidiaRotatedLinearEmitInteger)) {
    return false;
  }
  if (shape->d == 0) {
    return shape->two_stage == 0;
  }
  if (shape->d < 1 || shape->d > kMaxFactor ||
      shape->input_size % shape->d != 0) {
    return false;
  }
  const int32_t m = shape->input_size / shape->d;
  if (shape->two_stage != 0 && m > kMaxFactor) {
    return false;
  }
  return true;
}

extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearPrologue(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape, const void* x,
    const float* rot_d, const float* rot_m, void* activation,
    float* row_scale, float* row_sum, cudaStream_t stream) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (!LiteRtNvidiaRotatedLinearPrologueSupports(shape) || x == nullptr ||
      activation == nullptr || (shape->d > 0 && rot_d == nullptr) ||
      (shape->two_stage != 0 && rot_m == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const unsigned grid_x = static_cast<unsigned>(shape->rows);

  // Fast path 1: unrotated (d == 0), zero dynamic shared memory.
  if (shape->d == 0) {
    if (row_sum == nullptr && (shape->input_size & 3) == 0 &&
        IsAligned(x, alignof(uint2)) && IsAligned(activation, alignof(uint2))) {
      const auto* x2 = static_cast<const uint2*>(x);
      auto* act2 = static_cast<uint2*>(activation);
      if (shape->input_size <= 2048) {
        UnrotatedPrologueVecKernel<256, 2><<<grid_x, 256, 0, stream>>>(
            x2, act2, row_scale, shape->input_size, shape->quant, shape->emit);
      } else if (shape->input_size <= 4096) {
        UnrotatedPrologueVecKernel<256, 4><<<grid_x, 256, 0, stream>>>(
            x2, act2, row_scale, shape->input_size, shape->quant, shape->emit);
      } else {
        UnrotatedPrologueVecKernel<512, 4><<<grid_x, 512, 0, stream>>>(
            x2, act2, row_scale, shape->input_size, shape->quant, shape->emit);
      }
      return cudaPeekAtLastError();
    }
    const auto* x_u16 = static_cast<const uint16_t*>(x);
    auto* act_bf16 = static_cast<__nv_bfloat16*>(activation);
    if (shape->input_size <= 2048) {
      UnrotatedPrologueScalarKernel<8><<<grid_x, kReduceThreads, 0, stream>>>(
          x_u16, act_bf16, row_scale, row_sum, shape->input_size, shape->quant,
          shape->emit);
    } else if (shape->input_size <= 4096) {
      UnrotatedPrologueScalarKernel<16><<<grid_x, kReduceThreads, 0, stream>>>(
          x_u16, act_bf16, row_scale, row_sum, shape->input_size, shape->quant,
          shape->emit);
    } else {
      UnrotatedPrologueScalarKernel<0><<<grid_x, kReduceThreads, 0, stream>>>(
          x_u16, act_bf16, row_scale, row_sum, shape->input_size, shape->quant,
          shape->emit);
    }
    return cudaPeekAtLastError();
  }

  const int32_t d = shape->d;
  const int32_t m = shape->input_size / d;

  // Fast path 2: vectorized float4 swizzled/padded rotated kernel.
  const bool fast_eligible =
      shape->quant != kLiteRtNvidiaRotatedLinearQuantAll && (d & 3) == 0 &&
      (shape->two_stage == 0 || (m & 3) == 0) &&
      IsAligned(x, alignof(uint2)) && IsAligned(activation, alignof(uint2)) &&
      IsAligned(rot_d, alignof(float4)) &&
      (shape->two_stage == 0 || IsAligned(rot_m, alignof(float4)));
  if (fast_eligible) {
    const int32_t d4 = d >> 2;
    const bool swizzle = (d & 31) == 0;
    const int32_t stride4 = swizzle ? d4 : ((d4 & 1) == 0 ? (d4 + 1) : d4);
    const size_t smem_bytes =
        2 * static_cast<size_t>(m) * static_cast<size_t>(stride4) *
        sizeof(float4);
    if (smem_bytes <= kMaxDynamicSmem) {
      const auto* x2 = static_cast<const uint2*>(x);
      const auto* rd4 = reinterpret_cast<const float4*>(rot_d);
      const auto* rm4 = reinterpret_cast<const float4*>(rot_m);
      auto* act2 = static_cast<uint2*>(activation);
      if (swizzle) {
        if (shape->input_size > 4096) {
          if (shape->two_stage != 0) {
            const cudaError_t s = EnsureDynamicSharedMemory(
                /*slot=*/0,
                reinterpret_cast<const void*>(
                    RotatedLinearPrologueFastKernel<true, true, 512>),
                smem_bytes);
            if (s != cudaSuccess) return s;
            RotatedLinearPrologueFastKernel<true, true, 512>
                <<<grid_x, 512, smem_bytes, stream>>>(
                    x2, rd4, rm4, act2, row_scale, row_sum, shape->input_size,
                    d, stride4, shape->quant, shape->emit);
          } else {
            const cudaError_t s = EnsureDynamicSharedMemory(
                /*slot=*/1,
                reinterpret_cast<const void*>(
                    RotatedLinearPrologueFastKernel<true, false, 512>),
                smem_bytes);
            if (s != cudaSuccess) return s;
            RotatedLinearPrologueFastKernel<true, false, 512>
                <<<grid_x, 512, smem_bytes, stream>>>(
                    x2, rd4, rm4, act2, row_scale, row_sum, shape->input_size,
                    d, stride4, shape->quant, shape->emit);
          }
        } else {
          if (shape->two_stage != 0) {
            RotatedLinearPrologueFastKernel<true, true, 256>
                <<<grid_x, 256, smem_bytes, stream>>>(
                    x2, rd4, rm4, act2, row_scale, row_sum, shape->input_size,
                    d, stride4, shape->quant, shape->emit);
          } else {
            RotatedLinearPrologueFastKernel<true, false, 256>
                <<<grid_x, 256, smem_bytes, stream>>>(
                    x2, rd4, rm4, act2, row_scale, row_sum, shape->input_size,
                    d, stride4, shape->quant, shape->emit);
          }
        }
      } else {
        if (shape->two_stage != 0) {
          const cudaError_t s = EnsureDynamicSharedMemory(
              /*slot=*/2,
              reinterpret_cast<const void*>(
                  RotatedLinearPrologueFastKernel<false, true, 256>),
              smem_bytes);
          if (s != cudaSuccess) return s;
          RotatedLinearPrologueFastKernel<false, true, 256>
              <<<grid_x, 256, smem_bytes, stream>>>(
                  x2, rd4, rm4, act2, row_scale, row_sum, shape->input_size, d,
                  stride4, shape->quant, shape->emit);
        } else {
          const cudaError_t s = EnsureDynamicSharedMemory(
              /*slot=*/3,
              reinterpret_cast<const void*>(
                  RotatedLinearPrologueFastKernel<false, false, 256>),
              smem_bytes);
          if (s != cudaSuccess) return s;
          RotatedLinearPrologueFastKernel<false, false, 256>
              <<<grid_x, 256, smem_bytes, stream>>>(
                  x2, rd4, rm4, act2, row_scale, row_sum, shape->input_size, d,
                  stride4, shape->quant, shape->emit);
        }
      }
      return cudaPeekAtLastError();
    }
  }

  // General path: QuantAll, odd d/m, unaligned operands, or large-m fallback.
  int32_t stride = d;
  if ((d & 1) == 0 &&
      2 * static_cast<size_t>(m) * static_cast<size_t>(d + 1) * sizeof(float) <=
          kMaxDynamicSmem) {
    stride = d + 1;
  }
  const size_t smem_bytes =
      2 * static_cast<size_t>(m) * static_cast<size_t>(stride) * sizeof(float);
  const cudaError_t smem_status = EnsureDynamicSharedMemory(
      /*slot=*/4,
      reinterpret_cast<const void*>(RotatedLinearPrologueGeneralKernel),
      smem_bytes);
  if (smem_status != cudaSuccess) {
    return smem_status;
  }
  RotatedLinearPrologueGeneralKernel<<<grid_x, kReduceThreads, smem_bytes,
                                       stream>>>(
      static_cast<const uint16_t*>(x), rot_d, rot_m,
      static_cast<__nv_bfloat16*>(activation), row_scale, row_sum,
      shape->input_size, d, stride, shape->two_stage, shape->quant,
      shape->emit);
  return cudaPeekAtLastError();
}
