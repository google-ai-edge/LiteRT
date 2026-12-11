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
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation.cuh"

namespace litert::nvidia::rotated_linear_prologue {
namespace {

constexpr int kReduceThreads = 256;
constexpr int kReduceWarps = kReduceThreads / kWarpSize;
constexpr int32_t kMaxInputSize = 8192;
constexpr int32_t kMaxFactor = 256;
// Default per-block dynamic shared memory threshold before opting in to the
// extended per-block shared memory limit (static smem is <= 1.1 KiB, so 44 KiB
// dynamic stays safely below the 48 KiB default across SM 8.x/12.0).
constexpr size_t kDefaultSafeDynamicSmem = 44 * 1024;
constexpr size_t kMaxDynamicSmem =
    2 * static_cast<size_t>(kMaxInputSize) * sizeof(float);

// Rounds to nearest integer with ties to even, canonicalizing -0.0f to +0.0f
// so quantized integers match the host reference bit-for-bit.
__device__ __forceinline__ float RoundHalfToEven(float value) {
  const float rounded = rintf(value);
  return rounded == 0.0f ? 0.0f : rounded;
}

__device__ __forceinline__ float ClampInt8(float value) {
  return fminf(fmaxf(value, -128.0f), 127.0f);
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

// One key's outputs of RotatedLinearPrologueCodesKernel.
struct CodesKeyArgs {
  uint32_t* codes;  // the key's int8 codes, four to a word
  int32_t* row_offset;
  float* row_scale;
  float* row_sum;
};

struct CodesKernelArgs {
  const uint2* x;
  const float4* rot_d4;
  const float4* rot_m4;
  CodesKeyArgs rotated;
  CodesKeyArgs unrotated;  // read by the kernels of an unrotated key
  float4* rotated_fp32;
  int32_t input_size;
  int32_t d;
  int32_t stride4;
  int32_t reserved;
};

__device__ __forceinline__ uint32_t PackInt8x4(int q0, int q1, int q2,
                                               int q3) {
  return (static_cast<uint32_t>(q0) & 0xFFu) |
         ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
         ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
         ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

// The dynamic INT8 code q of `value`: no zero point comes off it.
__device__ __forceinline__ int QuantizeCode(float value, float inv, float zp) {
  return static_cast<int>(ClampInt8(RoundHalfToEven(fmaf(value, inv, zp))));
}

// The word of a key's codes that holds quad `idx4` (input dims 4 * idx4 to
// 4 * idx4 + 3) of row `row`: LiteRtNvidiaRotatedLinearCodesOffset over four.
__device__ __forceinline__ uint32_t* CodesRowBase(uint32_t* codes, size_t row,
                                                  int32_t input_size) {
  constexpr size_t kTileRows = kLiteRtNvidiaRotatedLinearCodesTileRows;
  constexpr size_t kChunkWords = kLiteRtNvidiaRotatedLinearCodesChunk / 4;
  return codes + (row / kTileRows) * kTileRows *
                     static_cast<size_t>(input_size >> 2) +
         (row % kTileRows) * kChunkWords;
}
__device__ __forceinline__ size_t CodesQuadIndex(int idx4) {
  constexpr int kChunkWords = kLiteRtNvidiaRotatedLinearCodesChunk / 4;
  constexpr size_t kTileWords =
      static_cast<size_t>(kLiteRtNvidiaRotatedLinearCodesTileRows) *
      kChunkWords;
  const uint32_t u = static_cast<uint32_t>(idx4);
  return static_cast<size_t>(u / kChunkWords) * kTileWords + (u % kChunkWords);
}

// RotatedLinearPrologueFastKernel for the prefill GEMM
// (LiteRtNvidiaLaunchRotatedLinearPrologueCodes): the same rotation, row
// range and row sum, element for element and in the same order, and then the
// row's dynamic INT8 codes q stored as the GEMM reads them, with the row's
// zero point as its offset, in place of BF16 q - zp that the GEMM's prep
// would read back and re-pack. With kUnrotated, the same for the row x
// itself, as the GEMM's prep kernel quantizes it: a kernel of its own, so
// that a launch without an unrotated key runs the kernel that has none of
// it.
//
// Steps 1 to 3 are RotatedLinearPrologueFastKernel's statements, repeated
// here rather than shared with it: that kernel's instantiations are left as
// they were compiled (see rotated_linear_rotation.cuh on what a shared body
// did to another kernel's).
template <bool kSwizzle, bool kTwoStage, int kBlockThreads, bool kUnrotated>
__global__ void __launch_bounds__(kBlockThreads)
    RotatedLinearPrologueCodesKernel(CodesKernelArgs args) {
  const uint2* __restrict__ x = args.x;
  const float4* __restrict__ rot_d4 = args.rot_d4;
  const float4* __restrict__ rot_m4 = args.rot_m4;
  const int32_t input_size = args.input_size;
  const int32_t d = args.d;
  const int32_t stride4 = args.stride4;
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

  // The unrotated key: the row x, which stage d only reads, quantized as
  // RotatedLinearGemmPrepKernel quantizes it. Its row sum is in that kernel's
  // order: 256 threads, each adding its quads tid, tid + 256, ... value by
  // value, a shuffle-down reduction per warp, the warps in ascending order.
  if constexpr (kUnrotated) {
    const bool unrotated_sum = (args.unrotated.row_sum != nullptr);
    if (tid < kReduceThreads) {
      const int step_r = kReduceThreads / d4;
      const int step_c = kReduceThreads - step_r * d4;
      int r = tid / d4;
      int c4 = tid - r * d4;
      float t_min = 0.0f;
      float t_max = 0.0f;
      float t_sum = 0.0f;
      for (int idx4 = tid; idx4 < total4; idx4 += kReduceThreads) {
        const float4 v = buf_a4[SmemIdx4<kSwizzle>(r, c4, stride4)];
        t_min = fminf(t_min, fminf(fminf(v.x, v.y), fminf(v.z, v.w)));
        t_max = fmaxf(t_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        if (unrotated_sum) {
          t_sum = __fadd_rn(
              __fadd_rn(__fadd_rn(__fadd_rn(t_sum, v.x), v.y), v.z), v.w);
        }
        r += step_r;
        c4 += step_c;
        if (c4 >= d4) {
          c4 -= d4;
          ++r;
        }
      }
#pragma unroll
      for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
        t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
        if (unrotated_sum) {
          t_sum =
              __fadd_rn(t_sum, __shfl_down_sync(kFullWarpMask, t_sum, offset));
        }
      }
      if (lane == 0) {
        warp_min[warp] = t_min;
        warp_max[warp] = t_max;
        if (unrotated_sum) warp_sum[warp] = t_sum;
      }
    }
    __syncthreads();
    if (unrotated_sum && tid == 0) {
      float total_sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kReduceWarps; ++w) {
        total_sum = __fadd_rn(total_sum, warp_sum[w]);
      }
      args.unrotated.row_sum[row] = total_sum;
    }
    float x_min = 0.0f;
    float x_max = 0.0f;
#pragma unroll
    for (int w = 0; w < kReduceWarps; ++w) {
      x_min = fminf(x_min, warp_min[w]);
      x_max = fmaxf(x_max, warp_max[w]);
    }
    const float x_range = __fsub_rn(x_max, x_min);
    const float x_scale = __fdiv_rn(x_range, 255.0f);
    const float x_inv = __fdiv_rn(255.0f, fmaxf(x_range, 1e-30f));
    const float x_zp =
        ClampInt8(RoundHalfToEven(fmaf(-x_min, x_inv, -128.0f)));
    if (tid == 0) {
      args.unrotated.row_scale[row] = x_scale;
      args.unrotated.row_offset[row] = static_cast<int32_t>(x_zp);
    }
    uint32_t* x_codes_row = CodesRowBase(args.unrotated.codes, row, input_size);
    int r = tid / d4;
    int c4 = tid - r * d4;
    for (int idx4 = tid; idx4 < total4; idx4 += kBlockThreads) {
      const float4 v = buf_a4[SmemIdx4<kSwizzle>(r, c4, stride4)];
      x_codes_row[CodesQuadIndex(idx4)] = PackInt8x4(
          QuantizeCode(v.x, x_inv, x_zp), QuantizeCode(v.y, x_inv, x_zp),
          QuantizeCode(v.z, x_inv, x_zp), QuantizeCode(v.w, x_inv, x_zp));
      r += step_r4;
      c4 += step_c4;
      if (c4 >= d4) {
        c4 -= d4;
        ++r;
      }
    }
    // The shared reductions are next written past stage d's barrier, which
    // no thread reaches before it has read them here.
  }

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
  const bool need_sum = (args.rotated.row_sum != nullptr);

  // Step 4: CTA reduction for rmin/rmax (and exact 256-thread row_sum when
  // row_sum != nullptr), as RotatedLinearPrologueFastKernel's.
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
      args.rotated.row_sum[row] = total_sum;
    }
#pragma unroll
    for (int w = 0; w < kReduceWarps; ++w) {
      rmin = fminf(rmin, warp_min[w]);
      rmax = fmaxf(rmax, warp_max[w]);
    }
  } else {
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

  // Step 5: the row's codes q = clamp(round(v * inv + zp)), four to a word
  // where the GEMM's blocks read them, and the zero point as the row's
  // offset.
  const float range = rmax - rmin;
  const float scale = __fdiv_rn(range, 255.0f);
  const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
  const float zp = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
  if (tid == 0) {
    args.rotated.row_scale[row] = scale;
    args.rotated.row_offset[row] = static_cast<int32_t>(zp);
  }
  uint32_t* codes_row = CodesRowBase(args.rotated.codes, row, input_size);
  float4* rotated_row = args.rotated_fp32 == nullptr
                            ? nullptr
                            : args.rotated_fp32 + row_offset4;
  int r = tid / d4;
  int c4 = tid - r * d4;
  for (int idx4 = tid; idx4 < total4; idx4 += kBlockThreads) {
    const float4 v = final_buf4[SmemIdx4<kSwizzle>(r, c4, stride4)];
    codes_row[CodesQuadIndex(idx4)] =
        PackInt8x4(QuantizeCode(v.x, inv, zp), QuantizeCode(v.y, inv, zp),
                   QuantizeCode(v.z, inv, zp), QuantizeCode(v.w, inv, zp));
    if (rotated_row != nullptr) {
      rotated_row[idx4] = v;
    }
    r += step_r4;
    c4 += step_c4;
    if (c4 >= d4) {
      c4 -= d4;
      ++r;
    }
  }
}

// Opts in to extended dynamic shared memory once per (kernel slot, device)
// when needed, using relaxed capture mode so first-time launch during CUDA
// graph capture remains capture-safe (matching subbyte_gemm.cu).
constexpr int kMaxKernelSlots = 40;

std::atomic<int32_t> rotation_forced_tiles{0};

// Column-tiled vectorized rotation kernel: grid = (rows, tiles).
// Each CTA loads the full BF16 input row into buf_x4, runs stage d for its
// column tile [c4_begin, c4_end), runs stage m (when kTwoStage) over those
// exact columns, writes FP32 or BF16 directly to global `output`, and (when
// !kOutBf16 && tile_ranges != nullptr) writes its tile's (min, max) pair.
// Its statements are those of RotationTileFastBody, included here rather than
// called (see rotated_linear_rotation.cuh).
template <bool kSwizzle, bool kTwoStage, bool kOutBf16, int kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads)
    RotatedLinearRotationTiledFastKernel(
        const uint2* __restrict__ x, const float4* __restrict__ rot_d4,
        const float4* __restrict__ rot_m4, void* __restrict__ output,
        float* __restrict__ tile_ranges, int32_t input_size, int32_t d,
        int32_t x_stride4, int32_t tile_stride4, int32_t rd_stride4,
        int32_t rm_stride4) {
  constexpr int kBlockWarps = kBlockThreads / kWarpSize;
  extern __shared__ float4 smem4[];
  __shared__ float warp_min[kOutBf16 ? 1 : kBlockWarps];
  __shared__ float warp_max[kOutBf16 ? 1 : kBlockWarps];
  const int tid = static_cast<int>(threadIdx.x);
  const size_t row = static_cast<size_t>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int tiles = static_cast<int>(gridDim.y);
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
}

// General scalar column-tiled rotation kernel handling non-multiple-of-4 d or
// m and unaligned pointers with exact ascending fmaf order.
template <int kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads)
    RotatedLinearRotationTiledGeneralKernel(
        const uint16_t* __restrict__ x, const float* __restrict__ rot_d,
        const float* __restrict__ rot_m, void* __restrict__ output,
        float* __restrict__ tile_ranges, int32_t input_size, int32_t d,
        int32_t x_stride, int32_t tile_stride, int32_t two_stage,
        int32_t out_bf16) {
  constexpr int kBlockWarps = kBlockThreads / kWarpSize;
  extern __shared__ float smem[];
  __shared__ float warp_min[kBlockWarps];
  __shared__ float warp_max[kBlockWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int m = input_size / d;
  const size_t row = static_cast<size_t>(blockIdx.x);
  const int tile = static_cast<int>(blockIdx.y);
  const int tiles = static_cast<int>(gridDim.y);
  int col_begin = 0;
  int col_end = 0;
  if ((d & 3) == 0) {
    const int d4 = d >> 2;
    col_begin = ((tile * d4) / tiles) << 2;
    col_end = (((tile + 1) * d4) / tiles) << 2;
  } else {
    col_begin = (tile * d) / tiles;
    col_end = ((tile + 1) * d) / tiles;
  }
  const int tile_w = col_end - col_begin;
  const size_t row_offset = row * static_cast<size_t>(input_size);

  float* buf_x = smem;
  float* buf_y = smem + static_cast<size_t>(m) * x_stride;

  const uint16_t* x_row = x + row_offset;
  for (int k = tid; k < input_size; k += kBlockThreads) {
    const int r = k / d;
    const int c = k - r * d;
    buf_x[r * x_stride + c] = Bf16BitsToFloat(__ldg(x_row + k));
  }
  __syncthreads();

  float t_min = 0.0f;
  float t_max = 0.0f;
  const int total_elems = m * tile_w;
  const bool emit_bf16 = (out_bf16 != 0);

  for (int idx = tid; idx < total_elems; idx += kBlockThreads) {
    const int b = idx / tile_w;
    const int lc = idx - b * tile_w;
    const int o = col_begin + lc;
    const float* block_ptr = buf_x + b * x_stride;
    const float* rot_row = rot_d + o * d;
    float acc = 0.0f;
    for (int i = 0; i < d; ++i) {
      acc = fmaf(block_ptr[i], __ldg(rot_row + i), acc);
    }
    if (two_stage != 0) {
      buf_y[b * tile_stride + lc] = acc;
    } else {
      const size_t out_idx = row_offset + static_cast<size_t>(b) * d + o;
      StoreRotatedScalar(output, out_idx, acc, emit_bf16);
      if (!emit_bf16) {
        t_min = fminf(t_min, acc);
        t_max = fmaxf(t_max, acc);
      }
    }
  }

  if (two_stage != 0) {
    __syncthreads();
    for (int idx = tid; idx < total_elems; idx += kBlockThreads) {
      const int p = idx / tile_w;
      const int lc = idx - p * tile_w;
      const int j = col_begin + lc;
      const float* rot_row = rot_m + p * m;
      float acc = 0.0f;
      for (int k = 0; k < m; ++k) {
        acc = fmaf(__ldg(rot_row + k), buf_y[k * tile_stride + lc], acc);
      }
      const size_t out_idx = row_offset + static_cast<size_t>(p) * d + j;
      StoreRotatedScalar(output, out_idx, acc, emit_bf16);
      if (!emit_bf16) {
        t_min = fminf(t_min, acc);
        t_max = fmaxf(t_max, acc);
      }
    }
  }

  if (!emit_bf16 && tile_ranges != nullptr) {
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
    const int padded_tiles =
        (tiles + kLiteRtNvidiaRotatedLinearTileRangePad - 1) &
        ~(kLiteRtNvidiaRotatedLinearTileRangePad - 1);
    if (tid == 0) {
      float rmin = 0.0f;
      float rmax = 0.0f;
#pragma unroll
      for (int w = 0; w < kBlockWarps; ++w) {
        rmin = fminf(rmin, warp_min[w]);
        rmax = fmaxf(rmax, warp_max[w]);
      }
      const size_t range_idx =
          (row * static_cast<size_t>(padded_tiles) +
           static_cast<size_t>(tile)) *
          2;
      tile_ranges[range_idx + 0] = rmin;
      tile_ranges[range_idx + 1] = rmax;
    }
    if (tile == 0) {
      const int pad_count = padded_tiles - tiles;
      if (tid < pad_count) {
        const size_t pad_idx =
            (row * static_cast<size_t>(padded_tiles) +
             static_cast<size_t>(tiles + tid)) *
            2;
        tile_ranges[pad_idx + 0] = 0.0f;
        tile_ranges[pad_idx + 1] = 0.0f;
      }
    }
  }
}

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

namespace litert::nvidia::rotated_linear_prologue {
namespace {

// The codes kernels' slots of EnsureDynamicSharedMemory: six without an
// unrotated key, six with.
constexpr int kCodesFirstSlot = 23;
constexpr int kCodesShapes = 6;

// Launches a codes kernel, or returns cudaErrorNotSupported having launched
// nothing when its shared memory cannot be had.
template <bool kSwizzle, bool kTwoStage, int kBlockThreads, bool kUnrotated>
cudaError_t LaunchCodesFp32(int shape_index, unsigned grid_x,
                            size_t smem_bytes, const CodesKernelArgs& args,
                            cudaStream_t stream) {
  if (EnsureDynamicSharedMemory(
          kCodesFirstSlot + (kUnrotated ? kCodesShapes : 0) + shape_index,
          reinterpret_cast<const void*>(
              RotatedLinearPrologueCodesKernel<kSwizzle, kTwoStage,
                                               kBlockThreads, kUnrotated>),
          smem_bytes) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return cudaErrorNotSupported;
  }
  RotatedLinearPrologueCodesKernel<kSwizzle, kTwoStage, kBlockThreads,
                                   kUnrotated>
      <<<grid_x, kBlockThreads, smem_bytes, stream>>>(args);
  return cudaPeekAtLastError();
}

// The codes kernel of a shape, with or without an unrotated key: the block
// sizes of LiteRtNvidiaLaunchRotatedLinearPrologue's fast path.
template <bool kUnrotated>
cudaError_t LaunchCodesFp32Shape(bool swizzle, bool two_stage,
                                 int32_t input_size, unsigned grid_x,
                                 size_t smem_bytes,
                                 const CodesKernelArgs& args,
                                 cudaStream_t stream) {
  if (swizzle && input_size > 4096) {
    return two_stage ? LaunchCodesFp32<true, true, 512, kUnrotated>(
                           0, grid_x, smem_bytes, args, stream)
                     : LaunchCodesFp32<true, false, 512, kUnrotated>(
                           1, grid_x, smem_bytes, args, stream);
  }
  if (swizzle) {
    return two_stage ? LaunchCodesFp32<true, true, 256, kUnrotated>(
                           2, grid_x, smem_bytes, args, stream)
                     : LaunchCodesFp32<true, false, 256, kUnrotated>(
                           3, grid_x, smem_bytes, args, stream);
  }
  return two_stage ? LaunchCodesFp32<false, true, 256, kUnrotated>(
                         4, grid_x, smem_bytes, args, stream)
                   : LaunchCodesFp32<false, false, 256, kUnrotated>(
                         5, grid_x, smem_bytes, args, stream);
}

bool CodesOutputValid(const LiteRtNvidiaRotatedLinearCodesOutput* output) {
  return output != nullptr && output->codes != nullptr &&
         output->row_offset != nullptr && output->row_scale != nullptr;
}

}  // namespace
}  // namespace litert::nvidia::rotated_linear_prologue

extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearPrologueCodes(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape, const void* x,
    const float* rot_d, const float* rot_m,
    const LiteRtNvidiaRotatedLinearCodesOutput* rotated,
    const LiteRtNvidiaRotatedLinearCodesOutput* unrotated, int32_t math,
    cudaStream_t stream) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (!LiteRtNvidiaRotatedLinearPrologueSupports(shape) || x == nullptr ||
      !CodesOutputValid(rotated) || (shape->d > 0 && rot_d == nullptr) ||
      (shape->two_stage != 0 && rot_m == nullptr) ||
      (unrotated != nullptr &&
       (!CodesOutputValid(unrotated) || unrotated->rotated_fp32 != nullptr)) ||
      (math != kLiteRtNvidiaRotatedLinearCodesMathAuto &&
       math != kLiteRtNvidiaRotatedLinearCodesMathFp32)) {
    return cudaErrorInvalidValue;
  }
  // What the kernel takes: RotatedLinearPrologueFastKernel's shapes and
  // operands, whole tiles of the GEMM's layout, and word stores of the codes.
  const int32_t d = shape->d;
  if (d == 0 || shape->quant != kLiteRtNvidiaRotatedLinearQuantMain ||
      shape->rows % kLiteRtNvidiaRotatedLinearCodesTileRows != 0 ||
      shape->input_size % kLiteRtNvidiaRotatedLinearCodesChunk != 0) {
    return cudaErrorNotSupported;
  }
  const int32_t m = shape->input_size / d;
  if ((d & 3) != 0 || (shape->two_stage != 0 && (m & 3) != 0) ||
      !IsAligned(x, alignof(uint2)) || !IsAligned(rot_d, alignof(float4)) ||
      (shape->two_stage != 0 && !IsAligned(rot_m, alignof(float4))) ||
      !IsAligned(rotated->codes, alignof(uint32_t)) ||
      !IsAligned(rotated->rotated_fp32, alignof(float4)) ||
      (unrotated != nullptr &&
       !IsAligned(unrotated->codes, alignof(uint32_t)))) {
    return cudaErrorNotSupported;
  }
  const int32_t d4 = d >> 2;
  const bool swizzle = (d & 31) == 0;
  const int32_t stride4 = swizzle ? d4 : ((d4 & 1) == 0 ? (d4 + 1) : d4);
  const size_t smem_bytes = 2 * static_cast<size_t>(m) *
                            static_cast<size_t>(stride4) * sizeof(float4);
  if (smem_bytes > kMaxDynamicSmem) {
    return cudaErrorNotSupported;
  }
  CodesKernelArgs args = {};
  args.x = static_cast<const uint2*>(x);
  args.rot_d4 = reinterpret_cast<const float4*>(rot_d);
  args.rot_m4 = reinterpret_cast<const float4*>(rot_m);
  args.rotated.codes = reinterpret_cast<uint32_t*>(rotated->codes);
  args.rotated.row_offset = rotated->row_offset;
  args.rotated.row_scale = rotated->row_scale;
  args.rotated.row_sum = rotated->row_sum;
  if (unrotated != nullptr) {
    args.unrotated.codes = reinterpret_cast<uint32_t*>(unrotated->codes);
    args.unrotated.row_offset = unrotated->row_offset;
    args.unrotated.row_scale = unrotated->row_scale;
    args.unrotated.row_sum = unrotated->row_sum;
  }
  args.rotated_fp32 = reinterpret_cast<float4*>(rotated->rotated_fp32);
  args.input_size = shape->input_size;
  args.d = d;
  args.stride4 = stride4;
  const unsigned grid_x = static_cast<unsigned>(shape->rows);
  const bool two_stage = shape->two_stage != 0;
  return unrotated != nullptr
             ? LaunchCodesFp32Shape<true>(swizzle, two_stage,
                                          shape->input_size, grid_x,
                                          smem_bytes, args, stream)
             : LaunchCodesFp32Shape<false>(swizzle, two_stage,
                                           shape->input_size, grid_x,
                                           smem_bytes, args, stream);
}

extern "C" bool LiteRtNvidiaRotatedLinearRotationSupports(
    const LiteRtNvidiaRotatedLinearRotationShape* shape) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (shape == nullptr || shape->rows < 1 || shape->input_size < 1 ||
      shape->input_size > kMaxInputSize || shape->d < 1 ||
      shape->d > kMaxFactor || shape->input_size % shape->d != 0 ||
      (shape->two_stage != 0 && shape->two_stage != 1) ||
      (shape->out_format != kLiteRtNvidiaRotatedLinearRotationOutFp32 &&
       shape->out_format != kLiteRtNvidiaRotatedLinearRotationOutBf16)) {
    return false;
  }
  const int32_t m = shape->input_size / shape->d;
  if (shape->two_stage != 0 && m > kMaxFactor) {
    return false;
  }
  return true;
}

extern "C" int32_t LiteRtNvidiaRotatedLinearRotationTiles(
    const LiteRtNvidiaRotatedLinearRotationShape* shape) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (!LiteRtNvidiaRotatedLinearRotationSupports(shape)) {
    return 0;
  }
  const int32_t forced =
      rotation_forced_tiles.load(std::memory_order_relaxed);
  if (forced > 0) {
    const int32_t max_tiles = (shape->d & 3) == 0 ? (shape->d / 4) : shape->d;
    return forced < max_tiles ? forced : max_tiles;
  }
  if (shape->rows > 8) {
    return 1;
  }
  const int32_t m = shape->input_size / shape->d;
  const int32_t max_auto_tiles = shape->d >= 4 ? (shape->d / 4) : 1;
  const int64_t work =
      static_cast<int64_t>(shape->input_size) * (shape->d + m);
  const int64_t raw = (work + 19999) / 20000;
  if (raw <= 1) return 1;
  if (raw >= max_auto_tiles) return max_auto_tiles;
  return static_cast<int32_t>(raw);
}

extern "C" void LiteRtNvidiaSetRotatedLinearRotationTilesForTest(
    int32_t forced_tiles) {
  litert::nvidia::rotated_linear_prologue::rotation_forced_tiles.store(
      forced_tiles, std::memory_order_relaxed);
}

namespace litert::nvidia::rotated_linear_prologue {
namespace {

template <bool kSwizzle, bool kTwoStage, bool kOutBf16, int kBlockThreads>
cudaError_t LaunchTiledFast(int slot, dim3 grid, size_t smem_bytes,
                            const uint2* x2, const float4* rd4,
                            const float4* rm4, void* output, float* tile_ranges,
                            int32_t input_size, int32_t d, int32_t x_stride4,
                            int32_t tile_stride4, int32_t rd_stride4,
                            int32_t rm_stride4, cudaStream_t stream) {
  const cudaError_t s = EnsureDynamicSharedMemory(
      slot,
      reinterpret_cast<const void*>(
          RotatedLinearRotationTiledFastKernel<kSwizzle, kTwoStage, kOutBf16,
                                               kBlockThreads>),
      smem_bytes);
  if (s != cudaSuccess) return s;
  RotatedLinearRotationTiledFastKernel<kSwizzle, kTwoStage, kOutBf16,
                                       kBlockThreads>
      <<<grid, kBlockThreads, smem_bytes, stream>>>(
          x2, rd4, rm4, output, tile_ranges, input_size, d, x_stride4,
          tile_stride4, rd_stride4, rm_stride4);
  return cudaPeekAtLastError();
}

}  // namespace
}  // namespace litert::nvidia::rotated_linear_prologue

extern "C" bool LiteRtNvidiaPlanRotatedLinearRotation(
    const LiteRtNvidiaRotatedLinearRotationShape* shape, const void* x,
    const float* rot_d, const float* rot_m, const void* output, int32_t tiles,
    size_t smem_budget, LiteRtNvidiaRotatedLinearRotationPlan* plan) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (plan == nullptr || !LiteRtNvidiaRotatedLinearRotationSupports(shape) ||
      x == nullptr || rot_d == nullptr || output == nullptr ||
      (shape->two_stage != 0 && rot_m == nullptr)) {
    return false;
  }
  const int32_t d = shape->d;
  const int32_t m = shape->input_size / d;
  const int32_t max_tiles = (d & 3) == 0 ? (d >> 2) : d;
  if (tiles < 1 || tiles > max_tiles) {
    return false;
  }
  const bool out_bf16 =
      shape->out_format == kLiteRtNvidiaRotatedLinearRotationOutBf16;
  const bool fast_eligible =
      (d & 3) == 0 && (shape->two_stage == 0 || (m & 3) == 0) &&
      IsAligned(x, alignof(uint2)) && IsAligned(rot_d, alignof(float4)) &&
      (shape->two_stage == 0 || IsAligned(rot_m, alignof(float4))) &&
      IsAligned(output, out_bf16 ? alignof(uint2) : alignof(float4));
  if (!fast_eligible) {
    return false;
  }
  if (smem_budget > kMaxDynamicSmem) {
    smem_budget = kMaxDynamicSmem;
  }
  const int32_t d4 = d >> 2;
  const int32_t max_tile_d4 = (d4 + tiles - 1) / tiles;
  const bool swizzle = (d & 31) == 0;
  int32_t x_stride4 = swizzle ? d4 : ((d4 & 1) == 0 ? (d4 + 1) : d4);
  int32_t tile_stride4 =
      shape->two_stage != 0
          ? ((max_tile_d4 & 1) == 0 ? (max_tile_d4 + 1) : max_tile_d4)
          : 0;
  size_t smem_bytes = static_cast<size_t>(m) *
                      static_cast<size_t>(x_stride4 + tile_stride4) *
                      sizeof(float4);
  if (smem_bytes > smem_budget) {
    x_stride4 = d4;
    tile_stride4 = shape->two_stage != 0 ? max_tile_d4 : 0;
    smem_bytes = static_cast<size_t>(m) *
                 static_cast<size_t>(x_stride4 + tile_stride4) *
                 sizeof(float4);
  }
  if (smem_bytes > smem_budget) {
    return false;
  }
  // Stage this tile's rot_d rows and rot_m into shared memory alongside x
  // when they fit inside the budget (preferring odd float4 strides to avoid
  // bank conflicts).
  const int32_t max_tile_w = max_tile_d4 << 2;
  const int32_t m4 = m >> 2;
  const int32_t pad_rd = (d4 & 1) == 0 ? (d4 + 1) : d4;
  const int32_t pad_rm = (m4 & 1) == 0 ? (m4 + 1) : m4;
  int32_t rd_stride4 = 0;
  int32_t rm_stride4 = 0;
  const size_t base_bytes = smem_bytes;
  auto try_stage = [&](int32_t try_rd, int32_t try_rm) -> bool {
    const size_t extra =
        (static_cast<size_t>(max_tile_w) * static_cast<size_t>(try_rd) +
         (shape->two_stage != 0
              ? static_cast<size_t>(m) * static_cast<size_t>(try_rm)
              : 0u)) *
        sizeof(float4);
    if (base_bytes + extra <= smem_budget) {
      rd_stride4 = try_rd;
      rm_stride4 = shape->two_stage != 0 ? try_rm : 0;
      smem_bytes = base_bytes + extra;
      return true;
    }
    return false;
  };
  if (shape->two_stage != 0) {
    if (!try_stage(pad_rd, pad_rm) && !try_stage(d4, m4) &&
        !try_stage(pad_rd, 0)) {
      try_stage(d4, 0);
    }
  } else {
    if (!try_stage(pad_rd, 0)) {
      try_stage(d4, 0);
    }
  }
  plan->swizzle = swizzle ? 1 : 0;
  plan->small_cta =
      static_cast<int64_t>(m) * (max_tile_d4 << 2) <= 256 ? 1 : 0;
  plan->x_stride4 = x_stride4;
  plan->tile_stride4 = tile_stride4;
  plan->rd_stride4 = rd_stride4;
  plan->rm_stride4 = rm_stride4;
  plan->smem_bytes = smem_bytes;
  return true;
}

extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearRotation(
    const LiteRtNvidiaRotatedLinearRotationShape* shape, const void* x,
    const float* rot_d, const float* rot_m, void* output, float* tile_ranges,
    int32_t tiles, cudaStream_t stream) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (!LiteRtNvidiaRotatedLinearRotationSupports(shape) || x == nullptr ||
      rot_d == nullptr || output == nullptr || output == x ||
      (shape->two_stage != 0 && rot_m == nullptr) ||
      (shape->out_format == kLiteRtNvidiaRotatedLinearRotationOutBf16 &&
       tile_ranges != nullptr)) {
    return cudaErrorInvalidValue;
  }
  const int32_t d = shape->d;
  const int32_t m = shape->input_size / d;
  const int32_t max_tiles = (d & 3) == 0 ? (d >> 2) : d;
  const int32_t resolved_tiles =
      tiles == 0 ? LiteRtNvidiaRotatedLinearRotationTiles(shape) : tiles;
  if (resolved_tiles < 1 || resolved_tiles > max_tiles) {
    return cudaErrorInvalidValue;
  }
  tiles = resolved_tiles;
  const dim3 grid(static_cast<unsigned>(shape->rows),
                  static_cast<unsigned>(tiles));
  const bool out_bf16 =
      shape->out_format == kLiteRtNvidiaRotatedLinearRotationOutBf16;

  // Fast vectorized path when d, m (if two_stage) are multiples of 4 and
  // operands satisfy vector alignment.
  LiteRtNvidiaRotatedLinearRotationPlan plan = {};
  if (LiteRtNvidiaPlanRotatedLinearRotation(shape, x, rot_d, rot_m, output,
                                            tiles, kMaxDynamicSmem, &plan)) {
    const auto* x2 = static_cast<const uint2*>(x);
    const auto* rd4 = reinterpret_cast<const float4*>(rot_d);
    const auto* rm4 = reinterpret_cast<const float4*>(rot_m);
    const int variant =
        (plan.swizzle != 0 ? 8 : 0) | (shape->two_stage != 0 ? 4 : 0) |
        (out_bf16 ? 2 : 0) | (plan.small_cta != 0 ? 1 : 0);
    const int slot = 5 + variant;
    switch (variant) {
#define LITERT_ROT_FAST_CASE(SW, TS, BF, TH, IDX)                           \
  case IDX:                                                                 \
    return LaunchTiledFast<SW, TS, BF, TH>(                                 \
        slot, grid, plan.smem_bytes, x2, rd4, rm4, output, tile_ranges,     \
        shape->input_size, d, plan.x_stride4, plan.tile_stride4,            \
        plan.rd_stride4, plan.rm_stride4, stream);
      LITERT_ROT_FAST_CASE(false, false, false, 256, 0)
      LITERT_ROT_FAST_CASE(false, false, false, 128, 1)
      LITERT_ROT_FAST_CASE(false, false, true, 256, 2)
      LITERT_ROT_FAST_CASE(false, false, true, 128, 3)
      LITERT_ROT_FAST_CASE(false, true, false, 256, 4)
      LITERT_ROT_FAST_CASE(false, true, false, 128, 5)
      LITERT_ROT_FAST_CASE(false, true, true, 256, 6)
      LITERT_ROT_FAST_CASE(false, true, true, 128, 7)
      LITERT_ROT_FAST_CASE(true, false, false, 256, 8)
      LITERT_ROT_FAST_CASE(true, false, false, 128, 9)
      LITERT_ROT_FAST_CASE(true, false, true, 256, 10)
      LITERT_ROT_FAST_CASE(true, false, true, 128, 11)
      LITERT_ROT_FAST_CASE(true, true, false, 256, 12)
      LITERT_ROT_FAST_CASE(true, true, false, 128, 13)
      LITERT_ROT_FAST_CASE(true, true, true, 256, 14)
      LITERT_ROT_FAST_CASE(true, true, true, 128, 15)
#undef LITERT_ROT_FAST_CASE
    }
  }

  // General scalar column-tiled fallback.
  const int32_t max_tile_w =
      (d & 3) == 0 ? (((d >> 2) + tiles - 1) / tiles) << 2
                   : (d + tiles - 1) / tiles;
  int32_t x_stride = (d & 1) == 0 ? (d + 1) : d;
  int32_t tile_stride =
      shape->two_stage != 0
          ? ((max_tile_w & 1) == 0 ? (max_tile_w + 1) : max_tile_w)
          : 0;
  size_t smem_bytes = static_cast<size_t>(m) *
                      static_cast<size_t>(x_stride + tile_stride) *
                      sizeof(float);
  if (smem_bytes > kMaxDynamicSmem) {
    x_stride = d;
    tile_stride = shape->two_stage != 0 ? max_tile_w : 0;
    smem_bytes = static_cast<size_t>(m) *
                 static_cast<size_t>(x_stride + tile_stride) * sizeof(float);
  }
  const bool small_cta = static_cast<int64_t>(m) * max_tile_w <= 256;
  if (small_cta) {
    const cudaError_t s = EnsureDynamicSharedMemory(
        /*slot=*/21,
        reinterpret_cast<const void*>(
            RotatedLinearRotationTiledGeneralKernel<128>),
        smem_bytes);
    if (s != cudaSuccess) return s;
    RotatedLinearRotationTiledGeneralKernel<128>
        <<<grid, 128, smem_bytes, stream>>>(
            static_cast<const uint16_t*>(x), rot_d, rot_m, output, tile_ranges,
            shape->input_size, d, x_stride, tile_stride, shape->two_stage,
            out_bf16 ? 1 : 0);
  } else {
    const cudaError_t s = EnsureDynamicSharedMemory(
        /*slot=*/22,
        reinterpret_cast<const void*>(
            RotatedLinearRotationTiledGeneralKernel<256>),
        smem_bytes);
    if (s != cudaSuccess) return s;
    RotatedLinearRotationTiledGeneralKernel<256>
        <<<grid, 256, smem_bytes, stream>>>(
            static_cast<const uint16_t*>(x), rot_d, rot_m, output, tile_ranges,
            shape->input_size, d, x_stride, tile_stride, shape->two_stage,
            out_bf16 ? 1 : 0);
  }
  return cudaPeekAtLastError();
}
