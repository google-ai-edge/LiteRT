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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_ROTATION_CUH_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_ROTATION_CUH_

// Device code of the column-tiled Kronecker rotation of odml.rotated_linear:
// one column tile of one row's 1- or 2-stage rotation, shared by the
// standalone rotation launch (rotated_linear_prologue.cu) and by launches
// that run the rotation and its consumer in one grid (int2_gemv.cu).

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

namespace litert::nvidia::rotated_linear_prologue {

constexpr int kWarpSize = 32;
constexpr unsigned kFullWarpMask = 0xffffffffu;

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

__device__ __forceinline__ void StoreRotatedFloat4(void* output, size_t idx4,
                                                   float4 v, bool out_bf16) {
  if (out_bf16) {
    static_cast<uint2*>(output)[idx4] = PackBf16x4(v.x, v.y, v.z, v.w);
  } else {
    static_cast<float4*>(output)[idx4] = v;
  }
}

__device__ __forceinline__ void StoreRotatedScalar(void* output, size_t idx,
                                                   float v, bool out_bf16) {
  if (out_bf16) {
    static_cast<__nv_bfloat16*>(output)[idx] = __float2bfloat16_rn(v);
  } else {
    static_cast<float*>(output)[idx] = v;
  }
}

// One column tile of the vectorized rotation of row `row`: tile `tile` of
// `tiles`, run by all kBlockThreads threads of a CTA.
// The CTA loads the full BF16 input row into buf_x4, runs stage d for its
// column tile [c4_begin, c4_end), runs stage m (when kTwoStage) over those
// exact columns, writes FP32 or BF16 directly to global `output`, and (when
// !kOutBf16 && tile_ranges != nullptr) writes its tile's (min, max) pair.
// `smem4` is the CTA's dynamic shared memory of the launch plan
// (LiteRtNvidiaPlanRotatedLinearRotation); `warp_min` and `warp_max` are
// shared arrays of kBlockThreads / 32 floats (unused when kOutBf16).
// `tid` is the calling thread's threadIdx.x.
// Element values depend on neither `tiles`, kBlockThreads nor the strides.
//
// The statements are in rotated_linear_rotation_tile.inc. The standalone
// rotation kernel includes them as its own body instead of calling this
// function: with the call, ptxas gave 22 of that kernel's 80 instantiations
// other register counts and three of them a stack frame they did not have;
// with the include, all 80 are as they were.
template <bool kSwizzle, bool kTwoStage, bool kOutBf16, int kBlockThreads>
__device__ __forceinline__ void RotationTileFastBody(
    const uint2* __restrict__ x, const float4* __restrict__ rot_d4,
    const float4* __restrict__ rot_m4, void* __restrict__ output,
    float* __restrict__ tile_ranges, int32_t input_size, int32_t d,
    int32_t x_stride4, int32_t tile_stride4, int32_t rd_stride4,
    int32_t rm_stride4, float4* smem4, float* warp_min, float* warp_max,
    int tid, size_t row, int tile, int tiles) {
  constexpr int kBlockWarps = kBlockThreads / kWarpSize;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
}

}  // namespace litert::nvidia::rotated_linear_prologue

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_ROTATED_LINEAR_ROTATION_CUH_
