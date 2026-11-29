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

#ifndef THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_CUH_
#define THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_CUH_

// Device code shared by the LUT-coded weight kernels (lut_linear.cu and
// lut_moe.cu): the tables in shared memory, a weight row's codes decoded to
// floats chunk by chunk, and the activation and output conversions.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "litert/vendors/nvidia/trtllm/lut_linear.h"

namespace litert::nvidia::lut {

constexpr int kWarpSize = 32;
constexpr int kChunk = 32;  // input dims a GEMV thread decodes at once

// The tables as a kernel parameter (copied into shared memory by the CTA).
struct LutParams {
  float code[256];
  float scale[256];
};

template <int Bits>
__device__ __forceinline__ void LoadTables(const LutParams& tables,
                                           bool has_scales, float* code_lut,
                                           float* scale_lut) {
  constexpr int kCodes = Bits == 4 ? 16 : 256;
  for (int i = threadIdx.x; i < kCodes; i += blockDim.x) {
    code_lut[i] = tables.code[i];
  }
  if (has_scales) {
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
      scale_lut[i] = tables.scale[i];
    }
  }
}

// Eight consecutive values of an FP32 or BF16 row starting at `offset`
// elements (a multiple of 8).
__device__ __forceinline__ void LoadEight(const void* base, int type,
                                          size_t offset, float x[8]) {
  if (type == kLiteRtNvidiaLutFloat32) {
    const float4* p =
        reinterpret_cast<const float4*>(static_cast<const float*>(base) +
                                        offset);
    const float4 a = __ldg(p);
    const float4 b = __ldg(p + 1);
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
    x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
  } else {
    const uint4 bits = __ldg(reinterpret_cast<const uint4*>(
        static_cast<const __nv_bfloat16*>(base) + offset));
    const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 pair;
      *reinterpret_cast<uint32_t*>(&pair) = words[i];
      const float2 f = __bfloat1622float2(pair);
      x[2 * i] = f.x;
      x[2 * i + 1] = f.y;
    }
  }
}

__device__ __forceinline__ void LoadChunk(const void* base, int type,
                                          size_t offset, float x[kChunk]) {
#pragma unroll
  for (int j = 0; j < kChunk; j += 8) LoadEight(base, type, offset + j, x + j);
}

// The scale of the block that holds input dim k of row n (1 without block
// scales).
__device__ __forceinline__ float BlockScale(const LiteRtNvidiaLutWeights& w,
                                            int scale_row, int n, int k,
                                            const float* scale_lut) {
  if (w.block == 0) return 1.0f;
  const uint8_t code =
      __ldg(w.scales + static_cast<size_t>(n) * scale_row + k / w.block);
  return scale_lut[code];
}

// Input dims [16 j0, 16 j0 + 16) of row n decoded: code_lut[c] * scale.
template <int Bits>
__device__ __forceinline__ void DecodeSixteen(const LiteRtNvidiaLutWeights& w,
                                              size_t code_row, int scale_row,
                                              int n, int k, const float* code_lut,
                                              const float* scale_lut,
                                              float out[16]) {
  const float scale = BlockScale(w, scale_row, n, k, scale_lut);
  const uint8_t* row = w.codes + static_cast<size_t>(n) * code_row;
  if constexpr (Bits == 4) {
    const uint2 bits = __ldg(reinterpret_cast<const uint2*>(row + k / 2));
    const uint32_t words[2] = {bits.x, bits.y};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        out[8 * q + j] = code_lut[(words[q] >> (4 * j)) & 0xfu] * scale;
      }
    }
  } else {
    const uint4 bits = __ldg(reinterpret_cast<const uint4*>(row + k));
    const uint32_t words[4] = {bits.x, bits.y, bits.z, bits.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        out[4 * q + j] = code_lut[(words[q] >> (8 * j)) & 0xffu] * scale;
      }
    }
  }
}

// Chunk c (input dims [32 c, 32 c + 32)) of row n decoded.
template <int Bits>
__device__ __forceinline__ void DecodeChunk(const LiteRtNvidiaLutWeights& w,
                                            size_t code_row, int scale_row,
                                            int n, int c, const float* code_lut,
                                            const float* scale_lut,
                                            float out[kChunk]) {
  DecodeSixteen<Bits>(w, code_row, scale_row, n, c * kChunk, code_lut,
                      scale_lut, out);
  DecodeSixteen<Bits>(w, code_row, scale_row, n, c * kChunk + 16, code_lut,
                      scale_lut, out + 16);
}

__device__ __forceinline__ float Activate(float v, int fn) {
  if (fn == kLiteRtNvidiaLutActivationRelu) return fmaxf(v, 0.0f);
  if (fn == kLiteRtNvidiaLutActivationReluSquare) {
    const float r = fmaxf(v, 0.0f);
    return r * r;
  }
  return v;
}

__device__ __forceinline__ void StoreOutput(void* base, int type, size_t index,
                                            float v) {
  if (type == kLiteRtNvidiaLutFloat32) {
    static_cast<float*>(base)[index] = v;
  } else {
    static_cast<__nv_bfloat16*>(base)[index] = __float2bfloat16_rn(v);
  }
}

}  // namespace litert::nvidia::lut

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_CUH_
