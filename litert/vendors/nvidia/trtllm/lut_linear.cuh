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

__device__ __forceinline__ float Activate(float v, int fn, float limit) {
  if (fn == kLiteRtNvidiaLutActivationRelu) return fmaxf(v, 0.0f);
  if (fn == kLiteRtNvidiaLutActivationReluSquare) {
    if (limit > 0.0f) {
      // Round the division identically on both paths. tanhf(20) is exactly 1.
      const float x = fminf(20.0f, fmaxf(-20.0f, __fdiv_rn(v, limit)));
      v = limit * tanhf(x);
    }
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

// --- GEMM tiles on the tensor cores -----------------------------------------
//
// A CTA multiplies kBm activation rows by kBn weight rows, kBk input dims at
// a time: the activations (FP32 split into BF16 high and low parts, or BF16)
// and the weights, converted from their codes to exact BF16 values, are
// staged in shared memory, and 8 warps (2 x 4) each multiply a 32 x 32 block
// of the output with mma.sync m16n8k16 (A = activations row-major, B =
// weights, whose row-major [n][k] is B's column-major K x N).
constexpr int kBm = 64;
constexpr int kBn = 128;
constexpr int kBk = 32;
constexpr int kGemmThreads = 256;
constexpr int kPad = 8;  // BF16 elements of padding per shared row
constexpr int kRowStride = kBk + kPad;

__device__ __forceinline__ void Mma(float d[4], const uint32_t a[4],
                                    const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// A CTA's tile: acc (zeroed by the caller) += its kBm activation rows times
// the weight rows [n0, n0 + kBn) of `w`. Thread x stages tile row x / 4,
// whose activations start `stage_row_offset` elements into `activation`
// (negative: a row past the tile's rows, zeros). Thread (g, t) of warp
// (wm, wn) = (warp / 4, warp % 4) ends with acc[mi][ni][2 h + j] = the
// output at tile row wm * 32 + mi * 16 + g + 8 h, column n0 + wn * 32 +
// ni * 8 + 2 t + j. The CTA's tables must be loaded and synchronized; the
// shared buffers are a_hi [kBm * kRowStride], a_lo (the same with kSplit)
// and b_s [kBn * kRowStride].
template <int Bits, bool kSplit>
__device__ __forceinline__ void GemmTile(
    const void* __restrict__ activation, int activation_type,
    const LiteRtNvidiaLutWeights& w, const float* code_lut,
    const float* scale_lut, __nv_bfloat16* a_hi, __nv_bfloat16* a_lo,
    __nv_bfloat16* b_s, int64_t stage_row_offset, int n0, int input_size,
    int output_size, float acc[2][4][4]) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int wm = warp / 4;  // 0..1: rows wm * 32
  const int wn = warp % 4;  // 0..3: cols wn * 32
  const int g = lane / 4;
  const int t = lane % 4;
  const size_t code_row = static_cast<size_t>(input_size) * Bits / 8;
  const int scale_row = w.block != 0 ? input_size / w.block : 0;
  for (int k0 = 0; k0 < input_size; k0 += kBk) {
    // Stage the activations: kBm x kBk, 8 values per thread.
    {
      const int r = threadIdx.x / 4;        // 0..63
      const int kk = (threadIdx.x % 4) * 8;  // 0, 8, 16, 24
      float x[8];
      if (stage_row_offset >= 0) {
        LoadEight(activation, activation_type,
                  static_cast<size_t>(stage_row_offset) + k0 + kk, x);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const __nv_bfloat162 hi = __floats2bfloat162_rn(x[j], x[j + 1]);
        *reinterpret_cast<__nv_bfloat162*>(&a_hi[r * kRowStride + kk + j]) =
            hi;
        if constexpr (kSplit) {
          const float2 back = __bfloat1622float2(hi);
          *reinterpret_cast<__nv_bfloat162*>(&a_lo[r * kRowStride + kk + j]) =
              __floats2bfloat162_rn(x[j] - back.x, x[j + 1] - back.y);
        }
      }
    }
    // Stage the weights: kBn x kBk, 16 values per thread, decoded exactly.
    {
      const int r = threadIdx.x / 2;          // 0..127
      const int kk = (threadIdx.x % 2) * 16;  // 0, 16
      const int n = n0 + r;
      float wv[16];
      if (n < output_size) {
        DecodeSixteen<Bits>(w, code_row, scale_row, n, k0 + kk, code_lut,
                            scale_lut, wv);
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) wv[j] = 0.0f;
      }
#pragma unroll
      for (int j = 0; j < 16; j += 2) {
        *reinterpret_cast<__nv_bfloat162*>(&b_s[r * kRowStride + kk + j]) =
            __floats2bfloat162_rn(wv[j], wv[j + 1]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kBk; ks += 16) {
      uint32_t a_frag[2][4];
      uint32_t a_lo_frag[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int row = wm * 32 + mi * 16 + g;
        const __nv_bfloat16* base = &a_hi[row * kRowStride + ks + 2 * t];
        a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(base);
        a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(base + 8 * kRowStride);
        a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(base + 8);
        a_frag[mi][3] =
            *reinterpret_cast<const uint32_t*>(base + 8 * kRowStride + 8);
        if constexpr (kSplit) {
          const __nv_bfloat16* lo = &a_lo[row * kRowStride + ks + 2 * t];
          a_lo_frag[mi][0] = *reinterpret_cast<const uint32_t*>(lo);
          a_lo_frag[mi][1] =
              *reinterpret_cast<const uint32_t*>(lo + 8 * kRowStride);
          a_lo_frag[mi][2] = *reinterpret_cast<const uint32_t*>(lo + 8);
          a_lo_frag[mi][3] =
              *reinterpret_cast<const uint32_t*>(lo + 8 * kRowStride + 8);
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col = wn * 32 + ni * 8 + g;
        const __nv_bfloat16* base = &b_s[col * kRowStride + ks + 2 * t];
        uint32_t b_frag[2];
        b_frag[0] = *reinterpret_cast<const uint32_t*>(base);
        b_frag[1] = *reinterpret_cast<const uint32_t*>(base + 8);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          Mma(acc[mi][ni], a_frag[mi], b_frag);
          if constexpr (kSplit) Mma(acc[mi][ni], a_lo_frag[mi], b_frag);
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace litert::nvidia::lut

#endif  // THIRD_PARTY_ODML_LITERT_LITERT_VENDORS_NVIDIA_TRTLLM_LUT_LINEAR_CUH_
