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

#include "litert/vendors/nvidia/trtllm/lut_linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "litert/vendors/nvidia/trtllm/lut_linear.cuh"

namespace litert::nvidia::lut {
namespace {

// --- GEMV: a few activation rows on the CUDA cores --------------------------
//
// One CTA computes kTileRows output channels of every activation row. A
// thread owns whole chunks of 32 input dims (16 bytes of 4-bit codes, 32 of
// 8-bit ones) and accumulates their products in FP32; the CTA then reduces.
template <int Rows, int Bits, int Threads, int TileRows>
__global__ void __launch_bounds__(Threads)
    GemvKernel(const void* __restrict__ activation, int activation_type,
               LiteRtNvidiaLutWeights w, LutParams tables,
               void* __restrict__ output, int output_type, int input_size,
               int output_size, int activation_fn) {
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float code_lut[Bits == 4 ? 16 : 256];
  __shared__ float scale_lut[256];
  __shared__ float warp_sums[Rows * TileRows * kWarps];
  LoadTables<Bits>(tables, w.block != 0, code_lut, scale_lut);
  __syncthreads();
  const int n0 = blockIdx.x * TileRows;
  if (n0 >= output_size) return;
  const int valid = min(TileRows, output_size - n0);
  const int chunks = input_size / kChunk;
  const size_t code_row = static_cast<size_t>(input_size) * Bits / 8;
  const int scale_row = w.block != 0 ? input_size / w.block : 0;
  float acc[Rows][TileRows] = {};
  // One or two rows stay in registers across the tile's weight rows; more
  // rows are read again per weight row (from L1), to keep registers free.
  constexpr bool kHoldRows = Rows <= 2;
  for (int c = threadIdx.x; c < chunks; c += Threads) {
    float held[kHoldRows ? Rows : 1][kChunk];
    if constexpr (kHoldRows) {
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        LoadChunk(activation, activation_type,
                  static_cast<size_t>(r) * input_size + c * kChunk, held[r]);
      }
    }
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      if (i >= valid) break;
      const int n = n0 + i;
      float wv[kChunk];
      DecodeChunk<Bits>(w, code_row, scale_row, n, c, code_lut, scale_lut, wv);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        float sum = 0.0f;
        if constexpr (kHoldRows) {
#pragma unroll
          for (int k = 0; k < kChunk; ++k) sum = fmaf(held[r][k], wv[k], sum);
        } else {
#pragma unroll
          for (int k = 0; k < kChunk; k += 8) {
            float x[8];
            LoadEight(activation, activation_type,
                      static_cast<size_t>(r) * input_size + c * kChunk + k, x);
#pragma unroll
            for (int j = 0; j < 8; ++j) sum = fmaf(x[j], wv[k + j], sum);
          }
        }
        acc[r][i] += sum;
      }
    }
  }
  // Reduce over the CTA.
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      float v = acc[r][i];
#pragma unroll
      for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
      }
      if (lane == 0) warp_sums[(r * TileRows + i) * kWarps + warp] = v;
    }
  }
  __syncthreads();
  for (int t = threadIdx.x; t < Rows * TileRows; t += Threads) {
    const int r = t / TileRows;
    const int i = t % TileRows;
    if (i >= valid) continue;
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < kWarps; ++s) sum += warp_sums[t * kWarps + s];
    StoreOutput(output, output_type,
                static_cast<size_t>(r) * output_size + n0 + i,
                Activate(sum * w.tensor_scale, activation_fn));
  }
}

template <int Rows, int Bits>
cudaError_t LaunchGemv(const LiteRtNvidiaLutLinearArgs& a,
                       const LutParams& tables, cudaStream_t stream) {
  constexpr int kTileRows = 8;
  // Enough threads for the chunks of a row, at most 128.
  const int chunks = a.input_size / kChunk;
  const int grid = (a.output_size + kTileRows - 1) / kTileRows;
  if (chunks <= 64) {
    GemvKernel<Rows, Bits, 64, kTileRows><<<grid, 64, 0, stream>>>(
        a.activation, a.activation_type, a.weights, tables, a.output,
        a.output_type, a.input_size, a.output_size, a.activation_fn);
  } else {
    GemvKernel<Rows, Bits, 128, kTileRows><<<grid, 128, 0, stream>>>(
        a.activation, a.activation_type, a.weights, tables, a.output,
        a.output_type, a.input_size, a.output_size, a.activation_fn);
  }
  return cudaGetLastError();
}

template <int Bits>
cudaError_t DispatchGemv(const LiteRtNvidiaLutLinearArgs& a,
                         const LutParams& tables, cudaStream_t stream) {
  switch (a.rows) {
    case 1: return LaunchGemv<1, Bits>(a, tables, stream);
    case 2: return LaunchGemv<2, Bits>(a, tables, stream);
    case 3: return LaunchGemv<3, Bits>(a, tables, stream);
    case 4: return LaunchGemv<4, Bits>(a, tables, stream);
    case 5: return LaunchGemv<5, Bits>(a, tables, stream);
    case 6: return LaunchGemv<6, Bits>(a, tables, stream);
    case 7: return LaunchGemv<7, Bits>(a, tables, stream);
    case 8: return LaunchGemv<8, Bits>(a, tables, stream);
    default: return cudaErrorInvalidValue;
  }
}

// --- GEMM: many activation rows on the tensor cores --------------------------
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

template <int Bits, bool kSplit>
__global__ void __launch_bounds__(kGemmThreads)
    GemmKernel(const void* __restrict__ activation, int activation_type,
               LiteRtNvidiaLutWeights w, LutParams tables,
               void* __restrict__ output, int output_type, int rows,
               int input_size, int output_size, int activation_fn) {
  __shared__ float code_lut[Bits == 4 ? 16 : 256];
  __shared__ float scale_lut[256];
  __shared__ __align__(16) __nv_bfloat16 a_hi[kBm * kRowStride];
  __shared__ __align__(16) __nv_bfloat16 a_lo[kSplit ? kBm * kRowStride : 8];
  __shared__ __align__(16) __nv_bfloat16 b_s[kBn * kRowStride];
  LoadTables<Bits>(tables, w.block != 0, code_lut, scale_lut);
  const int m0 = blockIdx.y * kBm;
  const int n0 = blockIdx.x * kBn;
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int wm = warp / 4;  // 0..1: rows wm * 32
  const int wn = warp % 4;  // 0..3: cols wn * 32
  const int g = lane / 4;
  const int t = lane % 4;
  const size_t code_row = static_cast<size_t>(input_size) * Bits / 8;
  const int scale_row = w.block != 0 ? input_size / w.block : 0;
  float acc[2][4][4] = {};
  __syncthreads();
  for (int k0 = 0; k0 < input_size; k0 += kBk) {
    // Stage the activations: kBm x kBk, 8 values per thread.
    {
      const int r = threadIdx.x / 4;        // 0..63
      const int kk = (threadIdx.x % 4) * 8;  // 0, 8, 16, 24
      const int m = m0 + r;
      float x[8];
      if (m < rows) {
        LoadEight(activation, activation_type,
                  static_cast<size_t>(m) * input_size + k0 + kk, x);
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
  // Store: thread (g, t) holds rows g and g + 8, columns 2t and 2t + 1 of
  // every 16 x 8 tile.
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int m = m0 + wm * 32 + mi * 16 + g + 8 * h;
        if (m >= rows) continue;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int n = n0 + wn * 32 + ni * 8 + 2 * t + j;
          if (n >= output_size) continue;
          StoreOutput(output, output_type,
                      static_cast<size_t>(m) * output_size + n,
                      Activate(acc[mi][ni][2 * h + j] * w.tensor_scale,
                               activation_fn));
        }
      }
    }
  }
}

template <int Bits>
cudaError_t LaunchGemm(const LiteRtNvidiaLutLinearArgs& a,
                       const LutParams& tables, cudaStream_t stream) {
  const dim3 grid((a.output_size + kBn - 1) / kBn, (a.rows + kBm - 1) / kBm);
  if (a.activation_type == kLiteRtNvidiaLutFloat32) {
    GemmKernel<Bits, true><<<grid, kGemmThreads, 0, stream>>>(
        a.activation, a.activation_type, a.weights, tables, a.output,
        a.output_type, a.rows, a.input_size, a.output_size, a.activation_fn);
  } else {
    GemmKernel<Bits, false><<<grid, kGemmThreads, 0, stream>>>(
        a.activation, a.activation_type, a.weights, tables, a.output,
        a.output_type, a.rows, a.input_size, a.output_size, a.activation_fn);
  }
  return cudaGetLastError();
}

// One CTA per gathered row, float4 per thread.
__global__ void RowGatherKernel(const float4* __restrict__ table,
                                int table_rows, int columns4,
                                const int32_t* __restrict__ ids,
                                float4* __restrict__ output) {
  const int i = blockIdx.x;
  const int id = ids[i];
  const bool valid = id >= 0 && id < table_rows;
  for (int c = threadIdx.x; c < columns4; c += blockDim.x) {
    output[static_cast<size_t>(i) * columns4 + c] =
        valid ? __ldg(table + static_cast<size_t>(id) * columns4 + c)
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
}

}  // namespace
}  // namespace litert::nvidia::lut

using litert::nvidia::lut::LutParams;

extern "C" cudaError_t LiteRtNvidiaLaunchRowGather(
    const float* table, int32_t table_rows, int32_t columns,
    const int32_t* ids, int32_t count, float* output, cudaStream_t stream) {
  if (table == nullptr || ids == nullptr || output == nullptr ||
      table_rows <= 0 || columns <= 0 || columns % 4 != 0 || count < 0) {
    return cudaErrorInvalidValue;
  }
  if (count == 0) return cudaSuccess;
  litert::nvidia::lut::RowGatherKernel<<<count, 256, 0, stream>>>(
      reinterpret_cast<const float4*>(table), table_rows, columns / 4, ids,
      reinterpret_cast<float4*>(output));
  return cudaGetLastError();
}

extern "C" bool LiteRtNvidiaLutLinearSupports(int32_t code_bits, int32_t block,
                                             int32_t input_size,
                                             int32_t output_size) {
  if (output_size <= 0 || input_size <= 0 || input_size % 64 != 0) {
    return false;
  }
  if (code_bits == 4) {
    return block == 16 || block == 32;
  }
  if (code_bits == 8) {
    return block == 0 || block == 16 || block == 32;
  }
  return false;
}

extern "C" cudaError_t LiteRtNvidiaLaunchLutLinear(
    const LiteRtNvidiaLutLinearArgs* args, const LiteRtNvidiaLutTables* tables,
    cudaStream_t stream) {
  if (args == nullptr || tables == nullptr || args->rows <= 0 ||
      !LiteRtNvidiaLutLinearSupports(args->weights.code_bits,
                                     args->weights.block, args->input_size,
                                     args->output_size) ||
      args->weights.codes == nullptr ||
      (args->weights.block != 0 && args->weights.scales == nullptr)) {
    return cudaErrorInvalidValue;
  }
  LutParams params;
  for (int i = 0; i < 256; ++i) {
    params.code[i] = tables->code[i];
    params.scale[i] = tables->scale[i];
  }
  using namespace litert::nvidia::lut;
  if (args->rows <= kLiteRtNvidiaLutGemvMaxRows) {
    return args->weights.code_bits == 4
               ? DispatchGemv<4>(*args, params, stream)
               : DispatchGemv<8>(*args, params, stream);
  }
  return args->weights.code_bits == 4 ? LaunchGemm<4>(*args, params, stream)
                                      : LaunchGemm<8>(*args, params, stream);
}
