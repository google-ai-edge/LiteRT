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
               int output_size, int activation_fn,
               float activation_limit) {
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
                Activate(sum * w.tensor_scale, activation_fn, activation_limit));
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
        a.output_type, a.input_size, a.output_size, a.activation_fn,
        a.activation_limit);
  } else {
    GemvKernel<Rows, Bits, 128, kTileRows><<<grid, 128, 0, stream>>>(
        a.activation, a.activation_type, a.weights, tables, a.output,
        a.output_type, a.input_size, a.output_size, a.activation_fn,
        a.activation_limit);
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
// A CTA computes kBm activation rows by kBn weight rows (GemmTile).
template <int Bits, bool kSplit>
__global__ void __launch_bounds__(kGemmThreads)
    GemmKernel(const void* __restrict__ activation, int activation_type,
               LiteRtNvidiaLutWeights w, LutParams tables,
               void* __restrict__ output, int output_type, int rows,
               int input_size, int output_size, int activation_fn,
               float activation_limit) {
  __shared__ float code_lut[Bits == 4 ? 16 : 256];
  __shared__ float scale_lut[256];
  __shared__ __align__(16) __nv_bfloat16 a_hi[kBm * kRowStride];
  __shared__ __align__(16) __nv_bfloat16 a_lo[kSplit ? kBm * kRowStride : 8];
  __shared__ __align__(16) __nv_bfloat16 b_s[kBn * kRowStride];
  LoadTables<Bits>(tables, w.block != 0, code_lut, scale_lut);
  const int m0 = blockIdx.y * kBm;
  const int n0 = blockIdx.x * kBn;
  const int stage_row = m0 + threadIdx.x / 4;
  float acc[2][4][4] = {};
  __syncthreads();
  GemmTile<Bits, kSplit>(
      activation, activation_type, w, code_lut, scale_lut, a_hi, a_lo, b_s,
      stage_row < rows ? static_cast<int64_t>(stage_row) * input_size : -1,
      n0, input_size, output_size, acc);
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int wm = warp / 4;
  const int wn = warp % 4;
  const int g = lane / 4;
  const int t = lane % 4;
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
                               activation_fn, activation_limit));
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
        a.output_type, a.rows, a.input_size, a.output_size, a.activation_fn,
        a.activation_limit);
  } else {
    GemmKernel<Bits, false><<<grid, kGemmThreads, 0, stream>>>(
        a.activation, a.activation_type, a.weights, tables, a.output,
        a.output_type, a.rows, a.input_size, a.output_size, a.activation_fn,
        a.activation_limit);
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

// One CTA per gathered row, 4 packed int8 values -> float4 per thread.
__global__ void RowGatherInt8Kernel(const uint32_t* __restrict__ table,
                                    const float* __restrict__ scales,
                                    int table_rows, int columns4,
                                    const int32_t* __restrict__ ids,
                                    float4* __restrict__ output) {
  const int i = blockIdx.x;
  const int id = ids[i];
  const bool valid = id >= 0 && id < table_rows;
  const float scale = valid ? __ldg(scales + id) : 0.0f;
  const size_t row_base = valid ? static_cast<size_t>(id) * columns4 : 0;
  for (int c = threadIdx.x; c < columns4; c += blockDim.x) {
    if (valid) {
      const uint32_t packed = __ldg(table + row_base + c);
      const float x = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
      const float y =
          static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu));
      const float z =
          static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu));
      const float w =
          static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu));
      output[static_cast<size_t>(i) * columns4 + c] =
          make_float4(x * scale, y * scale, z * scale, w * scale);
    } else {
      output[static_cast<size_t>(i) * columns4 + c] =
          make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }
}

}  // namespace
// LiteRtNvidiaLaunchCopies: CTA (x, y) copies 16-byte words (bytes when
// the copy is not 16-byte aligned) x * 256 + thread, then every gridDim.x *
// 256 on, of copy y.
struct CopyBatch {
  LiteRtNvidiaCopy copies[kLiteRtNvidiaMaxCopies];
};

__global__ void __launch_bounds__(256) CopiesKernel(CopyBatch batch) {
  const LiteRtNvidiaCopy c = batch.copies[blockIdx.y];
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const uint64_t first =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint64_t done = 0;
  if (((reinterpret_cast<uintptr_t>(c.dst) |
        reinterpret_cast<uintptr_t>(c.src)) & 15) == 0) {
    const uint64_t words = c.bytes / 16;
    auto* dst = static_cast<uint4*>(c.dst);
    const auto* src = static_cast<const uint4*>(c.src);
    for (uint64_t i = first; i < words; i += stride) dst[i] = src[i];
    done = words * 16;
  }
  auto* dst = static_cast<uint8_t*>(c.dst);
  const auto* src = static_cast<const uint8_t*>(c.src);
  for (uint64_t i = done + first; i < c.bytes; i += stride) dst[i] = src[i];
}

}  // namespace litert::nvidia::lut

using litert::nvidia::lut::LutParams;

extern "C" cudaError_t LiteRtNvidiaLaunchCopies(const LiteRtNvidiaCopy* copies,
                                                int32_t count,
                                                cudaStream_t stream) {
  if (count < 0 || count > kLiteRtNvidiaMaxCopies ||
      (count > 0 && copies == nullptr)) {
    return cudaErrorInvalidValue;
  }
  if (count == 0) return cudaSuccess;
  litert::nvidia::lut::CopyBatch batch{};
  uint64_t largest = 0;
  for (int i = 0; i < count; ++i) {
    batch.copies[i] = copies[i];
    largest = copies[i].bytes > largest ? copies[i].bytes : largest;
  }
  // Enough CTAs for the largest copy's 16-byte words, at most 1024.
  const uint64_t blocks = (largest / 16 + 255) / 256;
  const dim3 grid(static_cast<unsigned>(blocks < 1 ? 1 : (blocks > 1024 ? 1024
                                                                     : blocks)),
                  static_cast<unsigned>(count));
  litert::nvidia::lut::CopiesKernel<<<grid, 256, 0, stream>>>(batch);
  return cudaGetLastError();
}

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

extern "C" cudaError_t LiteRtNvidiaLaunchRowGatherInt8(
    const int8_t* table, const float* scales, int32_t table_rows,
    int32_t columns, const int32_t* ids, int32_t count, float* output,
    cudaStream_t stream) {
  if (table == nullptr || scales == nullptr || ids == nullptr ||
      output == nullptr || table_rows <= 0 || columns <= 0 ||
      columns % 4 != 0 || count < 0) {
    return cudaErrorInvalidValue;
  }
  if (count == 0) return cudaSuccess;
  litert::nvidia::lut::RowGatherInt8Kernel<<<count, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(table), scales, table_rows, columns / 4,
      ids, reinterpret_cast<float4*>(output));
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
