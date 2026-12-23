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

// The blockwise INT4 GEMV for scale blocks of any multiple of 32 input dims
// with an FP32 zero point per block
// (LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed). The kernels of a scale
// per 32 input dims without zero points are int4_block_gemv.cu's, which this
// file leaves as they are: a launch of that form goes to them.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.cuh"
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.h"

namespace litert::nvidia::int4_block {
namespace {

// Returns log2(value) when `value` is a positive power of two, or -1.
constexpr int PowerOfTwoShift(int value) {
  if (value <= 0 || (value & (value - 1)) != 0) {
    return -1;
  }
  int shift = 0;
  while ((value >> shift) > 1) {
    ++shift;
  }
  return shift;
}

// A tile of up to kTileRows consecutive weight rows whose INT4 values carry
// one FP16 scale and, with `zero_points`, one FP32 zero point per block of
// `ratio` * kBlock input dims (TFLite blockwise quantization with a block of
// any multiple of 32 input dims): scale block j of row i is at scales + i *
// scale_stride + j and its zero point at the same place of zero_points. The
// weight of a nibble q is the FP32 value (q - zero_point) * scale.
struct WideWeightTile {
  const uint8_t* weights;
  size_t weight_stride;
  const __half* scales;
  const float* zero_points;  // nullptr: none, every zero point is zero
  size_t scale_stride;       // the scale blocks of a row
  int ratio;                 // blocks of kBlock input dims per scale block
  int ratio_shift;           // log2(ratio) when power of two, else -1
  int valid_rows;
};

// AccumulateTile (int4_block_gemv.cuh) over a WideWeightTile for one
// activation row: a thread owns the same blocks of kBlock input dims (b =
// threadIdx.x, threadIdx.x + blockDim.x, ...) and adds the same products in
// the same order, each weight being (q - zero_point) * scale of the scale
// block b / ratio. When kFactored is true (wide blocks with zero points),
// scale and -zero_point are factored out of the 32-weight inner loop via a
// shared activation sum x_sum per block. Without kFactored (scale_block == 32
// or no zero points), each weight computes (q - zero_point) * scale per nibble
// so ratio 1 gets AccumulateTile's bits.
template <typename T, int TileRows, bool kFactored>
__device__ __forceinline__ void AccumulateWideTile(
    const WideWeightTile& tile, const T* act_row, int input_size,
    float acc[TileRows], const float* norm_scale, float* squares) {
  const int blocks = input_size / kBlock;
  const int tid = threadIdx.x;
  const int num_threads = static_cast<int>(blockDim.x);
  const unsigned ratio = static_cast<unsigned>(tile.ratio);
  for (int b = tid; b < blocks; b += num_threads) {
    const size_t scale_block =
        tile.ratio_shift >= 0
            ? static_cast<size_t>(static_cast<unsigned>(b) >> tile.ratio_shift)
            : static_cast<size_t>(static_cast<unsigned>(b) / ratio);
    uint4 words[TileRows];
    float scales[TileRows];
    float zeros[TileRows];
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      if (i < tile.valid_rows) {
        words[i] = __ldg(reinterpret_cast<const uint4*>(
            tile.weights + i * tile.weight_stride + b * (kBlock / 2)));
        scales[i] = __half2float(
            __ldg(tile.scales + i * tile.scale_stride + scale_block));
        zeros[i] = tile.zero_points != nullptr
                       ? __ldg(tile.zero_points + i * tile.scale_stride +
                               scale_block)
                       : 0.0f;
      } else {
        words[i] = make_uint4(0, 0, 0, 0);
        scales[i] = 0.0f;
        zeros[i] = 0.0f;
      }
    }
    if constexpr (kFactored) {
      float x_sum = 0.0f;
      float block_dot[TileRows] = {};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        float2 pairs[4];
        LoadPairs<T>(act_row + b * kBlock + w * 8, pairs);
        if (norm_scale != nullptr) {
          float2 scales2[4];
          LoadPairs<float>(norm_scale + b * kBlock + w * 8, scales2);
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            if (squares != nullptr) {
              *squares = fmaf(pairs[n].x, pairs[n].x, *squares);
              *squares = fmaf(pairs[n].y, pairs[n].y, *squares);
            }
            pairs[n].x *= scales2[n].x;
            pairs[n].y *= scales2[n].y;
          }
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          x_sum += pairs[n].x;
          x_sum += pairs[n].y;
        }
#pragma unroll
        for (int i = 0; i < TileRows; ++i) {
          const uint32_t word = w == 0   ? words[i].x
                                : w == 1 ? words[i].y
                                : w == 2 ? words[i].z
                                         : words[i].w;
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            const float q0 = Nibble(word, 2 * n);
            const float q1 = Nibble(word, 2 * n + 1);
            block_dot[i] = fmaf(pairs[n].x, q0, block_dot[i]);
            block_dot[i] = fmaf(pairs[n].y, q1, block_dot[i]);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        acc[i] =
            fmaf(scales[i], fmaf(-zeros[i], x_sum, block_dot[i]), acc[i]);
      }
    } else {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        float2 pairs[4];
        LoadPairs<T>(act_row + b * kBlock + w * 8, pairs);
        if (norm_scale != nullptr) {
          float2 scales2[4];
          LoadPairs<float>(norm_scale + b * kBlock + w * 8, scales2);
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            if (squares != nullptr) {
              *squares = fmaf(pairs[n].x, pairs[n].x, *squares);
              *squares = fmaf(pairs[n].y, pairs[n].y, *squares);
            }
            pairs[n].x *= scales2[n].x;
            pairs[n].y *= scales2[n].y;
          }
        }
#pragma unroll
        for (int i = 0; i < TileRows; ++i) {
          const uint32_t word = w == 0   ? words[i].x
                                : w == 1 ? words[i].y
                                : w == 2 ? words[i].z
                                         : words[i].w;
          const float scale = scales[i];
          const float zero = zeros[i];
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            const float w0 = (Nibble(word, 2 * n) - zero) * scale;
            const float w1 = (Nibble(word, 2 * n + 1) - zero) * scale;
            acc[i] = fmaf(pairs[n].x, w0, acc[i]);
            acc[i] = fmaf(pairs[n].y, w1, acc[i]);
          }
        }
      }
    }
  }
}

// Runtime-warp-count reduction matching ReduceTile<1, Threads, TileRows>
// bit-for-bit: warp shuffle followed by sequential warp sum in thread 0.
template <int TileRows, int kMaxWarps>
__device__ __forceinline__ void ReduceWideTile(float acc[TileRows],
                                               float* warp_sums) {
  const int tid = threadIdx.x;
  const int lane = tid % kWarpSize;
  const int warp = tid / kWarpSize;
  const int num_warps = static_cast<int>(blockDim.x) / kWarpSize;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      acc[i] += __shfl_down_sync(kFullWarpMask, acc[i], offset);
    }
  }
  if (num_warps > 1) {
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        warp_sums[i * kMaxWarps + warp] = acc[i];
      }
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        float sum = 0.0f;
#pragma unroll
        for (int source = 0; source < kMaxWarps; ++source) {
          if (source < num_warps) {
            sum += warp_sums[i * kMaxWarps + source];
          }
        }
        acc[i] = sum;
      }
    }
  }
}

// Runtime-warp-count scalar reduction matching ReduceRows<1, Threads>
// bit-for-bit.
template <int kMaxWarps>
__device__ __forceinline__ void ReduceWideScalar(float& value, float* scratch) {
  const int tid = threadIdx.x;
  const int lane = tid % kWarpSize;
  const int warp = tid / kWarpSize;
  const int num_warps = static_cast<int>(blockDim.x) / kWarpSize;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(kFullWarpMask, value, offset);
  }
  if (num_warps > 1) {
    if (lane == 0) {
      scratch[warp] = value;
    }
    __syncthreads();
    if (tid == 0) {
      float sum = 0.0f;
#pragma unroll
      for (int source = 0; source < kMaxWarps; ++source) {
        if (source < num_warps) {
          sum += scratch[source];
        }
      }
      value = sum;
    }
  }
}

// The dense kernel of int4_block_gemv.cu (DenseKernel) over scale blocks of
// `ratio` * kBlock input dims with an FP32 zero point per block
// (`zero_points`, or none): one CTA computes TileRows output channels of one
// activation row (`blockIdx.y`) and, with a gate, the gate and the up rows of
// those channels. Scales and zero points are [output_size, input_size /
// (ratio * kBlock)] (with a gate, twice the rows). The fused norm, the gate,
// the threads' blocks, the reductions and the epilogue match DenseKernel's
// order bit-for-bit; the launch is in plain stream order.
template <int MaxThreads, bool kGated, int TileRows, bool kFactored>
__global__ void __launch_bounds__(MaxThreads)
    DenseWideKernel(const __nv_bfloat16* __restrict__ activation,
                    const uint8_t* __restrict__ weights,
                    const __half* __restrict__ scales,
                    const float* __restrict__ zero_points, int ratio,
                    int ratio_shift, const float* __restrict__ norm_scale,
                    float norm_eps, float norm_multiplier,
                    __nv_bfloat16* __restrict__ output, int input_size,
                    int output_size, int gate) {
  constexpr int kMaxWarps = MaxThreads / kWarpSize;
  __shared__ float warp_sums[TileRows * kMaxWarps];
  __shared__ float gate_saved[kGated ? TileRows + 1 : 1];
  if (static_cast<int>(blockIdx.x) * TileRows >= output_size) {
    return;
  }
  float acc[TileRows] = {};
  float squares = 0.0f;
  {
    const int n0 = blockIdx.x * TileRows;
    const size_t scale_blocks =
        static_cast<size_t>(input_size / kBlock) / static_cast<size_t>(ratio);
    const size_t row_bytes = static_cast<size_t>(input_size) / 2;
    const int valid = min(TileRows, output_size - n0);
    const __nv_bfloat16* const act_row =
        activation + static_cast<size_t>(blockIdx.y) * input_size;
    const size_t first_scale = static_cast<size_t>(n0) * scale_blocks;
    const WideWeightTile tile{
        weights + n0 * row_bytes,
        row_bytes,
        scales + first_scale,
        zero_points != nullptr ? zero_points + first_scale : nullptr,
        scale_blocks,
        ratio,
        ratio_shift,
        valid};
    AccumulateWideTile<__nv_bfloat16, TileRows, kFactored>(
        tile, act_row, input_size, acc, norm_scale, &squares);
  }
  ReduceWideTile<TileRows, kMaxWarps>(acc, warp_sums);
  if constexpr (kGated) {
    // Save gate totals and RMS factor to shared memory before the up pass so
    // `acc`, `squares`, and norm parameters are dead during the up loop.
    if (threadIdx.x == 0) {
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        gate_saved[i] = acc[i];
      }
      gate_saved[TileRows] = 1.0f;
    }
    if (norm_scale != nullptr) {
      if (static_cast<int>(blockDim.x) > kWarpSize) {
        __syncthreads();  // warp_sums is reused
      }
      ReduceWideScalar<kMaxWarps>(squares, warp_sums);
      if (threadIdx.x == 0) {
        gate_saved[TileRows] =
            rsqrtf(squares / static_cast<float>(input_size) + norm_eps) *
            norm_multiplier;
      }
    }
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      acc[i] = 0.0f;
    }
    if (static_cast<int>(blockDim.x) > kWarpSize) {
      __syncthreads();  // warp_sums is reused
    }
    {
      const int n0 = blockIdx.x * TileRows;
      const size_t scale_blocks =
          static_cast<size_t>(input_size / kBlock) / static_cast<size_t>(ratio);
      const size_t row_bytes = static_cast<size_t>(input_size) / 2;
      const int valid = min(TileRows, output_size - n0);
      const __nv_bfloat16* const act_row =
          activation + static_cast<size_t>(blockIdx.y) * input_size;
      const size_t up_row = static_cast<size_t>(output_size) + n0;
      const size_t up_scale = up_row * scale_blocks;
      const WideWeightTile up_tile{
          weights + up_row * row_bytes,
          row_bytes,
          scales + up_scale,
          zero_points != nullptr ? zero_points + up_scale : nullptr,
          scale_blocks,
          ratio,
          ratio_shift,
          valid};
      // The up projection reads the same normalized activations; its sums of
      // squares are already reduced above.
      AccumulateWideTile<__nv_bfloat16, TileRows, kFactored>(
          up_tile, act_row, input_size, acc, norm_scale, nullptr);
    }
    ReduceWideTile<TileRows, kMaxWarps>(acc, warp_sums);
    if (threadIdx.x == 0) {
      const float row_factor = gate_saved[TileRows];
      const int n0 = blockIdx.x * TileRows;
      const int valid = min(TileRows, output_size - n0);
      const size_t out_base =
          static_cast<size_t>(blockIdx.y) * output_size + n0;
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        if (i < valid) {
          const float value =
              Gelu(gate_saved[i] * row_factor, gate) * acc[i] * row_factor;
          output[out_base + i] = __float2bfloat16_rn(value);
        }
      }
    }
    return;
  }
  float row_factor = 1.0f;
  if (norm_scale != nullptr) {
    if (static_cast<int>(blockDim.x) > kWarpSize) {
      __syncthreads();  // warp_sums is reused
    }
    ReduceWideScalar<kMaxWarps>(squares, warp_sums);
    row_factor =
        rsqrtf(squares / static_cast<float>(input_size) + norm_eps) *
        norm_multiplier;
  }
  if (threadIdx.x == 0) {
    const int n0 = blockIdx.x * TileRows;
    const int valid = min(TileRows, output_size - n0);
    const size_t out_base =
        static_cast<size_t>(blockIdx.y) * output_size + n0;
#pragma unroll
    for (int i = 0; i < TileRows; ++i) {
      if (i < valid) {
        output[out_base + i] = __float2bfloat16_rn(acc[i] * row_factor);
      }
    }
  }
}

// What a launch reads besides the activation.
struct WideLaunch {
  const __nv_bfloat16* activation;
  const uint8_t* weights;
  const __half* scales;
  const float* zero_points;
  int ratio;
  int ratio_shift;
  const float* norm_scale;
  float norm_eps;
  float norm_multiplier;
  __nv_bfloat16* output;
  int input_size;
  int output_size;
  int gate;
  cudaStream_t stream;
};

// LITERT_NVIDIA_GEMV_NARROW_PATHS=0 turns off the CTAs of sixteen warps for
// long rows into few outputs, as it does for the kernels of a scale per 32
// input dims (int4_block_gemv.cu).
bool NarrowPathsEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("LITERT_NVIDIA_GEMV_NARROW_PATHS");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return enabled;
}

// Test-only: the output channels of a CTA (2, 4 or 8), or < 0 for the rule.
std::atomic<int32_t> g_wide_tile_rows_override{-1};

template <int MaxThreads, bool kGated, int TileRows, bool kFactored>
cudaError_t LaunchWideTile(const WideLaunch& a, int rows, int threads) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3((a.output_size + TileRows - 1) / TileRows, rows);
  config.blockDim = dim3(threads);
  config.stream = a.stream;
  return cudaLaunchKernelEx(
      &config, DenseWideKernel<MaxThreads, kGated, TileRows, kFactored>,
      a.activation, a.weights, a.scales, a.zero_points, a.ratio, a.ratio_shift,
      a.norm_scale, a.norm_eps, a.norm_multiplier, a.output, a.input_size,
      a.output_size, a.gate);
}

// The output channels of a CTA: eight for wide projections, fewer for narrow
// ones so that enough CTAs are in flight to cover memory latency, as the
// kernels of a scale per 32 input dims choose them for a language model's
// projections (their rules for other models' narrow shapes are not followed:
// the channels of a CTA do not change a channel's sums).
template <bool kGated, bool kFactored>
cudaError_t LaunchWide(const WideLaunch& a, int rows, int threads) {
  if (threads >= 512) {
    // Long rows into few outputs: a row a CTA.
    return LaunchWideTile<512, kGated, 1, kFactored>(a, rows, 512);
  }
  constexpr int kMinCtas = 1024;  // enough to keep the memory system busy
  const int32_t forced =
      g_wide_tile_rows_override.load(std::memory_order_relaxed);
  int tile_rows = a.output_size >= kMinCtas * kTileRows ? kTileRows
                  : a.output_size >= kMinCtas * 4       ? 4
                                                        : 2;
  if (rows == 1 && threads <= 64 && a.output_size >= 4096 &&
      a.output_size <= 32768) {
    tile_rows = 4;  // one or two warps: more of them per multiprocessor
  }
  if (forced == 2 || forced == 4 || forced == kTileRows) tile_rows = forced;
  if (tile_rows == kTileRows) {
    return LaunchWideTile<128, kGated, kTileRows, kFactored>(a, rows, threads);
  }
  if (tile_rows == 4) {
    return LaunchWideTile<128, kGated, 4, kFactored>(a, rows, threads);
  }
  return LaunchWideTile<128, kGated, 2, kFactored>(a, rows, threads);
}

template <bool kFactored>
cudaError_t LaunchWideFactored(const WideLaunch& a, int rows, int threads) {
  return a.gate == 0 ? LaunchWide<false, kFactored>(a, rows, threads)
                     : LaunchWide<true, kFactored>(a, rows, threads);
}

cudaError_t LaunchWideThreads(const WideLaunch& a, int rows, int threads) {
  if (a.ratio > 1 && a.zero_points != nullptr) {
    return LaunchWideFactored<true>(a, rows, threads);
  }
  return LaunchWideFactored<false>(a, rows, threads);
}

// 1 to kLiteRtNvidiaInt4BlockGemvMaxRows rows on the CUDA cores, each with
// the sums it gets alone. The threads of a CTA are the ones the kernels of a
// scale per 32 input dims take for the shape (LaunchDenseFp32 of
// int4_block_gemv.cu), which a row's sums follow: as many warps as the input
// blocks fill, up to four, and sixteen for long rows into few outputs.
cudaError_t LaunchWideChecked(const void* activation,
                              const uint8_t* packed_weights, const void* scales,
                              const float* zero_points, int scale_block,
                              const float* norm_scale, float norm_eps,
                              float norm_multiplier, void* output, int rows,
                              int input_size, int output_size, int gate,
                              cudaStream_t stream) {
  if (activation == nullptr || packed_weights == nullptr || scales == nullptr ||
      output == nullptr || rows <= 0 ||
      rows > kLiteRtNvidiaInt4BlockGemvMaxRows || input_size <= 0 ||
      output_size <= 0 || gate < 0 || gate > 3 ||
      (norm_scale != nullptr && norm_eps < 0.0f) || scale_block < kBlock ||
      scale_block % kBlock != 0 || input_size % scale_block != 0 ||
      reinterpret_cast<uintptr_t>(zero_points) % alignof(float) != 0) {
    return cudaErrorInvalidValue;
  }
  const int ratio = scale_block / kBlock;
  const WideLaunch a = {static_cast<const __nv_bfloat16*>(activation),
                        packed_weights,
                        static_cast<const __half*>(scales),
                        zero_points,
                        ratio,
                        PowerOfTwoShift(ratio),
                        norm_scale,
                        norm_eps,
                        norm_multiplier,
                        static_cast<__nv_bfloat16*>(output),
                        input_size,
                        output_size,
                        gate,
                        stream};
  const int blocks = input_size / kBlock;
  int threads = 128;
  if (blocks >= 320 && output_size <= 512 && NarrowPathsEnabled()) {
    threads = 512;
  } else if (blocks <= 32) {
    threads = 32;
  } else if (blocks <= 64) {
    threads = 64;
  } else if (blocks <= 96) {
    threads = 96;
  }
  return LaunchWideThreads(a, rows, threads);
}

}  // namespace
}  // namespace litert::nvidia::int4_block

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int4WideBlockGemvRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* zero_points, int scale_block, const float* norm_scale,
    float norm_eps, float norm_multiplier, void* output, int rows,
    int input_size, int output_size, int gate, int slot_rows,
    cudaStream_t stream) {
  if (scale_block == litert::nvidia::int4_block::kBlock &&
      zero_points == nullptr) {
    // A scale per 32 input dims without zero points: the launches and the
    // kernels such weights have always had.
    return slot_rows != 0
               ? LiteRtNvidiaLaunchBf16Int4BlockGemvSlotRowsNormed(
                     activation, packed_weights, scales, norm_scale, norm_eps,
                     norm_multiplier, output, rows, input_size, output_size,
                     gate, stream)
               : LiteRtNvidiaLaunchBf16Int4BlockGemvRowsNormed(
                     activation, packed_weights, scales, norm_scale, norm_eps,
                     norm_multiplier, output, rows, input_size, output_size,
                     gate, stream);
  }
  return litert::nvidia::int4_block::LaunchWideChecked(
      activation, packed_weights, scales, zero_points, scale_block, norm_scale,
      norm_eps, norm_multiplier, output, rows, input_size, output_size, gate,
      stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchInt4WideBlockGemvKernelForTest(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* zero_points, int scale_block, const float* norm_scale,
    float norm_eps, float norm_multiplier, void* output, int rows,
    int input_size, int output_size, int gate, cudaStream_t stream) {
  return litert::nvidia::int4_block::LaunchWideChecked(
      activation, packed_weights, scales, zero_points, scale_block, norm_scale,
      norm_eps, norm_multiplier, output, rows, input_size, output_size, gate,
      stream);
}

extern "C" void LiteRtNvidiaSetInt4WideBlockGemvTileRowsOverrideForTest(
    int32_t tile_rows) {
  litert::nvidia::int4_block::g_wide_tile_rows_override.store(
      tile_rows, std::memory_order_relaxed);
}
