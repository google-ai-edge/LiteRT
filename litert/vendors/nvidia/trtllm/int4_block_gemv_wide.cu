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

// AccumulateTile (int4_block_gemv.cuh) over a WideWeightTile: a thread owns
// the same blocks of kBlock input dims (b = threadIdx.x, threadIdx.x +
// Threads, ...) and adds the same products in the same order, each weight
// being (q - zero_point) * scale of the scale block b / ratio. When kFactored
// is true (wide blocks with zero points), scale and -zero_point are factored
// out of the 32-weight inner loop via a shared activation sum x_sum per block.
// Without kFactored (scale_block == 32 or no zero points), each weight computes
// (q - zero_point) * scale per nibble so ratio 1 gets AccumulateTile's bits.
template <typename T, int Rows, int Threads, int TileRows, bool kFactored>
__device__ __forceinline__ void AccumulateWideTile(
    const WideWeightTile& tile, const ActivationRows<T>& act, int input_size,
    float acc[Rows][TileRows], const float* norm_scale, float* squares) {
  const int blocks = input_size / kBlock;
  const int tid = threadIdx.x;
  const unsigned ratio = static_cast<unsigned>(tile.ratio);
  const T* rows[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    rows[r] = act.Row(r);
  }
  for (int b = tid; b < blocks; b += Threads) {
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
      float x_sum[Rows] = {};
      float block_dot[Rows][TileRows] = {};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        float2 pairs[Rows][4];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          LoadPairs<T>(rows[r] + b * kBlock + w * 8, pairs[r]);
        }
        if (norm_scale != nullptr) {
          float2 scales2[4];
          LoadPairs<float>(norm_scale + b * kBlock + w * 8, scales2);
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              squares[r] = fmaf(pairs[r][n].x, pairs[r][n].x, squares[r]);
              squares[r] = fmaf(pairs[r][n].y, pairs[r][n].y, squares[r]);
              pairs[r][n].x *= scales2[n].x;
              pairs[r][n].y *= scales2[n].y;
            }
          }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
          for (int n = 0; n < 4; ++n) {
            x_sum[r] += pairs[r][n].x;
            x_sum[r] += pairs[r][n].y;
          }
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
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
              block_dot[r][i] = fmaf(pairs[r][n].x, q0, block_dot[r][i]);
              block_dot[r][i] = fmaf(pairs[r][n].y, q1, block_dot[r][i]);
            }
          }
        }
      }
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        const float scale = scales[i];
        const float zero = zeros[i];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          acc[r][i] = fmaf(scale, fmaf(-zero, x_sum[r], block_dot[r][i]),
                           acc[r][i]);
        }
      }
    } else {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        float2 pairs[Rows][4];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          LoadPairs<T>(rows[r] + b * kBlock + w * 8, pairs[r]);
        }
        if (norm_scale != nullptr) {
          float2 scales2[4];
          LoadPairs<float>(norm_scale + b * kBlock + w * 8, scales2);
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
              squares[r] = fmaf(pairs[r][n].x, pairs[r][n].x, squares[r]);
              squares[r] = fmaf(pairs[r][n].y, pairs[r][n].y, squares[r]);
              pairs[r][n].x *= scales2[n].x;
              pairs[r][n].y *= scales2[n].y;
            }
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
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
              acc[r][i] = fmaf(pairs[r][n].x, w0, acc[r][i]);
              acc[r][i] = fmaf(pairs[r][n].y, w1, acc[r][i]);
            }
          }
        }
      }
    }
  }
}

// The dense kernel of int4_block_gemv.cu (DenseKernel) over scale blocks of
// `ratio` * kBlock input dims with an FP32 zero point per block
// (`zero_points`, or none): one CTA computes TileRows output channels of
// every activation row and, with a gate, the gate and the up rows of those
// channels. Scales and zero points are [output_size, input_size / (ratio *
// kBlock)] (with a gate, twice the rows). The fused norm, the gate, the
// threads' blocks, the reductions and the epilogue are that kernel's, so a
// row's sums have its order; the launch is in plain stream order.
template <int Rows, int Threads, bool kGated, int TileRows, bool kFactored>
__global__ void __launch_bounds__(Threads)
    DenseWideKernel(const __nv_bfloat16* __restrict__ activation,
                    const uint8_t* __restrict__ weights,
                    const __half* __restrict__ scales,
                    const float* __restrict__ zero_points, int ratio,
                    int ratio_shift, const float* __restrict__ norm_scale,
                    float norm_eps, float norm_multiplier,
                    __nv_bfloat16* __restrict__ output, int input_size,
                    int output_size, int gate) {
  constexpr int kWarps = Threads / kWarpSize;
  __shared__ float warp_sums[Rows * TileRows * kWarps];
  const int n0 = blockIdx.x * TileRows;
  if (n0 >= output_size) {
    return;
  }
  const size_t scale_blocks =
      static_cast<size_t>(input_size / kBlock) / static_cast<size_t>(ratio);
  const size_t row_bytes = static_cast<size_t>(input_size) / 2;
  const int valid = min(TileRows, output_size - n0);
  const ActivationRows<__nv_bfloat16> act{
      activation, static_cast<size_t>(input_size), nullptr};
  float acc[Rows][TileRows] = {};
  float squares[Rows] = {};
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
  AccumulateWideTile<__nv_bfloat16, Rows, Threads, TileRows, kFactored>(
      tile, act, input_size, acc, norm_scale, squares);
  ReduceTile<Rows, Threads, TileRows>(acc, warp_sums);
  float up[Rows][TileRows] = {};
  if constexpr (kGated) {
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
    __syncthreads();  // warp_sums is reused
    // The up projection reads the same normalized activations; its sums of
    // squares are the gate's over again and are dropped.
    float up_squares[Rows] = {};
    AccumulateWideTile<__nv_bfloat16, Rows, Threads, TileRows, kFactored>(
        up_tile, act, input_size, up, norm_scale, up_squares);
    ReduceTile<Rows, Threads, TileRows>(up, warp_sums);
  }
  float row_factor[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) row_factor[r] = 1.0f;
  if (norm_scale != nullptr) {
    if constexpr (kWarps > 1) __syncthreads();  // warp_sums is reused
    ReduceRows<Rows, Threads>(squares, warp_sums);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      row_factor[r] =
          rsqrtf(squares[r] / static_cast<float>(input_size) + norm_eps) *
          norm_multiplier;
    }
  }
  if (threadIdx.x == 0) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int i = 0; i < TileRows; ++i) {
        if (i < valid) {
          float value = acc[r][i] * row_factor[r];
          if constexpr (kGated) {
            value = Gelu(value, gate) * up[r][i] * row_factor[r];
          }
          output[static_cast<size_t>(r) * output_size + n0 + i] =
              __float2bfloat16_rn(value);
        }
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

template <int Rows, int Threads, bool kGated, int TileRows, bool kFactored>
cudaError_t LaunchWideTile(const WideLaunch& a) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3((a.output_size + TileRows - 1) / TileRows);
  config.blockDim = dim3(Threads);
  config.stream = a.stream;
  return cudaLaunchKernelEx(
      &config, DenseWideKernel<Rows, Threads, kGated, TileRows, kFactored>,
      a.activation, a.weights, a.scales, a.zero_points, a.ratio, a.ratio_shift,
      a.norm_scale, a.norm_eps, a.norm_multiplier, a.output, a.input_size,
      a.output_size, a.gate);
}

// The output channels of a CTA: eight for wide projections, fewer for narrow
// ones so that enough CTAs are in flight to cover memory latency, as the
// kernels of a scale per 32 input dims choose them for a language model's
// projections (their rules for other models' narrow shapes are not followed:
// the channels of a CTA do not change a channel's sums).
template <int Rows, int Threads, bool kGated, bool kFactored>
cudaError_t LaunchWide(const WideLaunch& a) {
  if constexpr (Threads >= 512) {
    // Long rows into few outputs: a row a CTA.
    return LaunchWideTile<Rows, Threads, kGated, 1, kFactored>(a);
  } else {
    constexpr int kMinCtas = 1024;  // enough to keep the memory system busy
    const int32_t forced = g_wide_tile_rows_override.load(
        std::memory_order_relaxed);
    int tile_rows = a.output_size >= kMinCtas * kTileRows ? kTileRows
                    : a.output_size >= kMinCtas * 4       ? 4
                                                          : 2;
    if (Rows == 1 && Threads <= 64 && a.output_size >= 4096 &&
        a.output_size <= 32768) {
      tile_rows = 4;  // one or two warps: more of them per multiprocessor
    }
    if (forced == 2 || forced == 4 || forced == kTileRows) tile_rows = forced;
    if (tile_rows == kTileRows) {
      return LaunchWideTile<Rows, Threads, kGated, kTileRows, kFactored>(a);
    }
    if (tile_rows == 4) {
      return LaunchWideTile<Rows, Threads, kGated, 4, kFactored>(a);
    }
    return LaunchWideTile<Rows, Threads, kGated, 2, kFactored>(a);
  }
}

template <int Threads, bool kFactored>
cudaError_t LaunchWideRowsFactored(const WideLaunch& a, int rows) {
  switch (rows) {
#define LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(n)                             \
  case n:                                                                \
    return a.gate == 0 ? LaunchWide<n, Threads, false, kFactored>(a)     \
                       : LaunchWide<n, Threads, true, kFactored>(a);
    LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(1)
    LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(2)
    LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(3)
    LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(4)
    LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(5)
    LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(6)
    LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(7)
    LITERT_NVIDIA_INT4_WIDE_ROWS_CASE(8)
#undef LITERT_NVIDIA_INT4_WIDE_ROWS_CASE
    default:
      return cudaErrorInvalidValue;
  }
}

template <int Threads>
cudaError_t LaunchWideRows(const WideLaunch& a, int rows) {
  if (a.ratio > 1 && a.zero_points != nullptr) {
    return LaunchWideRowsFactored<Threads, true>(a, rows);
  }
  return LaunchWideRowsFactored<Threads, false>(a, rows);
}
static_assert(kLiteRtNvidiaInt4BlockGemvMaxRows == 8,
              "LaunchWideRows instantiates rows 1 to 8");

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
  if (blocks >= 320 && output_size <= 512 && NarrowPathsEnabled()) {
    return LaunchWideRows<512>(a, rows);
  }
  if (blocks <= 32) return LaunchWideRows<32>(a, rows);
  if (blocks <= 64) return LaunchWideRows<64>(a, rows);
  if (blocks <= 96) return LaunchWideRows<96>(a, rows);
  return LaunchWideRows<128>(a, rows);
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
