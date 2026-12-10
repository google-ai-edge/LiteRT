// Copyright 2026 Google LLC.
// Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

// Adapted from TensorRT Edge-LLM's Apache-2.0 CUDA INT4
// groupwise GEMV kernel:
// https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/main/cpp/kernels/int4GroupwiseGemmKernels/int4WoQGemvCuda.cu
//
// The Edge-LLM kernel is derived from MIT-HAN Lab's LLM-AWQ GEMV. This
// adaptation retains its CUDA C++ small-M design and activation reuse across
// output rows, while consuming LiteRT's raw signed INT2/INT4/INT8 row-major
// weights, BF16 activations, and per-channel BF16 scales.
//
// Copyright (c) 2023 MIT-HAN Lab
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <cuda_bf16.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "litert/vendors/nvidia/trtllm/int2_gemv.h"

namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullWarpMask = 0xffffffffu;
constexpr int kOutputsPerBlock = 8;
constexpr int kLongInputThreshold = 4096;

std::atomic<int> subbyte_gemv_adaptive_tiles{-1};
std::atomic<int> subbyte_gemv_forced_outputs_per_block{0};

bool AdaptiveTilesEnabled() {
  const int forced =
      subbyte_gemv_adaptive_tiles.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_SUBBYTE_GEMV_ADAPTIVE_TILES");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

int SelectOutputsPerBlock(int rows, int output_size) {
  if (rows != 1) {
    return kOutputsPerBlock;
  }
  const int forced_outputs =
      subbyte_gemv_forced_outputs_per_block.load(std::memory_order_relaxed);
  if (forced_outputs == 1 || forced_outputs == 2 || forced_outputs == 4 ||
      forced_outputs == 8) {
    return forced_outputs;
  }
  if (!AdaptiveTilesEnabled()) {
    return kOutputsPerBlock;
  }
  if (output_size <= 384) {
    return 1;
  }
  if (output_size <= 2048) {
    return 2;
  }
  return kOutputsPerBlock;
}

int DeviceMultiProcessorCount() {
  constexpr int kMaxDevices = 64;
  static std::atomic<int> cached_sms[kMaxDevices]{};
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 ||
      device >= kMaxDevices) {
    return 128;
  }
  const int count = cached_sms[device].load(std::memory_order_relaxed);
  if (count > 0) {
    return count;
  }
  int queried = 0;
  if (cudaDeviceGetAttribute(&queried, cudaDevAttrMultiProcessorCount,
                             device) != cudaSuccess ||
      queried <= 0) {
    return 128;
  }
  cached_sms[device].store(queried, std::memory_order_relaxed);
  return queried;
}

// Dynamic-INT8 group CTAs amortize in-kernel activation quantization across
// all outputs in the CTA while covering the device's multiprocessors.
// Multi-row verify steps (rows 2..8) use full 8-output tiles so each CTA
// amortizes multi-row quantization across 8 channels.
int SelectDynamicGroupOutputsPerBlock(int rows, int64_t total_output_size) {
  if (rows != 1) {
    return kOutputsPerBlock;
  }
  const int forced_outputs =
      subbyte_gemv_forced_outputs_per_block.load(std::memory_order_relaxed);
  if (forced_outputs == 1 || forced_outputs == 2 || forced_outputs == 4 ||
      forced_outputs == 8) {
    return forced_outputs;
  }
  if (!AdaptiveTilesEnabled()) {
    return kOutputsPerBlock;
  }
  const int64_t sm_count = static_cast<int64_t>(DeviceMultiProcessorCount());
  if (total_output_size >= sm_count * 8) {
    return 8;
  }
  if (total_output_size >= sm_count * 4) {
    return 4;
  }
  if (total_output_size >= sm_count * 2) {
    return 2;
  }
  return 1;
}

// Rounds to nearest integer with ties to even, canonicalizing -0.0f to +0.0f
// so quantized integers match rotated_linear_prologue.cu bit-for-bit.
__device__ __forceinline__ float RoundHalfToEven(float value) {
  return __fadd_rn(rintf(value), 0.0f);
}

__device__ __forceinline__ float ClampInt8(float value) {
  return fminf(fmaxf(value, -128.0f), 127.0f);
}

// Loads FP32 activation data. With kCoherent the data may have been written
// by another CTA of the same launch, so it is read from the L2 (__ldcg):
// __ldg promises data that is read-only for the life of the kernel, and a
// multiprocessor's L1 may hold a stale line of it.
template <bool kCoherent, typename T>
__device__ __forceinline__ T LoadFp32Activation(const T* pointer) {
  if constexpr (kCoherent) {
    return __ldcg(pointer);
  } else {
    return __ldg(pointer);
  }
}

// Shared device body computing OutputsPerBlock output channels of a
// per-channel subbyte GEMV. Used by both Bf16SubbytePerChannelGemvKernel and
// Bf16SubbyteGroupGemvKernel so the product arithmetic exists once.
// When kDynamicInt8 is true, activations (BF16 or FP32) are dynamically
// quantized to exact integers (q - zp) inside the CTA, scales are FP32, and
// the optional centered term +0.5*s*row_sum is applied in FP32 before the
// single final BF16 rounding.
// kUseTileRanges (for kDynamicInt8):
//   0 = never (unrotated BF16 activation scan)
//   1 = always (rotated FP32 with padded tile_ranges, zero barriers on Rows==1)
//   2 = runtime check on num_tiles > 0 (fallback when mixed or num_tiles == 0)
// kCoherent (FP32 activations only): the activation was written by other CTAs
// of this launch and is loaded with __ldcg instead of __ldg.
template <int BitWidth, int Rows, int BlockSize, bool kNormed,
          int OutputsPerBlock, int SmemOutputs, bool kDynamicInt8 = false,
          bool kIsFp32 = false, int kUseTileRanges = 0, bool kCoherent = false>
__device__ __forceinline__ void Bf16SubbytePerChannelGemvBody(
    const void* __restrict__ activation, const float* __restrict__ tile_ranges,
    int num_tiles, const uint8_t* __restrict__ packed_weights,
    const void* __restrict__ scales, const float* __restrict__ norm_scale,
    float norm_eps, float norm_multiplier, void* __restrict__ output,
    int input_size, int output_size, int output_stride, int output_offset,
    int first_output_channel, int centered, int output_fp32, int scales_fp32,
    float (*warp_sums)[SmemOutputs][BlockSize / kWarpSize],
    float (*warp_squares)[BlockSize / kWarpSize],
    float (*warp_min)[BlockSize / kWarpSize],
    float (*warp_max)[BlockSize / kWarpSize],
    float (*warp_row_sums)[BlockSize / kWarpSize], float* row_scale_shared,
    float* row_inv_shared, float* row_zp_shared) {
  static_assert(!kCoherent || (kDynamicInt8 && kIsFp32),
                "kCoherent covers the FP32 dynamic-INT8 activation loads");
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  if (first_output_channel >= output_size) {
    return;
  }

  constexpr int kWeightsPerWord = 32 / BitWidth;
  constexpr uint32_t kMask = (1u << BitWidth) - 1;
  constexpr uint32_t kSignBit = 1u << (BitWidth - 1);
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  const int packed_words_per_row = input_size / kWeightsPerWord;
  const bool fp32_aligned8 =
      kIsFp32 && ((reinterpret_cast<uintptr_t>(activation) & 7u) == 0u);

  // Hoist iteration-0 weight loads above the quantizer in dynamic-INT8 mode so
  // DRAM weight latency overlaps range reduction and scale/zero-point setup.
  uint32_t first_weights[OutputsPerBlock] = {};
  if constexpr (kDynamicInt8) {
    if (static_cast<int>(threadIdx.x) < packed_words_per_row) {
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        const int output_channel = first_output_channel + row;
        if (output_channel < output_size) {
          const auto* weight_words = reinterpret_cast<const uint32_t*>(
              packed_weights +
              static_cast<int64_t>(output_channel) * input_size * BitWidth / 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          first_weights[row] = __ldg(&weight_words[threadIdx.x]);
#else
          first_weights[row] = weight_words[threadIdx.x];
#endif
        }
      }
    }
  }

  float row_scale0 = 0.0f;
  float row_inv0 = 0.0f;
  float row_zp0 = 0.0f;

  if constexpr (kDynamicInt8) {
    const bool use_tile_ranges =
        (kUseTileRanges == 1) ||
        (kUseTileRanges == 2 && kIsFp32 && num_tiles > 0);
    if (use_tile_ranges) {
      const int padded_tiles =
          (num_tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
          ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
      const bool ranges_aligned16 =
          (reinterpret_cast<uintptr_t>(tile_ranges) & 15u) == 0u;
      if constexpr (Rows == 1) {
        // Every thread reduces all padded_tiles (multiple of 16, padded with
        // neutral (0, 0) pairs): zero shuffles, zero SMEM, zero barriers.
        float rmin = 0.0f;
        float rmax = 0.0f;
        for (int base = 0; base < padded_tiles;
             base += kLiteRtNvidiaSubbyteGemvTileRangePad) {
          const float* p = tile_ranges + static_cast<int64_t>(base) * 2;
          if (ranges_aligned16) {
            const auto* p4 = reinterpret_cast<const float4*>(p);
#pragma unroll
            for (int k = 0; k < kLiteRtNvidiaSubbyteGemvTileRangePad / 2; ++k) {
              const float4 v = __ldg(p4 + k);
              rmin = fminf(rmin, fminf(v.x, v.z));
              rmax = fmaxf(rmax, fmaxf(v.y, v.w));
            }
          } else {
#pragma unroll
            for (int k = 0; k < kLiteRtNvidiaSubbyteGemvTileRangePad; ++k) {
              rmin = fminf(rmin, __ldg(p + 2 * k));
              rmax = fmaxf(rmax, __ldg(p + 2 * k + 1));
            }
          }
        }
        const float range = __fsub_rn(rmax, rmin);
        const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
        row_scale0 = __fdiv_rn(range, 255.0f);
        row_inv0 = inv;
        row_zp0 = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
      } else {
        if (static_cast<int>(threadIdx.x) < Rows) {
          const int r = static_cast<int>(threadIdx.x);
          float rmin = 0.0f;
          float rmax = 0.0f;
          for (int base = 0; base < padded_tiles;
               base += kLiteRtNvidiaSubbyteGemvTileRangePad) {
            const float* p =
                tile_ranges +
                (static_cast<int64_t>(r) * padded_tiles + base) * 2;
            if (ranges_aligned16) {
              const auto* p4 = reinterpret_cast<const float4*>(p);
#pragma unroll
              for (int k = 0; k < kLiteRtNvidiaSubbyteGemvTileRangePad / 2;
                   ++k) {
                const float4 v = __ldg(p4 + k);
                rmin = fminf(rmin, fminf(v.x, v.z));
                rmax = fmaxf(rmax, fmaxf(v.y, v.w));
              }
            } else {
#pragma unroll
              for (int k = 0; k < kLiteRtNvidiaSubbyteGemvTileRangePad; ++k) {
                rmin = fminf(rmin, __ldg(p + 2 * k));
                rmax = fmaxf(rmax, __ldg(p + 2 * k + 1));
              }
            }
          }
          const float range = __fsub_rn(rmax, rmin);
          const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
          row_scale_shared[r] = __fdiv_rn(range, 255.0f);
          row_inv_shared[r] = inv;
          row_zp_shared[r] =
              ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
        }
        __syncthreads();
      }
    } else if constexpr (kUseTileRanges != 1) {
      float t_min[Rows] = {};
      float t_max[Rows] = {};
      for (int packed_word = static_cast<int>(threadIdx.x);
           packed_word < packed_words_per_row; packed_word += BlockSize) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          const int64_t base =
              static_cast<int64_t>(r) * input_size +
              static_cast<int64_t>(packed_word) * kWeightsPerWord;
          if constexpr (kIsFp32) {
            const float* ptr = static_cast<const float*>(activation) + base;
            if (fp32_aligned8) {
              const auto* pairs = reinterpret_cast<const float2*>(ptr);
#pragma unroll
              for (int pair_index = 0; pair_index < kWeightsPerWord / 2;
                   ++pair_index) {
                const float2 v =
                    LoadFp32Activation<kCoherent>(pairs + pair_index);
                t_min[r] = fminf(t_min[r], fminf(v.x, v.y));
                t_max[r] = fmaxf(t_max[r], fmaxf(v.x, v.y));
              }
            } else {
#pragma unroll
              for (int k = 0; k < kWeightsPerWord; ++k) {
                const float v = LoadFp32Activation<kCoherent>(ptr + k);
                t_min[r] = fminf(t_min[r], v);
                t_max[r] = fmaxf(t_max[r], v);
              }
            }
          } else {
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(
                static_cast<const __nv_bfloat16*>(activation) + base);
#pragma unroll
            for (int pair_index = 0; pair_index < kWeightsPerWord / 2;
                 ++pair_index) {
              const float2 v = __bfloat1622float2(__ldg(pairs + pair_index));
              t_min[r] = fminf(t_min[r], fminf(v.x, v.y));
              t_max[r] = fmaxf(t_max[r], fmaxf(v.x, v.y));
            }
          }
        }
      }
#pragma unroll
      for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          t_min[r] = fminf(t_min[r],
                           __shfl_down_sync(kFullWarpMask, t_min[r], offset));
          t_max[r] = fmaxf(t_max[r],
                           __shfl_down_sync(kFullWarpMask, t_max[r], offset));
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          warp_min[r][warp] = t_min[r];
          warp_max[r][warp] = t_max[r];
        }
      }
      __syncthreads();
      if constexpr (Rows == 1) {
        // Every thread reduces the 4 or 8 warp values locally: saves a second
        // __syncthreads() before the product loop.
        float rmin = 0.0f;
        float rmax = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarpsPerBlock; ++w) {
          rmin = fminf(rmin, warp_min[0][w]);
          rmax = fmaxf(rmax, warp_max[0][w]);
        }
        const float range = __fsub_rn(rmax, rmin);
        const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
        row_scale0 = __fdiv_rn(range, 255.0f);
        row_inv0 = inv;
        row_zp0 = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
      } else {
        if (static_cast<int>(threadIdx.x) < Rows) {
          const int r = static_cast<int>(threadIdx.x);
          float rmin = 0.0f;
          float rmax = 0.0f;
#pragma unroll
          for (int w = 0; w < kWarpsPerBlock; ++w) {
            rmin = fminf(rmin, warp_min[r][w]);
            rmax = fmaxf(rmax, warp_max[r][w]);
          }
          const float range = __fsub_rn(rmax, rmin);
          const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
          row_scale_shared[r] = __fdiv_rn(range, 255.0f);
          row_inv_shared[r] = inv;
          row_zp_shared[r] =
              ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
        }
        __syncthreads();
      }
    }
  }

  float accumulators[Rows][OutputsPerBlock] = {};
  float squares[Rows] = {};
  float row_sums[Rows] = {};

  for (int packed_word = threadIdx.x; packed_word < packed_words_per_row;
       packed_word += blockDim.x) {
    uint32_t weights[OutputsPerBlock] = {};
    if constexpr (kDynamicInt8) {
      if (packed_word == static_cast<int>(threadIdx.x)) {
#pragma unroll
        for (int row = 0; row < OutputsPerBlock; ++row) {
          weights[row] = first_weights[row];
        }
      } else {
#pragma unroll
        for (int row = 0; row < OutputsPerBlock; ++row) {
          const int output_channel = first_output_channel + row;
          if (output_channel < output_size) {
            const auto* weight_words = reinterpret_cast<const uint32_t*>(
                packed_weights +
                static_cast<int64_t>(output_channel) * input_size * BitWidth /
                    8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            weights[row] = __ldg(&weight_words[packed_word]);
#else
            weights[row] = weight_words[packed_word];
#endif
          }
        }
      }
    } else {
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        const int output_channel = first_output_channel + row;
        if (output_channel < output_size) {
          const auto* weight_words = reinterpret_cast<const uint32_t*>(
              packed_weights +
              static_cast<int64_t>(output_channel) * input_size * BitWidth / 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          weights[row] = __ldg(&weight_words[packed_word]);
#else
          weights[row] = weight_words[packed_word];
#endif
        }
      }
    }
    const int64_t word_base =
        static_cast<int64_t>(packed_word) * kWeightsPerWord;

#pragma unroll
    for (int pair_index = 0; pair_index < kWeightsPerWord / 2; ++pair_index) {
      if constexpr (kDynamicInt8) {
        float2 qvals[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          const int64_t elem_offset =
              static_cast<int64_t>(r) * input_size + word_base;
          float2 raw;
          if constexpr (kIsFp32) {
            const float* ptr =
                static_cast<const float*>(activation) + elem_offset;
            if (fp32_aligned8) {
              raw = LoadFp32Activation<kCoherent>(
                  reinterpret_cast<const float2*>(ptr) + pair_index);
            } else {
              const float* p = ptr + 2 * pair_index;
              raw = make_float2(LoadFp32Activation<kCoherent>(p),
                                LoadFp32Activation<kCoherent>(p + 1));
            }
          } else {
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(
                static_cast<const __nv_bfloat16*>(activation) + elem_offset);
            raw = __bfloat1622float2(__ldg(pairs + pair_index));
          }
          if (centered != 0) {
            row_sums[r] = __fadd_rn(row_sums[r], raw.x);
            row_sums[r] = __fadd_rn(row_sums[r], raw.y);
          }
          const float inv = (Rows == 1) ? row_inv0 : row_inv_shared[r];
          const float zp = (Rows == 1) ? row_zp0 : row_zp_shared[r];
          qvals[r].x =
              __fsub_rn(ClampInt8(RoundHalfToEven(fmaf(raw.x, inv, zp))), zp);
          qvals[r].y =
              __fsub_rn(ClampInt8(RoundHalfToEven(fmaf(raw.y, inv, zp))), zp);
        }
#pragma unroll
        for (int row = 0; row < OutputsPerBlock; ++row) {
          const uint32_t bits0 = weights[row] & kMask;
          const float weight0 = static_cast<float>(
              static_cast<int>((bits0 ^ kSignBit) - kSignBit));
          weights[row] >>= BitWidth;
          const uint32_t bits1 = weights[row] & kMask;
          const float weight1 = static_cast<float>(
              static_cast<int>((bits1 ^ kSignBit) - kSignBit));
          weights[row] >>= BitWidth;
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            accumulators[r][row] =
                fmaf(qvals[r].x, weight0, accumulators[r][row]);
            accumulators[r][row] =
                fmaf(qvals[r].y, weight1, accumulators[r][row]);
          }
        }
      } else {
        float2 values[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(
              static_cast<const __nv_bfloat16*>(activation) +
              static_cast<int64_t>(r) * input_size + word_base);
          values[r] = __bfloat1622float2(__ldg(pairs + pair_index));
        }
        if constexpr (kNormed) {
          const float2 norm_pair = __ldg(
              reinterpret_cast<const float2*>(norm_scale + word_base) +
              pair_index);
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            squares[r] = fmaf(values[r].x, values[r].x, squares[r]);
            squares[r] = fmaf(values[r].y, values[r].y, squares[r]);
            values[r].x *= norm_pair.x;
            values[r].y *= norm_pair.y;
          }
        }
#pragma unroll
        for (int row = 0; row < OutputsPerBlock; ++row) {
          const uint32_t bits0 = weights[row] & kMask;
          const float weight0 = static_cast<float>(
              static_cast<int>((bits0 ^ kSignBit) - kSignBit));
          weights[row] >>= BitWidth;
          const uint32_t bits1 = weights[row] & kMask;
          const float weight1 = static_cast<float>(
              static_cast<int>((bits1 ^ kSignBit) - kSignBit));
          weights[row] >>= BitWidth;
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            accumulators[r][row] =
                fmaf(values[r].x, weight0, accumulators[r][row]);
            accumulators[r][row] =
                fmaf(values[r].y, weight1, accumulators[r][row]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        const float peer =
            __shfl_down_sync(kFullWarpMask, accumulators[r][row], offset);
        if constexpr (kDynamicInt8) {
          accumulators[r][row] = __fadd_rn(accumulators[r][row], peer);
        } else {
          accumulators[r][row] += peer;
        }
      }
      if constexpr (kNormed) {
        squares[r] += __shfl_down_sync(kFullWarpMask, squares[r], offset);
      }
      if constexpr (kDynamicInt8) {
        if (centered != 0) {
          row_sums[r] = __fadd_rn(
              row_sums[r], __shfl_down_sync(kFullWarpMask, row_sums[r], offset));
        }
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        warp_sums[r][row][warp] = accumulators[r][row];
      }
      if constexpr (kNormed) {
        warp_squares[r][warp] = squares[r];
      }
      if constexpr (kDynamicInt8) {
        if (centered != 0) {
          warp_row_sums[r][warp] = row_sums[r];
        }
      }
    }
  }
  __syncthreads();

  if (warp == 0 && lane < OutputsPerBlock) {
    const int output_channel = first_output_channel + lane;
    if (output_channel < output_size) {
      if constexpr (kDynamicInt8) {
        const float s =
            __ldg(static_cast<const float*>(scales) + output_channel);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          float accumulator = 0.0f;
#pragma unroll
          for (int source_warp = 0; source_warp < kWarpsPerBlock;
               ++source_warp) {
            accumulator =
                __fadd_rn(accumulator, warp_sums[r][lane][source_warp]);
          }
          const float rscale = (Rows == 1) ? row_scale0 : row_scale_shared[r];
          float value = __fmul_rn(__fmul_rn(accumulator, rscale), s);
          if (centered != 0) {
            float total_row_sum = 0.0f;
#pragma unroll
            for (int source_warp = 0; source_warp < kWarpsPerBlock;
                 ++source_warp) {
              total_row_sum =
                  __fadd_rn(total_row_sum, warp_row_sums[r][source_warp]);
            }
            value = fmaf(__fmul_rn(0.5f, s), total_row_sum, value);
          }
          const int64_t out_index = static_cast<int64_t>(r) * output_stride +
                                    output_offset + output_channel;
          if (output_fp32 != 0) {
            static_cast<float*>(output)[out_index] = value;
          } else {
            static_cast<__nv_bfloat16*>(output)[out_index] =
                __float2bfloat16_rn(value);
          }
        }
      } else {
        float scale = 0.0f;
        if (scales_fp32 != 0) {
          const auto* fp32_scales = static_cast<const float*>(scales);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          scale = __ldg(fp32_scales + output_channel);
#else
          scale = fp32_scales[output_channel];
#endif
        } else {
          const auto* bf16_scales = static_cast<const __nv_bfloat16*>(scales);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          scale = __bfloat162float(__ldg(bf16_scales + output_channel));
#else
          scale = __bfloat162float(bf16_scales[output_channel]);
#endif
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          float accumulator = 0.0f;
#pragma unroll
          for (int source_warp = 0; source_warp < kWarpsPerBlock;
               ++source_warp) {
            accumulator += warp_sums[r][lane][source_warp];
          }
          float value = accumulator * scale;
          if constexpr (kNormed) {
            float sum_squares = 0.0f;
#pragma unroll
            for (int source_warp = 0; source_warp < kWarpsPerBlock;
                 ++source_warp) {
              sum_squares += warp_squares[r][source_warp];
            }
            value *= rsqrtf(sum_squares / static_cast<float>(input_size) +
                            norm_eps) *
                     norm_multiplier;
          }
          const int64_t out_index = static_cast<int64_t>(r) * output_stride +
                                    output_offset + output_channel;
          if (output_fp32 != 0) {
            static_cast<float*>(output)[out_index] = value;
          } else {
            static_cast<__nv_bfloat16*>(output)[out_index] =
                __float2bfloat16_rn(value);
          }
        }
      }
    }
  }
}

// One CTA computes OutputsPerBlock output channels (default 8, adaptive for
// single-row decode). Each thread loads a weight word once and reuses it across
// the Rows activation rows, and loads an activation word once and reuses it
// across all OutputsPerBlock channels, following Edge-LLM's small-M GEMV
// mapping. Accumulation and the block reduction stay FP32 for BF16 accuracy.
// Rows is the batch of activation rows (1 for decode, the draft tokens plus one
// for a verify step).
// With kNormed the product includes an RMS norm of each activation row:
// y = (x * rsqrt(mean(x^2) + norm_eps) * norm_scale * norm_multiplier) . w,
// as the blockwise kernels' fused norm (int4_block_gemv.cuh): activation k
// is multiplied by norm_scale[k] on the way in, the raw sum of squares is
// reduced over the block, and the row's factor multiplies the sums.
template <int BitWidth, int Rows, int BlockSize, bool kNormed,
          int OutputsPerBlock = kOutputsPerBlock>
__global__ void Bf16SubbytePerChannelGemvKernel(
    const __nv_bfloat16* __restrict__ activation,
    const uint8_t* __restrict__ packed_weights,
    const void* __restrict__ scales, const float* __restrict__ norm_scale,
    float norm_eps, float norm_multiplier, void* __restrict__ output,
    int input_size, int output_size, int output_fp32, int scales_fp32) {
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  __shared__ float warp_sums[Rows][OutputsPerBlock][kWarpsPerBlock];
  __shared__ float warp_squares[Rows][kWarpsPerBlock];
  Bf16SubbytePerChannelGemvBody<BitWidth, Rows, BlockSize, kNormed,
                                OutputsPerBlock, OutputsPerBlock, false, false>(
      activation, /*tile_ranges=*/nullptr, /*num_tiles=*/0, packed_weights,
      scales, norm_scale, norm_eps, norm_multiplier, output, input_size,
      output_size, /*output_stride=*/output_size, /*output_offset=*/0,
      /*first_output_channel=*/static_cast<int>(blockIdx.x) * OutputsPerBlock,
      /*centered=*/0, output_fp32, scales_fp32, warp_sums, warp_squares,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}

struct GroupMemberDesc {
  const void* activation;
  const float* tile_ranges;
  const uint8_t* packed_weights;
  const void* scales;
  void* output;
  int32_t num_tiles;
  int32_t is_fp32;
  int32_t centered;
  int32_t output_fp32;
  int32_t bit_width;
  int32_t output_size;
  int32_t output_stride;
  int32_t output_offset;
  int32_t first_block;
  int32_t num_blocks;
  int32_t outputs_per_block;
};

struct GroupLaunchArgs {
  GroupMemberDesc members[kLiteRtNvidiaSubbyteGemvGroupMaxMembers];
  int32_t num_members;
  int32_t input_size;
};

template <int Rows, int BlockSize, int OutputsPerBlock, int SmemOutputs,
          bool kDynamicInt8, bool kIsFp32, int kUseTileRanges,
          int kUniformBits = 0>
__device__ __forceinline__ void DispatchGroupMemberBitsTyped(
    const GroupMemberDesc& member, int input_size, int first_output_channel,
    float (*warp_sums)[SmemOutputs][BlockSize / kWarpSize],
    float (*warp_min)[BlockSize / kWarpSize],
    float (*warp_max)[BlockSize / kWarpSize],
    float (*warp_row_sums)[BlockSize / kWarpSize], float* row_scale_shared,
    float* row_inv_shared, float* row_zp_shared) {
  constexpr int kScalesFp32 = kDynamicInt8 ? 1 : 0;
  if constexpr (kUniformBits != 0) {
    Bf16SubbytePerChannelGemvBody<kUniformBits, Rows, BlockSize, false,
                                  OutputsPerBlock, SmemOutputs, kDynamicInt8,
                                  kIsFp32, kUseTileRanges>(
        member.activation, member.tile_ranges, member.num_tiles,
        member.packed_weights, member.scales, nullptr, 0.0f, 1.0f,
        member.output, input_size, member.output_size, member.output_stride,
        member.output_offset, first_output_channel, member.centered,
        member.output_fp32, kScalesFp32, warp_sums, nullptr, warp_min,
        warp_max, warp_row_sums, row_scale_shared, row_inv_shared,
        row_zp_shared);
  } else if (member.bit_width == 2) {
    Bf16SubbytePerChannelGemvBody<2, Rows, BlockSize, false, OutputsPerBlock,
                                  SmemOutputs, kDynamicInt8, kIsFp32,
                                  kUseTileRanges>(
        member.activation, member.tile_ranges, member.num_tiles,
        member.packed_weights, member.scales, nullptr, 0.0f, 1.0f,
        member.output, input_size, member.output_size, member.output_stride,
        member.output_offset, first_output_channel, member.centered,
        member.output_fp32, kScalesFp32, warp_sums, nullptr, warp_min,
        warp_max, warp_row_sums, row_scale_shared, row_inv_shared,
        row_zp_shared);
  } else if (member.bit_width == 4) {
    Bf16SubbytePerChannelGemvBody<4, Rows, BlockSize, false, OutputsPerBlock,
                                  SmemOutputs, kDynamicInt8, kIsFp32,
                                  kUseTileRanges>(
        member.activation, member.tile_ranges, member.num_tiles,
        member.packed_weights, member.scales, nullptr, 0.0f, 1.0f,
        member.output, input_size, member.output_size, member.output_stride,
        member.output_offset, first_output_channel, member.centered,
        member.output_fp32, kScalesFp32, warp_sums, nullptr, warp_min,
        warp_max, warp_row_sums, row_scale_shared, row_inv_shared,
        row_zp_shared);
  } else {
    Bf16SubbytePerChannelGemvBody<8, Rows, BlockSize, false, OutputsPerBlock,
                                  SmemOutputs, kDynamicInt8, kIsFp32,
                                  kUseTileRanges>(
        member.activation, member.tile_ranges, member.num_tiles,
        member.packed_weights, member.scales, nullptr, 0.0f, 1.0f,
        member.output, input_size, member.output_size, member.output_stride,
        member.output_offset, first_output_channel, member.centered,
        member.output_fp32, kScalesFp32, warp_sums, nullptr, warp_min,
        warp_max, warp_row_sums, row_scale_shared, row_inv_shared,
        row_zp_shared);
  }
}

template <int Rows, int BlockSize, int OutputsPerBlock>
__device__ __forceinline__ void DispatchPlainGroupMemberBits(
    const GroupMemberDesc& member, int input_size, int first_output_channel,
    float (*warp_sums)[kOutputsPerBlock][BlockSize / kWarpSize]) {
  DispatchGroupMemberBitsTyped<Rows, BlockSize, OutputsPerBlock,
                               kOutputsPerBlock, false, false, 0, 0>(
      member, input_size, first_output_channel, warp_sums, nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr);
}

template <int Rows, int BlockSize>
__global__ void Bf16SubbyteGroupGemvKernel(GroupLaunchArgs args) {
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  __shared__ float warp_sums[Rows][kOutputsPerBlock][kWarpsPerBlock];

  const int32_t block = static_cast<int32_t>(blockIdx.x);
  int32_t member_index = -1;
  for (int32_t i = 0; i < args.num_members; ++i) {
    if (block < args.members[i].first_block + args.members[i].num_blocks) {
      member_index = i;
      break;
    }
  }
  if (member_index < 0) {
    return;
  }
  const GroupMemberDesc& member = args.members[member_index];
  const int local_block = static_cast<int>(block - member.first_block);
  const int first_output_channel = local_block * member.outputs_per_block;

  if constexpr (Rows == 1) {
    switch (member.outputs_per_block) {
      case 1:
        DispatchPlainGroupMemberBits<Rows, BlockSize, 1>(
            member, args.input_size, first_output_channel, warp_sums);
        return;
      case 2:
        DispatchPlainGroupMemberBits<Rows, BlockSize, 2>(
            member, args.input_size, first_output_channel, warp_sums);
        return;
      case 4:
        DispatchPlainGroupMemberBits<Rows, BlockSize, 4>(
            member, args.input_size, first_output_channel, warp_sums);
        return;
      default:
        DispatchPlainGroupMemberBits<Rows, BlockSize, kOutputsPerBlock>(
            member, args.input_size, first_output_channel, warp_sums);
        return;
    }
  } else {
    DispatchPlainGroupMemberBits<Rows, BlockSize, kOutputsPerBlock>(
        member, args.input_size, first_output_channel, warp_sums);
  }
}

// Dynamic-INT8 group GEMV kernel specialized on OutputsPerBlock, activation
// kind (kActKind: 0 = all BF16, 1 = all FP32 with tile_ranges, 2 = mixed/no
// tile_ranges), and uniform bit width (2/4/8 or 0 for mixed) so every launch
// compiles with only the register footprint of its own body.
template <int Rows, int BlockSize, int OutputsPerBlock, int kActKind,
          int kUniformBits>
__global__ void Bf16SubbyteDynamicGroupGemvKernel(GroupLaunchArgs args) {
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  __shared__ float warp_sums[Rows][OutputsPerBlock][kWarpsPerBlock];
  __shared__ float warp_min[kActKind == 1 ? 1 : Rows][kWarpsPerBlock];
  __shared__ float warp_max[kActKind == 1 ? 1 : Rows][kWarpsPerBlock];
  __shared__ float warp_row_sums[Rows][kWarpsPerBlock];
  __shared__ float row_scale_shared[Rows > 1 ? Rows : 1];
  __shared__ float row_inv_shared[Rows > 1 ? Rows : 1];
  __shared__ float row_zp_shared[Rows > 1 ? Rows : 1];

  const int32_t block = static_cast<int32_t>(blockIdx.x);
  int32_t member_index = -1;
  for (int32_t i = 0; i < args.num_members; ++i) {
    if (block < args.members[i].first_block + args.members[i].num_blocks) {
      member_index = i;
      break;
    }
  }
  if (member_index < 0) {
    return;
  }
  const GroupMemberDesc& member = args.members[member_index];
  const int local_block = static_cast<int>(block - member.first_block);
  const int first_output_channel = local_block * OutputsPerBlock;

  if constexpr (kActKind == 0) {
    DispatchGroupMemberBitsTyped<Rows, BlockSize, OutputsPerBlock,
                                 OutputsPerBlock, true, false, 0, kUniformBits>(
        member, args.input_size, first_output_channel, warp_sums, warp_min,
        warp_max, warp_row_sums, row_scale_shared, row_inv_shared,
        row_zp_shared);
  } else if constexpr (kActKind == 1) {
    DispatchGroupMemberBitsTyped<Rows, BlockSize, OutputsPerBlock,
                                 OutputsPerBlock, true, true, 1, kUniformBits>(
        member, args.input_size, first_output_channel, warp_sums, warp_min,
        warp_max, warp_row_sums, row_scale_shared, row_inv_shared,
        row_zp_shared);
  } else {
    if (member.is_fp32 != 0) {
      DispatchGroupMemberBitsTyped<Rows, BlockSize, OutputsPerBlock,
                                   OutputsPerBlock, true, true, 2, 0>(
          member, args.input_size, first_output_channel, warp_sums, warp_min,
          warp_max, warp_row_sums, row_scale_shared, row_inv_shared,
          row_zp_shared);
    } else {
      DispatchGroupMemberBitsTyped<Rows, BlockSize, OutputsPerBlock,
                                   OutputsPerBlock, true, false, 0, 0>(
          member, args.input_size, first_output_channel, warp_sums, warp_min,
          warp_max, warp_row_sums, row_scale_shared, row_inv_shared,
          row_zp_shared);
    }
  }
}

// The fused norm's inputs: null norm_scale is the plain product.
struct Norm {
  const float* scale = nullptr;
  float eps = 0.0f;
  float multiplier = 1.0f;
};

template <int BitWidth, int Rows, int BlockSize, bool kNormed,
          int OutputsPerBlock = kOutputsPerBlock>
cudaError_t Launch(const __nv_bfloat16* activation,
                   const uint8_t* packed_weights, const void* scales,
                   const Norm& norm, void* output, int input_size,
                   int output_size, int output_fp32, int scales_fp32,
                   cudaStream_t stream) {
  const int blocks = (output_size + OutputsPerBlock - 1) / OutputsPerBlock;
  Bf16SubbytePerChannelGemvKernel<BitWidth, Rows, BlockSize, kNormed,
                                  OutputsPerBlock>
      <<<blocks, BlockSize, 0, stream>>>(activation, packed_weights, scales,
                                         norm.scale, norm.eps, norm.multiplier,
                                         output, input_size, output_size,
                                         output_fp32, scales_fp32);
  return cudaPeekAtLastError();
}

template <int BitWidth, int BlockSize, bool kNormed>
cudaError_t LaunchRows(const __nv_bfloat16* activation,
                       const uint8_t* packed_weights, const void* scales,
                       const Norm& norm, void* output, int rows, int input_size,
                       int output_size, int output_fp32, int scales_fp32,
                       cudaStream_t stream) {
  switch (rows) {
    case 1:
      switch (SelectOutputsPerBlock(rows, output_size)) {
        case 1:
          return Launch<BitWidth, 1, BlockSize, kNormed, 1>(
              activation, packed_weights, scales, norm, output, input_size,
              output_size, output_fp32, scales_fp32, stream);
        case 2:
          return Launch<BitWidth, 1, BlockSize, kNormed, 2>(
              activation, packed_weights, scales, norm, output, input_size,
              output_size, output_fp32, scales_fp32, stream);
        case 4:
          return Launch<BitWidth, 1, BlockSize, kNormed, 4>(
              activation, packed_weights, scales, norm, output, input_size,
              output_size, output_fp32, scales_fp32, stream);
        default:
          return Launch<BitWidth, 1, BlockSize, kNormed, kOutputsPerBlock>(
              activation, packed_weights, scales, norm, output, input_size,
              output_size, output_fp32, scales_fp32, stream);
      }
#define LITERT_NVIDIA_GEMV_ROWS_CASE(n)                                       \
  case n:                                                                     \
    return Launch<BitWidth, n, BlockSize, kNormed>(                           \
        activation, packed_weights, scales, norm, output, input_size,         \
        output_size, output_fp32, scales_fp32, stream);
      LITERT_NVIDIA_GEMV_ROWS_CASE(2)
      LITERT_NVIDIA_GEMV_ROWS_CASE(3)
      LITERT_NVIDIA_GEMV_ROWS_CASE(4)
      LITERT_NVIDIA_GEMV_ROWS_CASE(5)
      LITERT_NVIDIA_GEMV_ROWS_CASE(6)
      LITERT_NVIDIA_GEMV_ROWS_CASE(7)
      LITERT_NVIDIA_GEMV_ROWS_CASE(8)
#undef LITERT_NVIDIA_GEMV_ROWS_CASE
    default:
      return cudaErrorInvalidValue;
  }
}
static_assert(kLiteRtNvidiaSubbyteGemvMaxRows == 8,
              "LaunchRows instantiates rows 1 to 8");

bool InvalidArguments(const void* activation, const uint8_t* packed_weights,
                      const void* scales, void* output, int bit_width,
                      int rows, int input_size, int output_size) {
  return activation == nullptr || packed_weights == nullptr ||
         scales == nullptr || output == nullptr || input_size <= 0 ||
         input_size % 16 != 0 || output_size <= 0 || rows <= 0 ||
         rows > kLiteRtNvidiaSubbyteGemvMaxRows ||
         (bit_width != 2 && bit_width != 4 && bit_width != 8);
}

template <int BlockSize>
cudaError_t LaunchPlainGroupChunk(const GroupLaunchArgs& args, int total_blocks,
                                  int rows, cudaStream_t stream) {
  switch (rows) {
#define LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(n)                             \
  case n:                                                                 \
    Bf16SubbyteGroupGemvKernel<n, BlockSize>                              \
        <<<total_blocks, BlockSize, 0, stream>>>(args);                   \
    return cudaPeekAtLastError();
    LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(1)
    LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(2)
    LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(3)
    LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(4)
    LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(5)
    LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(6)
    LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(7)
    LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE(8)
#undef LITERT_NVIDIA_GROUP_GEMV_ROWS_CASE
    default:
      return cudaErrorInvalidValue;
  }
}

template <int BlockSize, int OutputsPerBlock, int kActKind>
cudaError_t LaunchDynamicGroupRow1Bits(const GroupLaunchArgs& args,
                                       int total_blocks, int uniform_bits,
                                       cudaStream_t stream) {
  if constexpr (kActKind == 2) {
    Bf16SubbyteDynamicGroupGemvKernel<1, BlockSize, OutputsPerBlock, 2, 0>
        <<<total_blocks, BlockSize, 0, stream>>>(args);
    return cudaPeekAtLastError();
  } else {
    switch (uniform_bits) {
      case 2:
        Bf16SubbyteDynamicGroupGemvKernel<1, BlockSize, OutputsPerBlock,
                                          kActKind, 2>
            <<<total_blocks, BlockSize, 0, stream>>>(args);
        return cudaPeekAtLastError();
      case 4:
        Bf16SubbyteDynamicGroupGemvKernel<1, BlockSize, OutputsPerBlock,
                                          kActKind, 4>
            <<<total_blocks, BlockSize, 0, stream>>>(args);
        return cudaPeekAtLastError();
      case 8:
        Bf16SubbyteDynamicGroupGemvKernel<1, BlockSize, OutputsPerBlock,
                                          kActKind, 8>
            <<<total_blocks, BlockSize, 0, stream>>>(args);
        return cudaPeekAtLastError();
      default:
        Bf16SubbyteDynamicGroupGemvKernel<1, BlockSize, OutputsPerBlock,
                                          kActKind, 0>
            <<<total_blocks, BlockSize, 0, stream>>>(args);
        return cudaPeekAtLastError();
    }
  }
}

template <int BlockSize, int OutputsPerBlock>
cudaError_t LaunchDynamicGroupRow1Act(const GroupLaunchArgs& args,
                                      int total_blocks, int act_kind,
                                      int uniform_bits, cudaStream_t stream) {
  switch (act_kind) {
    case 0:
      return LaunchDynamicGroupRow1Bits<BlockSize, OutputsPerBlock, 0>(
          args, total_blocks, uniform_bits, stream);
    case 1:
      return LaunchDynamicGroupRow1Bits<BlockSize, OutputsPerBlock, 1>(
          args, total_blocks, uniform_bits, stream);
    default:
      return LaunchDynamicGroupRow1Bits<BlockSize, OutputsPerBlock, 2>(
          args, total_blocks, 0, stream);
  }
}

template <int BlockSize, int Rows>
cudaError_t LaunchDynamicGroupMultiRow(const GroupLaunchArgs& args,
                                       int total_blocks, int act_kind,
                                       cudaStream_t stream) {
  switch (act_kind) {
    case 0:
      Bf16SubbyteDynamicGroupGemvKernel<Rows, BlockSize, kOutputsPerBlock, 0, 0>
          <<<total_blocks, BlockSize, 0, stream>>>(args);
      return cudaPeekAtLastError();
    case 1:
      Bf16SubbyteDynamicGroupGemvKernel<Rows, BlockSize, kOutputsPerBlock, 1, 0>
          <<<total_blocks, BlockSize, 0, stream>>>(args);
      return cudaPeekAtLastError();
    default:
      Bf16SubbyteDynamicGroupGemvKernel<Rows, BlockSize, kOutputsPerBlock, 2, 0>
          <<<total_blocks, BlockSize, 0, stream>>>(args);
      return cudaPeekAtLastError();
  }
}

template <int BlockSize>
cudaError_t LaunchDynamicGroupChunk(const GroupLaunchArgs& args,
                                    int total_blocks, int rows, int opb,
                                    int act_kind, int uniform_bits,
                                    cudaStream_t stream) {
  if (rows == 1) {
    switch (opb) {
      case 1:
        return LaunchDynamicGroupRow1Act<BlockSize, 1>(
            args, total_blocks, act_kind, uniform_bits, stream);
      case 2:
        return LaunchDynamicGroupRow1Act<BlockSize, 2>(
            args, total_blocks, act_kind, uniform_bits, stream);
      case 4:
        return LaunchDynamicGroupRow1Act<BlockSize, 4>(
            args, total_blocks, act_kind, uniform_bits, stream);
      default:
        return LaunchDynamicGroupRow1Act<BlockSize, kOutputsPerBlock>(
            args, total_blocks, act_kind, uniform_bits, stream);
    }
  }
  switch (rows) {
#define LITERT_NVIDIA_DYN_GROUP_ROWS_CASE(n)                             \
  case n:                                                                \
    return LaunchDynamicGroupMultiRow<BlockSize, n>(args, total_blocks,  \
                                                    act_kind, stream);
    LITERT_NVIDIA_DYN_GROUP_ROWS_CASE(2)
    LITERT_NVIDIA_DYN_GROUP_ROWS_CASE(3)
    LITERT_NVIDIA_DYN_GROUP_ROWS_CASE(4)
    LITERT_NVIDIA_DYN_GROUP_ROWS_CASE(5)
    LITERT_NVIDIA_DYN_GROUP_ROWS_CASE(6)
    LITERT_NVIDIA_DYN_GROUP_ROWS_CASE(7)
    LITERT_NVIDIA_DYN_GROUP_ROWS_CASE(8)
#undef LITERT_NVIDIA_DYN_GROUP_ROWS_CASE
    default:
      return cudaErrorInvalidValue;
  }
}

bool ValidateGroupMember(const LiteRtNvidiaSubbyteGemvGroupMember& m) {
  if (m.activation == nullptr || m.packed_weights == nullptr ||
      m.scales == nullptr || m.output == nullptr) {
    return false;
  }
  if (m.bit_width != 2 && m.bit_width != 4 && m.bit_width != 8) {
    return false;
  }
  if (m.output_fp32 != 0 && m.output_fp32 != 1) {
    return false;
  }
  if (m.output_size <= 0 || m.output_offset < 0 ||
      static_cast<int64_t>(m.output_stride) <
          static_cast<int64_t>(m.output_offset) + m.output_size) {
    return false;
  }
  if (m.act_mode == kLiteRtNvidiaSubbyteGemvActBf16Plain) {
    return m.centered == 0 && m.tile_ranges == nullptr && m.num_tiles == 0;
  }
  if (m.act_mode == kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8) {
    return (m.centered == 0 || m.centered == 1) && m.tile_ranges == nullptr &&
           m.num_tiles == 0;
  }
  if (m.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8) {
    if (m.centered != 0 && m.centered != 1) {
      return false;
    }
    if (m.num_tiles < 0) {
      return false;
    }
    return m.num_tiles == 0 ? (m.tile_ranges == nullptr)
                            : (m.tile_ranges != nullptr);
  }
  return false;
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int2PerChannelGemv(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int input_size, int output_size, cudaStream_t stream) {
  return LiteRtNvidiaLaunchBf16SubbytePerChannelGemv(
      activation, packed_weights, scales, output, /*bit_width=*/2, input_size,
      output_size, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemv(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int bit_width, int input_size, int output_size,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
      activation, packed_weights, scales, output, bit_width, /*rows=*/1,
      input_size, output_size, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* output, int bit_width, int rows, int input_size, int output_size,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
      activation, packed_weights, scales, /*norm_scale=*/nullptr,
      /*norm_eps=*/0.0f, /*norm_multiplier=*/1.0f, output, bit_width, rows,
      input_size, output_size, /*output_fp32=*/0, /*scales_fp32=*/0, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int bit_width, int rows, int input_size, int output_size,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
      activation, packed_weights, scales, norm_scale, norm_eps, norm_multiplier,
      output, bit_width, rows, input_size, output_size, /*output_fp32=*/0,
      /*scales_fp32=*/0, stream);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsEx(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int bit_width, int rows, int input_size, int output_size,
    int output_fp32, int scales_fp32, cudaStream_t stream) {
  // uint32_t weight loads require a 16-value row stride.
  if (InvalidArguments(activation, packed_weights, scales, output, bit_width,
                       rows, input_size, output_size) ||
      (output_fp32 != 0 && output_fp32 != 1) ||
      (scales_fp32 != 0 && scales_fp32 != 1)) {
    return cudaErrorInvalidValue;
  }
  const auto* typed_activation = static_cast<const __nv_bfloat16*>(activation);
  if (norm_scale != nullptr) {
    // The fused norm is instantiated for INT4 weights.
    if (bit_width != 4 || norm_eps < 0.0f) {
      return cudaErrorInvalidValue;
    }
    const Norm norm{norm_scale, norm_eps, norm_multiplier};
    if (input_size >= kLongInputThreshold) {
      return LaunchRows<4, 256, true>(typed_activation, packed_weights, scales,
                                      norm, output, rows, input_size,
                                      output_size, output_fp32, scales_fp32,
                                      stream);
    }
    return LaunchRows<4, 128, true>(typed_activation, packed_weights, scales,
                                    norm, output, rows, input_size, output_size,
                                    output_fp32, scales_fp32, stream);
  }
  const Norm norm;
  if (input_size >= kLongInputThreshold) {
    switch (bit_width) {
      case 2:
        return LaunchRows<2, 256, false>(
            typed_activation, packed_weights, scales, norm, output, rows,
            input_size, output_size, output_fp32, scales_fp32, stream);
      case 4:
        return LaunchRows<4, 256, false>(
            typed_activation, packed_weights, scales, norm, output, rows,
            input_size, output_size, output_fp32, scales_fp32, stream);
      default:
        return LaunchRows<8, 256, false>(
            typed_activation, packed_weights, scales, norm, output, rows,
            input_size, output_size, output_fp32, scales_fp32, stream);
    }
  }
  switch (bit_width) {
    case 2:
      return LaunchRows<2, 128, false>(typed_activation, packed_weights, scales,
                                       norm, output, rows, input_size,
                                       output_size, output_fp32, scales_fp32,
                                       stream);
    case 4:
      return LaunchRows<4, 128, false>(typed_activation, packed_weights, scales,
                                       norm, output, rows, input_size,
                                       output_size, output_fp32, scales_fp32,
                                       stream);
    default:
      return LaunchRows<8, 128, false>(typed_activation, packed_weights, scales,
                                       norm, output, rows, input_size,
                                       output_size, output_fp32, scales_fp32,
                                       stream);
  }
}

extern "C" void LiteRtNvidiaSetSubbyteGemvAdaptiveTiles(int32_t enabled) {
  subbyte_gemv_adaptive_tiles.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetSubbyteGemvOutputsPerBlock(
    int32_t outputs_per_block) {
  subbyte_gemv_forced_outputs_per_block.store(outputs_per_block,
                                              std::memory_order_relaxed);
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
    const LiteRtNvidiaSubbyteGemvGroupMember* members, int num_members,
    int rows, int input_size, cudaStream_t stream) {
  if (members == nullptr || num_members <= 0 || rows <= 0 ||
      rows > kLiteRtNvidiaSubbyteGemvMaxRows || input_size <= 0 ||
      input_size % 16 != 0) {
    return cudaErrorInvalidValue;
  }
  for (int i = 0; i < num_members; ++i) {
    if (!ValidateGroupMember(members[i])) {
      return cudaErrorInvalidValue;
    }
  }

  int base = 0;
  while (base < num_members) {
    const bool is_dynamic =
        members[base].act_mode != kLiteRtNvidiaSubbyteGemvActBf16Plain;
    int chunk = 0;
    while (base + chunk < num_members &&
           chunk < kLiteRtNvidiaSubbyteGemvGroupMaxMembers &&
           (members[base + chunk].act_mode !=
            kLiteRtNvidiaSubbyteGemvActBf16Plain) == is_dynamic) {
      ++chunk;
    }
    GroupLaunchArgs args = {};
    args.num_members = chunk;
    args.input_size = input_size;
    int64_t chunk_total_outputs = 0;
    for (int i = 0; i < chunk; ++i) {
      chunk_total_outputs += members[base + i].output_size;
    }
    const int32_t dyn_opb =
        is_dynamic
            ? SelectDynamicGroupOutputsPerBlock(rows, chunk_total_outputs)
            : 0;
    bool all_bf16 = is_dynamic;
    bool all_fp32_tiled = is_dynamic;
    int uniform_bits = members[base].bit_width;
    int64_t total_blocks = 0;
    for (int i = 0; i < chunk; ++i) {
      const LiteRtNvidiaSubbyteGemvGroupMember& src = members[base + i];
      if (src.bit_width != uniform_bits) {
        uniform_bits = 0;
      }
      if (src.act_mode != kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8) {
        all_bf16 = false;
      }
      if (src.act_mode != kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8 ||
          src.num_tiles <= 0) {
        all_fp32_tiled = false;
      }
      const int32_t opb =
          is_dynamic ? dyn_opb : SelectOutputsPerBlock(rows, src.output_size);
      const int32_t num_blocks = (src.output_size + opb - 1) / opb;
      if (total_blocks + num_blocks > std::numeric_limits<int32_t>::max()) {
        return cudaErrorInvalidValue;
      }
      GroupMemberDesc& dst = args.members[i];
      dst.activation = src.activation;
      dst.tile_ranges = src.tile_ranges;
      dst.packed_weights = src.packed_weights;
      dst.scales = src.scales;
      dst.output = src.output;
      dst.num_tiles = src.num_tiles;
      dst.is_fp32 =
          src.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8 ? 1 : 0;
      dst.centered = src.centered;
      dst.output_fp32 = src.output_fp32;
      dst.bit_width = src.bit_width;
      dst.output_size = src.output_size;
      dst.output_stride = src.output_stride;
      dst.output_offset = src.output_offset;
      dst.first_block = static_cast<int32_t>(total_blocks);
      dst.num_blocks = num_blocks;
      dst.outputs_per_block = opb;
      total_blocks += num_blocks;
    }
    cudaError_t status = cudaSuccess;
    if (is_dynamic) {
      const int act_kind = all_bf16 ? 0 : (all_fp32_tiled ? 1 : 2);
      status =
          input_size >= kLongInputThreshold
              ? LaunchDynamicGroupChunk<256>(
                    args, static_cast<int>(total_blocks), rows, dyn_opb,
                    act_kind, uniform_bits, stream)
              : LaunchDynamicGroupChunk<128>(
                    args, static_cast<int>(total_blocks), rows, dyn_opb,
                    act_kind, uniform_bits, stream);
    } else {
      status = input_size >= kLongInputThreshold
                   ? LaunchPlainGroupChunk<256>(
                         args, static_cast<int>(total_blocks), rows, stream)
                   : LaunchPlainGroupChunk<128>(
                         args, static_cast<int>(total_blocks), rows, stream);
    }
    if (status != cudaSuccess) {
      return status;
    }
    base += chunk;
  }
  return cudaSuccess;
}
