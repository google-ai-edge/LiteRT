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
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "litert/vendors/nvidia/trtllm/int2_gemv.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation.cuh"

namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullWarpMask = 0xffffffffu;
constexpr int kOutputsPerBlock = 8;
constexpr int kLongInputThreshold = 4096;

std::atomic<int> subbyte_gemv_adaptive_tiles{-1};
std::atomic<int> subbyte_gemv_forced_outputs_per_block{0};
std::atomic<int> subbyte_gemv_flat{-1};

// The one-launch rotated group (LiteRtNvidiaLaunchRotatedGroupFused): forced
// on or off by a test (< 0: the environment), and its debug knobs (< 0 polls:
// the default).
std::atomic<int> rotated_group_fused{-1};
std::atomic<int32_t> rotated_group_fused_help_after{-1};
std::atomic<uint32_t> rotated_group_fused_skip_tiles{0};
std::atomic<int> rotated_group_inline{-1};

bool RotatedGroupFusedEnabled() {
  const int forced = rotated_group_fused.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value =
        std::getenv("LITERT_NVIDIA_ROTATED_GROUP_FUSED_LAUNCH");
    return value == nullptr || std::strcmp(value, "0") != 0;
  }();
  return from_environment;
}

bool RotatedGroupInlineEnabled() {
  const int forced = rotated_group_inline.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_ROTATED_GROUP_INLINE");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return from_environment;
}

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

bool SubbyteGemvFlatEnabled() {
  const int forced = subbyte_gemv_flat.load(std::memory_order_relaxed);
  if (forced >= 0) {
    return forced != 0;
  }
  static const bool from_environment = [] {
    const char* value = std::getenv("LITERT_NVIDIA_SUBBYTE_GEMV_FLAT");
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
//   3 = the caller staged the FP32 activation row in shared memory (16-byte
//       aligned `activation`) and placed the row's quantizer parameters in
//       row_scale_shared[0], row_inv_shared[0] and row_zp_shared[0]
//       (Rows == 1, FP32 activation): used by RotatedGroupFusedKernel
// kCoherent (FP32 activations only): the activation was written by other CTAs
// of this launch and is loaded with __ldcg instead of __ldg.
template <int BitWidth, int Rows, int BlockSize, bool kNormed,
          int OutputsPerBlock, int SmemOutputs, bool kDynamicInt8 = false,
          bool kIsFp32 = false, int kUseTileRanges = 0, bool kCoherent = false,
          bool kHasPreloadedWeights = false>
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
    float* row_inv_shared, float* row_zp_shared,
    const uint32_t* preloaded_weights = nullptr) {
  static_assert(!kCoherent || (kDynamicInt8 && kIsFp32),
                "kCoherent covers the FP32 dynamic-INT8 activation loads");
  static_assert(kUseTileRanges != 3 || (kDynamicInt8 && kIsFp32 && Rows == 1),
                "given quantizer parameters are those of one FP32 row");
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
  // When kUseTileRanges == 3 or kHasPreloadedWeights is true, the caller either
  // already ran the quantizer or already hoisted iteration-0 weights.
  uint32_t first_weights[(kUseTileRanges == 3 || kHasPreloadedWeights)
                             ? 1
                             : OutputsPerBlock] = {};
  if constexpr (kDynamicInt8 && kUseTileRanges != 3 && !kHasPreloadedWeights) {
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
    if constexpr (kUseTileRanges == 3) {
      row_scale0 = row_scale_shared[0];
      row_inv0 = row_inv_shared[0];
      row_zp0 = row_zp_shared[0];
    }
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
              const float4 v = LoadFp32Activation<kCoherent>(p4 + k);
              rmin = fminf(rmin, fminf(v.x, v.z));
              rmax = fmaxf(rmax, fmaxf(v.y, v.w));
            }
          } else {
#pragma unroll
            for (int k = 0; k < kLiteRtNvidiaSubbyteGemvTileRangePad; ++k) {
              rmin = fminf(rmin, LoadFp32Activation<kCoherent>(p + 2 * k));
              rmax = fmaxf(rmax, LoadFp32Activation<kCoherent>(p + 2 * k + 1));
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
                const float4 v = LoadFp32Activation<kCoherent>(p4 + k);
                rmin = fminf(rmin, fminf(v.x, v.z));
                rmax = fmaxf(rmax, fmaxf(v.y, v.w));
              }
            } else {
#pragma unroll
              for (int k = 0; k < kLiteRtNvidiaSubbyteGemvTileRangePad; ++k) {
                rmin = fminf(rmin, LoadFp32Activation<kCoherent>(p + 2 * k));
                rmax =
                    fmaxf(rmax, LoadFp32Activation<kCoherent>(p + 2 * k + 1));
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
    } else if constexpr (kUseTileRanges != 1 && kUseTileRanges != 3) {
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
    if constexpr (kHasPreloadedWeights) {
      // Caller guarantees packed_words_per_row <= BlockSize (single step).
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        weights[row] = preloaded_weights[row];
      }
    } else if constexpr (kDynamicInt8 && kUseTileRanges != 3) {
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
          if constexpr (kUseTileRanges == 3) {
            const auto* pairs = reinterpret_cast<const float2*>(
                static_cast<const float*>(activation) +
                packed_word * kWeightsPerWord);
            raw = pairs[pair_index];
          } else if constexpr (kIsFp32) {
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
    if constexpr (kHasPreloadedWeights) {
      break;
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
          int kUniformBits = 0, bool kCoherent = false,
          bool kHasPreloadedWeights = false>
__device__ __forceinline__ void DispatchGroupMemberBitsTyped(
    const GroupMemberDesc& member, int input_size, int first_output_channel,
    float (*warp_sums)[SmemOutputs][BlockSize / kWarpSize],
    float (*warp_min)[BlockSize / kWarpSize],
    float (*warp_max)[BlockSize / kWarpSize],
    float (*warp_row_sums)[BlockSize / kWarpSize], float* row_scale_shared,
    float* row_inv_shared, float* row_zp_shared,
    const void* activation_override = nullptr,
    const uint32_t* preloaded_weights = nullptr) {
  constexpr int kScalesFp32 = kDynamicInt8 ? 1 : 0;
  const void* act =
      kUseTileRanges == 3 ? activation_override : member.activation;
  if constexpr (kUniformBits != 0) {
    Bf16SubbytePerChannelGemvBody<kUniformBits, Rows, BlockSize, false,
                                  OutputsPerBlock, SmemOutputs, kDynamicInt8,
                                  kIsFp32, kUseTileRanges, kCoherent,
                                  kHasPreloadedWeights>(
        act, member.tile_ranges, member.num_tiles, member.packed_weights,
        member.scales, nullptr, 0.0f, 1.0f, member.output, input_size,
        member.output_size, member.output_stride, member.output_offset,
        first_output_channel, member.centered, member.output_fp32, kScalesFp32,
        warp_sums, nullptr, warp_min, warp_max, warp_row_sums, row_scale_shared,
        row_inv_shared, row_zp_shared, preloaded_weights);
  } else if (member.bit_width == 2) {
    Bf16SubbytePerChannelGemvBody<2, Rows, BlockSize, false, OutputsPerBlock,
                                  SmemOutputs, kDynamicInt8, kIsFp32,
                                  kUseTileRanges, kCoherent,
                                  kHasPreloadedWeights>(
        act, member.tile_ranges, member.num_tiles, member.packed_weights,
        member.scales, nullptr, 0.0f, 1.0f, member.output, input_size,
        member.output_size, member.output_stride, member.output_offset,
        first_output_channel, member.centered, member.output_fp32, kScalesFp32,
        warp_sums, nullptr, warp_min, warp_max, warp_row_sums, row_scale_shared,
        row_inv_shared, row_zp_shared, preloaded_weights);
  } else if (member.bit_width == 4) {
    Bf16SubbytePerChannelGemvBody<4, Rows, BlockSize, false, OutputsPerBlock,
                                  SmemOutputs, kDynamicInt8, kIsFp32,
                                  kUseTileRanges, kCoherent,
                                  kHasPreloadedWeights>(
        act, member.tile_ranges, member.num_tiles, member.packed_weights,
        member.scales, nullptr, 0.0f, 1.0f, member.output, input_size,
        member.output_size, member.output_stride, member.output_offset,
        first_output_channel, member.centered, member.output_fp32, kScalesFp32,
        warp_sums, nullptr, warp_min, warp_max, warp_row_sums, row_scale_shared,
        row_inv_shared, row_zp_shared, preloaded_weights);
  } else {
    Bf16SubbytePerChannelGemvBody<8, Rows, BlockSize, false, OutputsPerBlock,
                                  SmemOutputs, kDynamicInt8, kIsFp32,
                                  kUseTileRanges, kCoherent,
                                  kHasPreloadedWeights>(
        act, member.tile_ranges, member.num_tiles, member.packed_weights,
        member.scales, nullptr, 0.0f, 1.0f, member.output, input_size,
        member.output_size, member.output_stride, member.output_offset,
        first_output_channel, member.centered, member.output_fp32, kScalesFp32,
        warp_sums, nullptr, warp_min, warp_max, warp_row_sums, row_scale_shared,
        row_inv_shared, row_zp_shared, preloaded_weights);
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

constexpr int kFlatMaxTotalBlocks = 256;

__host__ __device__ constexpr int FlatMaxSteps(int bit_width) {
  return bit_width == 8 ? 8 : (bit_width == 4 ? 4 : (bit_width == 2 ? 2 : 0));
}

__device__ __forceinline__ uint32_t LoadWeightWord(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __ldg(ptr);
#else
  return *ptr;
#endif
}

__device__ __forceinline__ float2 UnpackBf16Pair(uint32_t bits) {
  return make_float2(__uint_as_float(bits << 16),
                     __uint_as_float(bits & 0xffff0000u));
}

// Flat K-unrolled single-row dynamic-INT8 group GEMV body. Issues all weight,
// activation, and scale loads up front before the quantizer and product phases
// so tiny low-CTA launches overlap all memory round trips instead of taking
// serial load round trips per loop step. Every arithmetic operation and
// reduction executes in the exact same order as Bf16SubbytePerChannelGemvBody,
// so outputs are bit-identical.
template <int BitWidth, int BlockSize, int OutputsPerBlock, bool kIsFp32>
__device__ __forceinline__ void Bf16SubbyteDynamicGroupGemvFlatBody(
    const void* __restrict__ activation, const float* __restrict__ tile_ranges,
    int num_tiles, const uint8_t* __restrict__ packed_weights,
    const void* __restrict__ scales, void* __restrict__ output, int input_size,
    int output_size, int output_offset, int first_output_channel, int centered,
    int output_fp32,
    float (*warp_sums)[OutputsPerBlock][BlockSize / kWarpSize],
    float (*warp_min)[BlockSize / kWarpSize],
    float (*warp_max)[BlockSize / kWarpSize],
    float (*warp_row_sums)[BlockSize / kWarpSize]) {
  static_assert(OutputsPerBlock == 1 || OutputsPerBlock == 2,
                "Flat dynamic-INT8 group GEMV supports 1 or 2 outputs/block");
  static_assert(BitWidth == 2 || BitWidth == 4 || BitWidth == 8,
                "Flat dynamic-INT8 group GEMV supports 2, 4, or 8 bits");
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarpSize;
  const int warp = tid / kWarpSize;
  if (first_output_channel >= output_size) {
    return;
  }

  constexpr int kWeightsPerWord = 32 / BitWidth;
  constexpr int kPairsPerWord = kWeightsPerWord / 2;
  constexpr int kMaxSteps = FlatMaxSteps(BitWidth);
  constexpr uint32_t kMask = (1u << BitWidth) - 1;
  constexpr uint32_t kSignBit = 1u << (BitWidth - 1);
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  const int packed_words_per_row = input_size / kWeightsPerWord;

  const uint32_t* weight_ptrs[OutputsPerBlock];
#pragma unroll
  for (int row = 0; row < OutputsPerBlock; ++row) {
    const int output_channel = first_output_channel + row;
    weight_ptrs[row] =
        (output_channel < output_size)
            ? reinterpret_cast<const uint32_t*>(
                  packed_weights +
                  static_cast<int64_t>(output_channel) * input_size * BitWidth /
                      8)
            : nullptr;
  }

  // Phase A: issue all activation, weight, and per-channel scale loads up
  // front in straight-line predicated code (no loop-exit branches between
  // loads) so every memory request overlaps in flight. For BF16 activations,
  // issue activations first since Phase B consumes them before weights.
  float channel_scale = 0.0f;
  if (warp == 0 && lane < OutputsPerBlock) {
    const int output_channel = first_output_channel + lane;
    if (output_channel < output_size) {
      channel_scale =
          __ldg(static_cast<const float*>(scales) + output_channel);
    }
  }

  uint32_t raw_bf16[kIsFp32 ? 1 : kMaxSteps][kIsFp32 ? 1 : kPairsPerWord];
  float2 raw_fp32[kIsFp32 ? kMaxSteps : 1][kIsFp32 ? kPairsPerWord : 1];
  uint32_t weights[kMaxSteps][OutputsPerBlock];

  if constexpr (!kIsFp32) {
    constexpr uintptr_t kBf16VecAlignMask = BitWidth == 8 ? 7u : 15u;
    const bool bf16_aligned_vec =
        (reinterpret_cast<uintptr_t>(activation) & kBf16VecAlignMask) == 0u;
    if (bf16_aligned_vec) {
#pragma unroll
      for (int step = 0; step < kMaxSteps; ++step) {
        const int packed_word = tid + step * BlockSize;
        if (packed_word < packed_words_per_row) {
          const int64_t word_base =
              static_cast<int64_t>(packed_word) * kWeightsPerWord;
          const __nv_bfloat16* ptr =
              static_cast<const __nv_bfloat16*>(activation) + word_base;
          if constexpr (BitWidth == 8) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr));
            raw_bf16[step][0] = v.x;
            raw_bf16[step][1] = v.y;
          } else if constexpr (BitWidth == 4) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr));
            raw_bf16[step][0] = v.x;
            raw_bf16[step][1] = v.y;
            raw_bf16[step][2] = v.z;
            raw_bf16[step][3] = v.w;
          } else {
            const auto* vecs = reinterpret_cast<const uint4*>(ptr);
            const uint4 v0 = __ldg(vecs + 0);
            const uint4 v1 = __ldg(vecs + 1);
            raw_bf16[step][0] = v0.x;
            raw_bf16[step][1] = v0.y;
            raw_bf16[step][2] = v0.z;
            raw_bf16[step][3] = v0.w;
            raw_bf16[step][4] = v1.x;
            raw_bf16[step][5] = v1.y;
            raw_bf16[step][6] = v1.z;
            raw_bf16[step][7] = v1.w;
          }
        }
      }
    } else {
#pragma unroll
      for (int step = 0; step < kMaxSteps; ++step) {
        const int packed_word = tid + step * BlockSize;
        if (packed_word < packed_words_per_row) {
          const int64_t word_base =
              static_cast<int64_t>(packed_word) * kWeightsPerWord;
          const auto* pairs = reinterpret_cast<const uint32_t*>(
              static_cast<const __nv_bfloat16*>(activation) + word_base);
#pragma unroll
          for (int p = 0; p < kPairsPerWord; ++p) {
            raw_bf16[step][p] = __ldg(pairs + p);
          }
        }
      }
    }
  }

#pragma unroll
  for (int step = 0; step < kMaxSteps; ++step) {
    const int packed_word = tid + step * BlockSize;
    if (packed_word < packed_words_per_row) {
      weights[step][0] = LoadWeightWord(weight_ptrs[0] + packed_word);
      if constexpr (OutputsPerBlock == 2) {
        weights[step][1] = weight_ptrs[1] != nullptr
                               ? LoadWeightWord(weight_ptrs[1] + packed_word)
                               : 0u;
      }
    }
  }

  if constexpr (kIsFp32) {
    const bool fp32_aligned16 =
        (reinterpret_cast<uintptr_t>(activation) & 15u) == 0u;
    const bool fp32_aligned8 =
        (reinterpret_cast<uintptr_t>(activation) & 7u) == 0u;
    if (fp32_aligned16) {
#pragma unroll
      for (int step = 0; step < kMaxSteps; ++step) {
        const int packed_word = tid + step * BlockSize;
        if (packed_word < packed_words_per_row) {
          const int64_t word_base =
              static_cast<int64_t>(packed_word) * kWeightsPerWord;
          const auto* quads = reinterpret_cast<const float4*>(
              static_cast<const float*>(activation) + word_base);
#pragma unroll
          for (int q = 0; q < kPairsPerWord / 2; ++q) {
            const float4 v = __ldg(quads + q);
            raw_fp32[step][2 * q] = make_float2(v.x, v.y);
            raw_fp32[step][2 * q + 1] = make_float2(v.z, v.w);
          }
        }
      }
    } else if (fp32_aligned8) {
#pragma unroll
      for (int step = 0; step < kMaxSteps; ++step) {
        const int packed_word = tid + step * BlockSize;
        if (packed_word < packed_words_per_row) {
          const int64_t word_base =
              static_cast<int64_t>(packed_word) * kWeightsPerWord;
          const auto* pairs = reinterpret_cast<const float2*>(
              static_cast<const float*>(activation) + word_base);
#pragma unroll
          for (int p = 0; p < kPairsPerWord; ++p) {
            raw_fp32[step][p] = __ldg(pairs + p);
          }
        }
      }
    } else {
#pragma unroll
      for (int step = 0; step < kMaxSteps; ++step) {
        const int packed_word = tid + step * BlockSize;
        if (packed_word < packed_words_per_row) {
          const int64_t word_base =
              static_cast<int64_t>(packed_word) * kWeightsPerWord;
          const float* ptr = static_cast<const float*>(activation) + word_base;
#pragma unroll
          for (int p = 0; p < kPairsPerWord; ++p) {
            raw_fp32[step][p] =
                make_float2(__ldg(ptr + 2 * p), __ldg(ptr + 2 * p + 1));
          }
        }
      }
    }
  }

  // Phase B: quantizer (exact same reduction and formulas as the looped body).
  float row_scale0 = 0.0f;
  float row_inv0 = 0.0f;
  float row_zp0 = 0.0f;
  if constexpr (kIsFp32) {
    const int padded_tiles =
        (num_tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
        ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
    const bool ranges_aligned16 =
        (reinterpret_cast<uintptr_t>(tile_ranges) & 15u) == 0u;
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
    float t_min = 0.0f;
    float t_max = 0.0f;
#pragma unroll
    for (int step = 0; step < kMaxSteps; ++step) {
      const int packed_word = tid + step * BlockSize;
      if (packed_word < packed_words_per_row) {
#pragma unroll
        for (int pair_index = 0; pair_index < kPairsPerWord; ++pair_index) {
          const float2 v = UnpackBf16Pair(raw_bf16[step][pair_index]);
          t_min = fminf(t_min, fminf(v.x, v.y));
          t_max = fmaxf(t_max, fmaxf(v.x, v.y));
        }
      }
    }
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
      t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
      t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
    }
    if (lane == 0) {
      warp_min[0][warp] = t_min;
      warp_max[0][warp] = t_max;
    }
    __syncthreads();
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
  }

  // Phase C: product in exact looped order (step ascending, pair ascending,
  // row inner); invalid steps are skipped.
  float accumulators[OutputsPerBlock] = {};
  float row_sum = 0.0f;
#pragma unroll
  for (int step = 0; step < kMaxSteps; ++step) {
    const int packed_word = tid + step * BlockSize;
    if (packed_word >= packed_words_per_row) {
      break;
    }
#pragma unroll
    for (int pair_index = 0; pair_index < kPairsPerWord; ++pair_index) {
      float2 raw;
      if constexpr (kIsFp32) {
        raw = raw_fp32[step][pair_index];
      } else {
        raw = UnpackBf16Pair(raw_bf16[step][pair_index]);
      }
      if (centered != 0) {
        row_sum = __fadd_rn(row_sum, raw.x);
        row_sum = __fadd_rn(row_sum, raw.y);
      }
      const float qx = __fsub_rn(
          ClampInt8(RoundHalfToEven(fmaf(raw.x, row_inv0, row_zp0))), row_zp0);
      const float qy = __fsub_rn(
          ClampInt8(RoundHalfToEven(fmaf(raw.y, row_inv0, row_zp0))), row_zp0);
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        const uint32_t bits0 = weights[step][row] & kMask;
        const float weight0 = static_cast<float>(
            static_cast<int>((bits0 ^ kSignBit) - kSignBit));
        weights[step][row] >>= BitWidth;
        const uint32_t bits1 = weights[step][row] & kMask;
        const float weight1 = static_cast<float>(
            static_cast<int>((bits1 ^ kSignBit) - kSignBit));
        weights[step][row] >>= BitWidth;
        accumulators[row] = fmaf(qx, weight0, accumulators[row]);
        accumulators[row] = fmaf(qy, weight1, accumulators[row]);
      }
    }
  }

  // Phase D: reduction and epilogue (unchanged statements and order).
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int row = 0; row < OutputsPerBlock; ++row) {
      const float peer =
          __shfl_down_sync(kFullWarpMask, accumulators[row], offset);
      accumulators[row] = __fadd_rn(accumulators[row], peer);
    }
    if (centered != 0) {
      row_sum =
          __fadd_rn(row_sum, __shfl_down_sync(kFullWarpMask, row_sum, offset));
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int row = 0; row < OutputsPerBlock; ++row) {
      warp_sums[0][row][warp] = accumulators[row];
    }
    if (centered != 0) {
      warp_row_sums[0][warp] = row_sum;
    }
  }
  __syncthreads();

  if (warp == 0 && lane < OutputsPerBlock) {
    const int output_channel = first_output_channel + lane;
    if (output_channel < output_size) {
      float accumulator = 0.0f;
#pragma unroll
      for (int source_warp = 0; source_warp < kWarpsPerBlock; ++source_warp) {
        accumulator = __fadd_rn(accumulator, warp_sums[0][lane][source_warp]);
      }
      float value = __fmul_rn(__fmul_rn(accumulator, row_scale0), channel_scale);
      if (centered != 0) {
        float total_row_sum = 0.0f;
#pragma unroll
        for (int source_warp = 0; source_warp < kWarpsPerBlock; ++source_warp) {
          total_row_sum =
              __fadd_rn(total_row_sum, warp_row_sums[0][source_warp]);
        }
        value = fmaf(__fmul_rn(0.5f, channel_scale), total_row_sum, value);
      }
      const int64_t out_index =
          static_cast<int64_t>(output_offset) + output_channel;
      if (output_fp32 != 0) {
        static_cast<float*>(output)[out_index] = value;
      } else {
        static_cast<__nv_bfloat16*>(output)[out_index] =
            __float2bfloat16_rn(value);
      }
    }
  }
}

template <int BlockSize, int OutputsPerBlock, int kActKind, int kUniformBits>
__global__ void Bf16SubbyteDynamicGroupGemvFlatKernel(GroupLaunchArgs args) {
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  __shared__ float warp_sums[1][OutputsPerBlock][kWarpsPerBlock];
  __shared__ float warp_min[1][kWarpsPerBlock];
  __shared__ float warp_max[1][kWarpsPerBlock];
  __shared__ float warp_row_sums[1][kWarpsPerBlock];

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

  Bf16SubbyteDynamicGroupGemvFlatBody<kUniformBits, BlockSize, OutputsPerBlock,
                                      kActKind == 1>(
      member.activation, member.tile_ranges, member.num_tiles,
      member.packed_weights, member.scales, member.output, args.input_size,
      member.output_size, member.output_offset, first_output_channel,
      member.centered, member.output_fp32, warp_sums,
      kActKind == 1 ? nullptr : warp_min, kActKind == 1 ? nullptr : warp_max,
      warp_row_sums);
}

// ---------------------------------------------------------------------------
// One launch per rotated group: the column-tiled rotation of the group's keys
// (rotated_linear_rotation_tile.inc) and the dynamic-INT8 group GEMV over the
// rotated rows in one unified persistent grid of max(T, min(B, resident_cap))
// CTAs.
//
// Phase 1: CTAs [0, T) each compute one column tile of one key's rotated row
// and its (min, max), fence, and set bit t of the done mask. Every CTA with
// GEMV work ([0, min(grid, B))) then waits for the mask to be full.
// Phase 2: CTAs [0, min(grid, B)) loop over GEMV blocks strided by gridDim.x,
// staging each distinct key's rotated FP32 row into dynamic shared memory via
// coalesced float4 __ldcg loads and reducing its tile_ranges once per key, then
// running today's dynamic-INT8 body.
//
// A block never waits for a CTA that is not running. After `help_after`
// polls it computes a missing tile itself and polls again: the same
// statements on the same input store the same bits as the tile's own CTA,
// and setting a set bit changes nothing. So the launch needs neither a
// cooperative grid nor a bound on the grid, and whatever else is on the
// device (the engine runs on several streams) cannot stall it.
//
// What the launch itself writes (the rotated rows and their tile ranges) is
// read with __ldcg, never __ldg: see LoadFp32Activation.
//
// Every CTA leaves through the exit count; the last one zeroes the mask and
// the count, after every block has read its row. So the state is zero between
// launches, also between the replays of a captured graph, and launches that
// share a state must not overlap (one plugin instance launches once per
// enqueue, in stream order). No CTA may return before the exit count.

// The most keys (rotations of the one input row) and column tiles of a
// launch; a tile is a bit of the done mask.
constexpr int kFusedMaxKeys = 4;
constexpr int kFusedMaxTiles = 32;
// The tile body's dynamic shared memory stays under the 48 KiB every kernel
// has without opting in (the kernel's static part is under 1 KiB).
constexpr size_t kFusedMaxDynamicSmem = 44 * 1024;
// Polls of the done mask before a CTA computes a missing tile itself: each
// poll reads L2 via __ldcg with a brief __nanosleep backoff after the first
// miss so waiting CTAs do not contend on the done-mask cache line while tile
// CTAs finish.
constexpr int32_t kFusedDefaultHelpAfter = 1024;

// The words of the launch's state.
constexpr int kFusedDone = 0;    // bit t: tile t's values and range are written
constexpr int kFusedExited = 1;  // CTAs that have left
constexpr int kFusedHelped = 2;  // tiles that CTAs computed as helpers; never reset
constexpr int kFusedStateWords = 4;

struct FusedKeyDesc {
  const uint2* x;
  const float4* rot_d4;
  const float4* rot_m4;
  float* rotated;
  float* tile_ranges;
  int32_t input_size;
  int32_t d;
  int32_t two_stage;
  int32_t tiles;
  int32_t first_tile;  // this key's tile 0 among the launch's tiles
  int32_t x_stride4;
  int32_t tile_stride4;
  int32_t rd_stride4;
  int32_t rm_stride4;
};

struct FusedArgs {
  GroupLaunchArgs group;
  FusedKeyDesc keys[kFusedMaxKeys];
  uint32_t* state;
  int32_t member_key[kLiteRtNvidiaSubbyteGemvGroupMaxMembers];
  int32_t num_keys;
  int32_t num_tiles;
  int32_t total_blocks;
  uint32_t full_mask;
  uint32_t skip_tile_mask;  // tests: tile CTAs that do nothing
  int32_t help_after;
};
static_assert(sizeof(FusedArgs) <= 4096,
              "FusedArgs must fit within the 4 KiB CUDA parameter budget");

// Polls the done mask on thread 0 until every tile bit is published. Returns a
// missing tile index to help if the mask is still incomplete after `help_after`
// polls, or -1 once all tiles are published.
__device__ __forceinline__ int32_t FusedPollTiles(const FusedArgs& args) {
  const uint32_t* done_ptr = args.state + kFusedDone;
  uint32_t done = __ldcg(done_ptr);
  for (int32_t polls = 0; done != args.full_mask && polls < args.help_after;
       ++polls) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(32);
#endif
    done = __ldcg(done_ptr);
  }
  if (done != args.full_mask) {
    const uint32_t missing = args.full_mask & ~done;
    int32_t tile = static_cast<int32_t>(blockIdx.x % args.num_tiles);
    for (int32_t i = 0; i < args.num_tiles; ++i) {
      if (((missing >> tile) & 1u) != 0) {
        return tile;
      }
      tile = tile + 1 < args.num_tiles ? tile + 1 : 0;
    }
  }
  return -1;
}

// Reduces a key's padded tile_ranges via __ldcg on thread 0 in the exact same
// fold order as Bf16SubbytePerChannelGemvBody and stores (scale, inv, zp) to
// shared memory.
__device__ __forceinline__ void ReduceKeyTileRangesCoherent(
    const FusedKeyDesc& key, float* row_scale_shared, float* row_inv_shared,
    float* row_zp_shared) {
  const float* tile_ranges = key.tile_ranges;
  const int padded_tiles =
      (key.tiles + kLiteRtNvidiaSubbyteGemvTileRangePad - 1) &
      ~(kLiteRtNvidiaSubbyteGemvTileRangePad - 1);
  const bool ranges_aligned16 =
      (reinterpret_cast<uintptr_t>(tile_ranges) & 15u) == 0u;
  float rmin = 0.0f;
  float rmax = 0.0f;
  for (int base = 0; base < padded_tiles;
       base += kLiteRtNvidiaSubbyteGemvTileRangePad) {
    const float* p = tile_ranges + static_cast<int64_t>(base) * 2;
    if (ranges_aligned16) {
      const auto* p4 = reinterpret_cast<const float4*>(p);
#pragma unroll
      for (int k = 0; k < kLiteRtNvidiaSubbyteGemvTileRangePad / 2; ++k) {
        const float4 v = __ldcg(p4 + k);
        rmin = fminf(rmin, fminf(v.x, v.z));
        rmax = fmaxf(rmax, fmaxf(v.y, v.w));
      }
    } else {
#pragma unroll 1
      for (int k = 0; k < kLiteRtNvidiaSubbyteGemvTileRangePad; ++k) {
        rmin = fminf(rmin, __ldcg(p + 2 * k));
        rmax = fmaxf(rmax, __ldcg(p + 2 * k + 1));
      }
    }
  }
  const float range = __fsub_rn(rmax, rmin);
  const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
  row_scale_shared[0] = __fdiv_rn(range, 255.0f);
  row_inv_shared[0] = inv;
  row_zp_shared[0] = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
}

// Unified persistent grid: max(num_tiles, min(total_blocks, resident_cap)).
// Phase 1: CTAs [0, num_tiles) compute their rotation tile and publish its bit;
// every CTA with GEMV work waits for full_mask (helping any missing tile after
// help_after polls). Phase 2: CTAs [0, min(grid, total_blocks)) loop over GEMV
// blocks strided by gridDim.x, staging each distinct key's rotated FP32 row
// into smem4 and reducing its tile_ranges once per key. Phase 3: every CTA
// increments the exit counter and the last CTA zeroes done_mask and exited.
// kUniformBits as Bf16SubbyteDynamicGroupGemvKernel's (0: mixed widths).
// kStageMode: 0 = all 1-stage, 1 = all 2-stage, 2 = mixed.
template <int BlockSize, int OutputsPerBlock, int kUniformBits, int kStageMode>
__global__ void __launch_bounds__(BlockSize)
    RotatedGroupFusedKernel(FusedArgs args) {
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  extern __shared__ float4 smem4[];
  __shared__ float warp_sums[1][OutputsPerBlock][kWarpsPerBlock];
  __shared__ float warp_row_sums[1][kWarpsPerBlock];
  __shared__ float warp_min[kWarpsPerBlock];
  __shared__ float warp_max[kWarpsPerBlock];
  __shared__ float row_scale_shared[1];
  __shared__ float row_inv_shared[1];
  __shared__ float row_zp_shared[1];
  __shared__ int32_t next_tile;

  const int tid = static_cast<int>(threadIdx.x);
  const int32_t block = static_cast<int32_t>(blockIdx.x);

  // Phase 1: rotation + wait + idempotent help. No GEMV state is live here.
  // The tile statements are included directly rather than called through
  // RotationTileFastBody (see rotated_linear_rotation.cuh: calling the body
  // through a device function caused ptxas register/stack spills on sm_120a).
  {
    const bool is_tile_cta = block < args.num_tiles;
    const bool has_gemv = block < args.total_blocks;
    int32_t launch_tile =
        is_tile_cta && ((args.skip_tile_mask >> block) & 1u) == 0 ? block : -1;
    bool helped_any = false;
    for (;;) {
      if (launch_tile >= 0) {
        using namespace litert::nvidia::rotated_linear_prologue;
        int32_t k = 0;
        while (k + 1 < args.num_keys &&
               launch_tile >= args.keys[k].first_tile + args.keys[k].tiles) {
          ++k;
        }
        const FusedKeyDesc& key = args.keys[k];
        const uint2* x = key.x;
        const float4* rot_d4 = key.rot_d4;
        const float4* rot_m4 = key.rot_m4;
        void* output = key.rotated;
        float* tile_ranges = key.tile_ranges;
        const int32_t input_size = key.input_size;
        const int32_t d = key.d;
        const int32_t x_stride4 = key.x_stride4;
        const int32_t tile_stride4 = key.tile_stride4;
        const int32_t rd_stride4 = key.rd_stride4;
        const int32_t rm_stride4 = key.rm_stride4;
        const size_t row = 0;
        const int tile = launch_tile - key.first_tile;
        const int tiles = key.tiles;
        constexpr bool kSwizzle = true;
        constexpr bool kOutBf16 = false;
        constexpr int kBlockThreads = BlockSize;
        constexpr int kBlockWarps = kWarpsPerBlock;
        if constexpr (kStageMode == 0) {
          constexpr bool kTwoStage = false;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
        } else if constexpr (kStageMode == 1) {
          constexpr bool kTwoStage = true;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
        } else if (key.two_stage != 0) {
          constexpr bool kTwoStage = true;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
        } else {
          constexpr bool kTwoStage = false;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
        }
        // Publish all rotated FP32 values and tile_ranges to L2 before the
        // tile's bit becomes visible in done_mask.
        __threadfence();
        __syncthreads();
        if (tid == 0) {
          atomicOr(args.state + kFusedDone, 1u << launch_tile);
          if (helped_any) {
            atomicAdd(args.state + kFusedHelped, 1u);
          }
        }
      }
      if (!has_gemv) {
        break;
      }
      if (tid == 0) {
        next_tile = FusedPollTiles(args);
      }
      __syncthreads();
      launch_tile = next_tile;
      if (launch_tile < 0) {
        break;
      }
      helped_any = true;
    }
  }

  // Phase 2: persistent GEMV loop. Each CTA stages a key's rotated row into
  // smem4 via coalesced float4 __ldcg once per distinct key it visits.
  if (block < args.total_blocks) {
    int32_t cached_key = -1;
    int32_t member_index = 0;
    const int32_t grid_stride = static_cast<int32_t>(gridDim.x);
    for (int32_t gemv_block = block; gemv_block < args.total_blocks;
         gemv_block += grid_stride) {
      while (member_index + 1 < args.group.num_members &&
             gemv_block >= args.group.members[member_index].first_block +
                               args.group.members[member_index].num_blocks) {
        ++member_index;
      }
      const GroupMemberDesc& member = args.group.members[member_index];
      const int first_output_channel =
          (gemv_block - member.first_block) * OutputsPerBlock;
      const int32_t key_index = args.member_key[member_index];
      if (key_index != cached_key) {
        if (cached_key >= 0) {
          // Wait for previous GEMV block's SMEM reads before overwriting.
          __syncthreads();
        }
        const FusedKeyDesc& key = args.keys[key_index];
        const auto* rot4 = reinterpret_cast<const float4*>(key.rotated);
        const int total4 = args.group.input_size >> 2;
        for (int idx4 = tid; idx4 < total4; idx4 += BlockSize) {
          smem4[idx4] = __ldcg(rot4 + idx4);
        }
        if (tid == 0) {
          ReduceKeyTileRangesCoherent(key, row_scale_shared, row_inv_shared,
                                      row_zp_shared);
        }
        __syncthreads();
        cached_key = key_index;
      } else {
        // Wait for warp 0's warp_sums/warp_row_sums reads before next block.
        __syncthreads();
      }
      DispatchGroupMemberBitsTyped<1, BlockSize, OutputsPerBlock,
                                   OutputsPerBlock, true, true, 3, kUniformBits,
                                   true>(
          member, args.group.input_size, first_output_channel, warp_sums,
          nullptr, nullptr, warp_row_sums, row_scale_shared, row_inv_shared,
          row_zp_shared, smem4);
    }
  }

  // Phase 3: the last CTA leaves the state zero for the next launch.
  // All reads of args.state, key.rotated, and key.tile_ranges completed before
  // Phase 1 / Phase 2 barriers (and Bf16SubbytePerChannelGemvBody's warp-sum
  // barrier), so thread 0 can account for this CTA without an extra barrier.
  if (tid == 0 &&
      atomicAdd(args.state + kFusedExited, 1u) == gridDim.x - 1) {
    args.state[kFusedDone] = 0;
    args.state[kFusedExited] = 0;
  }
}

// ---------------------------------------------------------------------------
// Inline rotation inside the GEMV launch for small input widths (I <= 512):
// each GEMV block hoists its first weight loads, computes its member's key
// rotation in shared memory (tiles = 1, no global workspace, no cross-CTA
// synchronization), folds the resulting (min, max) pair into (scale, inv, zp),
// and runs the dynamic-INT8 body with kUseTileRanges = 3 over the staged row.

constexpr int kInlineMaxInputSize = 512;
constexpr int kInlineMaxKeys = 4;
constexpr int kInlineMaxTotalBlocks = 2048;
constexpr size_t kInlineMaxDynamicSmem = size_t{16} * 1024;
constexpr int kInlineBlockSize = 128;

struct InlineKeyDesc {
  const uint2* x;
  const float4* rot_d4;
  const float4* rot_m4;
  int32_t input_size;
  int32_t d;
  int32_t end_block;
  int32_t two_stage;
  int32_t x_stride4;
  int32_t tile_stride4;
  int32_t rd_stride4;
  int32_t rm_stride4;
  int32_t pad0;
  int32_t pad1;
};
static_assert(sizeof(InlineKeyDesc) == 64,
              "InlineKeyDesc stays a 64-byte power-of-2 stride");

struct InlineArgs {
  GroupLaunchArgs group;
  InlineKeyDesc member_keys[kLiteRtNvidiaSubbyteGemvGroupMaxMembers];
  int32_t num_members;
};
static_assert(sizeof(InlineArgs) <= 4096,
              "InlineArgs must fit within the 4 KiB CUDA parameter budget");

template <int BlockSize, int OutputsPerBlock, int kUniformBits, int kStageMode>
__global__ void __launch_bounds__(BlockSize)
    RotatedGroupInlineKernel(InlineArgs args) {
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  constexpr int kMaxInlineWords =
      kUniformBits == 2 ? (kInlineMaxInputSize / 16)
                        : (kUniformBits == 4 ? (kInlineMaxInputSize / 8)
                                             : (kInlineMaxInputSize / 4));
  static_assert(kMaxInlineWords <= BlockSize,
                "Inline GEMV assumes at most one packed word per thread");
  extern __shared__ float4 smem4[];
  __shared__ float4 rotated_row[kInlineMaxInputSize / 4];
  __shared__ uint32_t hoisted_weights[OutputsPerBlock][kMaxInlineWords];
  __shared__ float inline_tile_ranges[kLiteRtNvidiaSubbyteGemvTileRangePad * 2];
  __shared__ float warp_sums[1][OutputsPerBlock][kWarpsPerBlock];
  __shared__ float warp_row_sums[1][kWarpsPerBlock];
  __shared__ float warp_min[kWarpsPerBlock];
  __shared__ float warp_max[kWarpsPerBlock];
  __shared__ float row_scale_shared[1];
  __shared__ float row_inv_shared[1];
  __shared__ float row_zp_shared[1];
  __shared__ int32_t block_member_index;

  const int tid = static_cast<int>(threadIdx.x);
  const int32_t block = static_cast<int32_t>(blockIdx.x);

  // Locate this block's member, record its index in shared memory (read after
  // Phase 1's barriers so it is not live across the rotation), and hoist the
  // single iteration's weight words into shared memory before Phase 1 so no
  // GEMV registers stay live across Phase 1.
  {
    int32_t member_index = 0;
    while (member_index + 1 < args.group.num_members &&
           block >= args.group.members[member_index].first_block +
                        args.group.members[member_index].num_blocks) {
      ++member_index;
    }
    const GroupMemberDesc& member = args.group.members[member_index];
    const int first_output_channel =
        static_cast<int>(block - member.first_block) * OutputsPerBlock;
    if (tid == 0) {
      block_member_index = member_index;
    }
    const int bit_width = kUniformBits != 0 ? kUniformBits : member.bit_width;
    const int packed_words_per_row = (args.group.input_size * bit_width) >> 5;
    if (tid < packed_words_per_row) {
      uint32_t w[OutputsPerBlock] = {};
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        const int output_channel = first_output_channel + row;
        if (output_channel < member.output_size) {
          const auto* weight_words = reinterpret_cast<const uint32_t*>(
              member.packed_weights +
              static_cast<int64_t>(output_channel) * args.group.input_size *
                  bit_width / 8);
          w[row] = LoadWeightWord(weight_words + tid);
        }
      }
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        hoisted_weights[row][tid] = w[row];
      }
    }
  }

  // Phase 1: inline Kronecker rotation for this block's key into `rotated_row`
  // and `inline_tile_ranges` in shared memory (tiles = 1). Statements are
  // lexically included rather than called through RotationTileFastBody to
  // avoid ptxas stack frames on sm_120a (see rotated_linear_rotation.cuh).
  {
    using namespace litert::nvidia::rotated_linear_prologue;
    int32_t k = 0;
    while (k + 1 < args.num_members && block >= args.member_keys[k].end_block) {
      ++k;
    }
    const InlineKeyDesc& key = args.member_keys[k];
    const uint2* x = key.x;
    const float4* rot_d4 = key.rot_d4;
    const float4* rot_m4 = key.rot_m4;
    void* output = rotated_row;
    float* tile_ranges = inline_tile_ranges;
    const int32_t input_size = key.input_size;
    const int32_t d = key.d;
    const int32_t x_stride4 = key.x_stride4;
    const int32_t tile_stride4 = key.tile_stride4;
    const int32_t rd_stride4 = key.rd_stride4;
    const int32_t rm_stride4 = key.rm_stride4;
    const size_t row = 0;
    const int tile = 0;
    const int tiles = 1;
    constexpr bool kSwizzle = true;
    constexpr bool kOutBf16 = false;
    constexpr int kBlockThreads = BlockSize;
    constexpr int kBlockWarps = kWarpsPerBlock;
    if constexpr (kStageMode == 0) {
      constexpr bool kTwoStage = false;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
    } else if constexpr (kStageMode == 1) {
      constexpr bool kTwoStage = true;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
    } else if (key.two_stage != 0) {
      constexpr bool kTwoStage = true;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
    } else {
      constexpr bool kTwoStage = false;
#include "litert/vendors/nvidia/trtllm/rotated_linear_rotation_tile.inc"
    }
  }

  // Fold this single tile's (min, max) written by tid == 0 into the row
  // quantizer parameters, then synchronize once before the GEMV body reads
  // `rotated_row` and the shared quantizer parameters.
  if (tid == 0) {
    const float rmin = inline_tile_ranges[0];
    const float rmax = inline_tile_ranges[1];
    const float range = __fsub_rn(rmax, rmin);
    const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
    row_scale_shared[0] = __fdiv_rn(range, 255.0f);
    row_inv_shared[0] = inv;
    row_zp_shared[0] = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
  }
  __syncthreads();

  // Phase 2: dynamic-INT8 GEMV reading `rotated_row` from shared memory and
  // consuming the hoisted weight words.
  const GroupMemberDesc& member = args.group.members[block_member_index];
  const int first_output_channel =
      static_cast<int>(block - member.first_block) * OutputsPerBlock;
  uint32_t thread_weights[OutputsPerBlock] = {};
  if (tid < kMaxInlineWords) {
#pragma unroll
    for (int row = 0; row < OutputsPerBlock; ++row) {
      thread_weights[row] = hoisted_weights[row][tid];
    }
  }
  DispatchGroupMemberBitsTyped<1, BlockSize, OutputsPerBlock, OutputsPerBlock,
                               true, true, 3, kUniformBits, false, true>(
      member, args.group.input_size, first_output_channel, warp_sums, nullptr,
      nullptr, warp_row_sums, row_scale_shared, row_inv_shared, row_zp_shared,
      rotated_row, thread_weights);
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

template <int BlockSize, int OutputsPerBlock, int kActKind>
cudaError_t LaunchDynamicGroupRow1FlatBits(const GroupLaunchArgs& args,
                                           int total_blocks, int uniform_bits,
                                           cudaStream_t stream) {
  switch (uniform_bits) {
    case 2:
      Bf16SubbyteDynamicGroupGemvFlatKernel<BlockSize, OutputsPerBlock,
                                            kActKind, 2>
          <<<total_blocks, BlockSize, 0, stream>>>(args);
      return cudaPeekAtLastError();
    case 4:
      Bf16SubbyteDynamicGroupGemvFlatKernel<BlockSize, OutputsPerBlock,
                                            kActKind, 4>
          <<<total_blocks, BlockSize, 0, stream>>>(args);
      return cudaPeekAtLastError();
    default:
      Bf16SubbyteDynamicGroupGemvFlatKernel<BlockSize, OutputsPerBlock,
                                            kActKind, 8>
          <<<total_blocks, BlockSize, 0, stream>>>(args);
      return cudaPeekAtLastError();
  }
}

template <int BlockSize, int OutputsPerBlock>
cudaError_t LaunchDynamicGroupRow1FlatAct(const GroupLaunchArgs& args,
                                          int total_blocks, int act_kind,
                                          int uniform_bits,
                                          cudaStream_t stream) {
  if (act_kind == 0) {
    return LaunchDynamicGroupRow1FlatBits<BlockSize, OutputsPerBlock, 0>(
        args, total_blocks, uniform_bits, stream);
  }
  return LaunchDynamicGroupRow1FlatBits<BlockSize, OutputsPerBlock, 1>(
      args, total_blocks, uniform_bits, stream);
}

template <int BlockSize>
bool CanUseFlatDynamicGroup(int input_size, int total_blocks, int rows, int opb,
                            int act_kind, int uniform_bits) {
  if (!SubbyteGemvFlatEnabled() || rows != 1 || total_blocks <= 0 ||
      total_blocks > kFlatMaxTotalBlocks || (opb != 1 && opb != 2) ||
      (act_kind != 0 && act_kind != 1)) {
    return false;
  }
  const int max_steps = FlatMaxSteps(uniform_bits);
  if (max_steps == 0) {
    return false;
  }
  const int weights_per_word = 32 / uniform_bits;
  const int packed_words_per_row = input_size / weights_per_word;
  return packed_words_per_row <= max_steps * BlockSize;
}

template <int BlockSize>
cudaError_t LaunchDynamicGroupChunk(const GroupLaunchArgs& args,
                                    int total_blocks, int rows, int opb,
                                    int act_kind, int uniform_bits,
                                    cudaStream_t stream) {
  if (CanUseFlatDynamicGroup<BlockSize>(args.input_size, total_blocks, rows,
                                        opb, act_kind, uniform_bits)) {
    if (opb == 1) {
      return LaunchDynamicGroupRow1FlatAct<BlockSize, 1>(
          args, total_blocks, act_kind, uniform_bits, stream);
    }
    return LaunchDynamicGroupRow1FlatAct<BlockSize, 2>(
        args, total_blocks, act_kind, uniform_bits, stream);
  }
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

template <int BlockSize, int OutputsPerBlock, int kUniformBits, int kStageMode>
cudaError_t LaunchRotatedGroupFusedKernel(const FusedArgs& args,
                                          size_t smem_bytes, int sm_count,
                                          cudaStream_t stream) {
  int max_blocks_per_sm = 0;
  const cudaError_t occ_status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &max_blocks_per_sm,
      RotatedGroupFusedKernel<BlockSize, OutputsPerBlock, kUniformBits,
                              kStageMode>,
      BlockSize, smem_bytes);
  if (occ_status != cudaSuccess || max_blocks_per_sm <= 0) {
    max_blocks_per_sm = BlockSize >= 256 ? 2 : 4;
  }
  const int64_t resident_cap =
      static_cast<int64_t>(sm_count) * max_blocks_per_sm;
  const int64_t total_blocks = static_cast<int64_t>(args.total_blocks);
  const int64_t gemv_ctas =
      total_blocks < resident_cap ? total_blocks : resident_cap;
  const int grid = static_cast<int>(
      gemv_ctas > args.num_tiles ? gemv_ctas
                                 : static_cast<int64_t>(args.num_tiles));
  RotatedGroupFusedKernel<BlockSize, OutputsPerBlock, kUniformBits, kStageMode>
      <<<grid, BlockSize, smem_bytes, stream>>>(args);
  return cudaPeekAtLastError();
}

template <int BlockSize, int OutputsPerBlock, int kStageMode>
cudaError_t LaunchRotatedGroupFusedBits(const FusedArgs& args,
                                        size_t smem_bytes, int sm_count,
                                        int uniform_bits, cudaStream_t stream) {
  if constexpr (kStageMode == 2) {
    return LaunchRotatedGroupFusedKernel<BlockSize, OutputsPerBlock, 0, 2>(
        args, smem_bytes, sm_count, stream);
  } else {
    switch (uniform_bits) {
      case 2:
        return LaunchRotatedGroupFusedKernel<BlockSize, OutputsPerBlock, 2,
                                             kStageMode>(
            args, smem_bytes, sm_count, stream);
      case 4:
        return LaunchRotatedGroupFusedKernel<BlockSize, OutputsPerBlock, 4,
                                             kStageMode>(
            args, smem_bytes, sm_count, stream);
      case 8:
        return LaunchRotatedGroupFusedKernel<BlockSize, OutputsPerBlock, 8,
                                             kStageMode>(
            args, smem_bytes, sm_count, stream);
      default:
        return LaunchRotatedGroupFusedKernel<BlockSize, OutputsPerBlock, 0,
                                             kStageMode>(
            args, smem_bytes, sm_count, stream);
    }
  }
}

template <int BlockSize, int kStageMode>
cudaError_t LaunchRotatedGroupFusedBlocks(const FusedArgs& args,
                                          size_t smem_bytes, int sm_count,
                                          int opb, int uniform_bits,
                                          cudaStream_t stream) {
  switch (opb) {
    case 1:
      return LaunchRotatedGroupFusedBits<BlockSize, 1, kStageMode>(
          args, smem_bytes, sm_count, uniform_bits, stream);
    case 2:
      return LaunchRotatedGroupFusedBits<BlockSize, 2, kStageMode>(
          args, smem_bytes, sm_count, uniform_bits, stream);
    case 4:
      return LaunchRotatedGroupFusedBits<BlockSize, 4, kStageMode>(
          args, smem_bytes, sm_count, uniform_bits, stream);
    default:
      return LaunchRotatedGroupFusedBits<BlockSize, kOutputsPerBlock,
                                         kStageMode>(
          args, smem_bytes, sm_count, uniform_bits, stream);
  }
}

template <int BlockSize>
cudaError_t LaunchRotatedGroupFusedStage(const FusedArgs& args,
                                         size_t smem_bytes, int sm_count,
                                         int opb, int uniform_bits,
                                         int stage_mode, cudaStream_t stream) {
  switch (stage_mode) {
    case 0:
      return LaunchRotatedGroupFusedBlocks<BlockSize, 0>(
          args, smem_bytes, sm_count, opb, uniform_bits, stream);
    case 1:
      return LaunchRotatedGroupFusedBlocks<BlockSize, 1>(
          args, smem_bytes, sm_count, opb, uniform_bits, stream);
    default:
      return LaunchRotatedGroupFusedBlocks<BlockSize, 2>(
          args, smem_bytes, sm_count, opb, 0, stream);
  }
}

template <int OutputsPerBlock, int kStageMode>
cudaError_t LaunchRotatedGroupInlineBits(const InlineArgs& args,
                                         int total_blocks, size_t smem_bytes,
                                         int uniform_bits,
                                         cudaStream_t stream) {
  if constexpr (kStageMode == 2) {
    RotatedGroupInlineKernel<kInlineBlockSize, OutputsPerBlock, 0, 2>
        <<<total_blocks, kInlineBlockSize, smem_bytes, stream>>>(args);
    return cudaPeekAtLastError();
  } else {
    switch (uniform_bits) {
      case 2:
        RotatedGroupInlineKernel<kInlineBlockSize, OutputsPerBlock, 2,
                                 kStageMode>
            <<<total_blocks, kInlineBlockSize, smem_bytes, stream>>>(args);
        return cudaPeekAtLastError();
      case 4:
        RotatedGroupInlineKernel<kInlineBlockSize, OutputsPerBlock, 4,
                                 kStageMode>
            <<<total_blocks, kInlineBlockSize, smem_bytes, stream>>>(args);
        return cudaPeekAtLastError();
      case 8:
        RotatedGroupInlineKernel<kInlineBlockSize, OutputsPerBlock, 8,
                                 kStageMode>
            <<<total_blocks, kInlineBlockSize, smem_bytes, stream>>>(args);
        return cudaPeekAtLastError();
      default:
        RotatedGroupInlineKernel<kInlineBlockSize, OutputsPerBlock, 0,
                                 kStageMode>
            <<<total_blocks, kInlineBlockSize, smem_bytes, stream>>>(args);
        return cudaPeekAtLastError();
    }
  }
}

template <int kStageMode>
cudaError_t LaunchRotatedGroupInlineBlocks(const InlineArgs& args,
                                           int total_blocks, size_t smem_bytes,
                                           int opb, int uniform_bits,
                                           cudaStream_t stream) {
  switch (opb) {
    case 1:
      return LaunchRotatedGroupInlineBits<1, kStageMode>(
          args, total_blocks, smem_bytes, uniform_bits, stream);
    case 2:
      return LaunchRotatedGroupInlineBits<2, kStageMode>(
          args, total_blocks, smem_bytes, uniform_bits, stream);
    case 4:
      return LaunchRotatedGroupInlineBits<4, kStageMode>(
          args, total_blocks, smem_bytes, uniform_bits, stream);
    default:
      return LaunchRotatedGroupInlineBits<kOutputsPerBlock, kStageMode>(
          args, total_blocks, smem_bytes, uniform_bits, stream);
  }
}

cudaError_t LaunchRotatedGroupInlineStage(const InlineArgs& args,
                                          int total_blocks, size_t smem_bytes,
                                          int opb, int uniform_bits,
                                          int stage_mode, cudaStream_t stream) {
  switch (stage_mode) {
    case 0:
      return LaunchRotatedGroupInlineBlocks<0>(args, total_blocks, smem_bytes,
                                               opb, uniform_bits, stream);
    case 1:
      return LaunchRotatedGroupInlineBlocks<1>(args, total_blocks, smem_bytes,
                                               opb, uniform_bits, stream);
    default:
      return LaunchRotatedGroupInlineBlocks<2>(args, total_blocks, smem_bytes,
                                               opb, 0, stream);
  }
}

bool ValidateInlineGroupMember(const LiteRtNvidiaSubbyteGemvGroupMember& m) {
  if (m.packed_weights == nullptr || m.scales == nullptr ||
      m.output == nullptr) {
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
    return m.centered == 0;
  }
  if (m.act_mode == kLiteRtNvidiaSubbyteGemvActBf16DynamicInt8 ||
      m.act_mode == kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8) {
    return m.centered == 0 || m.centered == 1;
  }
  return false;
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

// The kernels' descriptor of member `src`, whose blocks of `opb` outputs
// start at block `first_block` of the launch.
GroupMemberDesc MakeGroupMemberDesc(
    const LiteRtNvidiaSubbyteGemvGroupMember& src, int32_t first_block,
    int32_t num_blocks, int32_t opb) {
  GroupMemberDesc dst = {};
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
  dst.first_block = first_block;
  dst.num_blocks = num_blocks;
  dst.outputs_per_block = opb;
  return dst;
}

struct Int8SwigluGemvArgs {
  const __nv_bfloat16* activation;
  const uint8_t* packed_weights;
  const __nv_bfloat16* scales;
  __nv_bfloat16* gated;
  __nv_bfloat16* plain;
  int input_size;
  int rows;
  int gate_first;
  int gate_size;
  int pre_blocks;
  int pair_end_block;
};

// One-row per-channel INT8 GEMV fusing a ranged SiLU SwiGLU
// [gate_first, gate_first + 2 * gate_size) -> `gated` with the remaining plain
// rows -> `plain` in one launch. Plain CTAs call the existing 2-output
// Bf16SubbytePerChannelGemvBody unchanged so plain rows match the plain launch
// bit for bit; pair CTAs evaluate one gate/up pair with the body's exact FMA
// and warp-reduction order and apply silu(g) * u in FP32 before BF16 rounding.
template <int BlockSize>
__global__ void Bf16Int8SwigluGemvKernel(Int8SwigluGemvArgs args) {
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  __shared__ float warp_sums[1][2][kWarpsPerBlock];
  const int block = static_cast<int>(blockIdx.x);
  if (block < args.pre_blocks || block >= args.pair_end_block) {
    const bool is_pre = block < args.pre_blocks;
    const int first_output_channel =
        is_pre ? block * 2
               : args.gate_first + 2 * args.gate_size +
                     (block - args.pair_end_block) * 2;
    const int bound_output_size = is_pre ? args.gate_first : args.rows;
    const int output_offset = is_pre ? 0 : -2 * args.gate_size;
    Bf16SubbytePerChannelGemvBody<8, 1, BlockSize, false, 2, 2, false, false>(
        args.activation, /*tile_ranges=*/nullptr, /*num_tiles=*/0,
        args.packed_weights, args.scales, /*norm_scale=*/nullptr,
        /*norm_eps=*/0.0f, /*norm_multiplier=*/1.0f, args.plain,
        args.input_size, bound_output_size,
        /*output_stride=*/args.rows - 2 * args.gate_size, output_offset,
        first_output_channel, /*centered=*/0, /*output_fp32=*/0,
        /*scales_fp32=*/0, warp_sums, /*warp_squares=*/nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr);
    return;
  }

  const int pair = block - args.pre_blocks;
  const int gate_row = args.gate_first + pair;
  const int up_row = gate_row + args.gate_size;
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  const int packed_words_per_row = args.input_size / 4;
  const auto* gate_words = reinterpret_cast<const uint32_t*>(
      args.packed_weights + static_cast<int64_t>(gate_row) * args.input_size);
  const auto* up_words = reinterpret_cast<const uint32_t*>(
      args.packed_weights + static_cast<int64_t>(up_row) * args.input_size);

  float gate_acc = 0.0f;
  float up_acc = 0.0f;
  for (int packed_word = threadIdx.x; packed_word < packed_words_per_row;
       packed_word += BlockSize) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t gw = __ldg(&gate_words[packed_word]);
    uint32_t uw = __ldg(&up_words[packed_word]);
#else
    uint32_t gw = gate_words[packed_word];
    uint32_t uw = up_words[packed_word];
#endif
    const auto* act_pairs = reinterpret_cast<const __nv_bfloat162*>(
        args.activation + static_cast<int64_t>(packed_word) * 4);
#pragma unroll
    for (int pair_index = 0; pair_index < 2; ++pair_index) {
      const float2 v = __bfloat1622float2(__ldg(act_pairs + pair_index));
      const float g0 = static_cast<float>(
          static_cast<int>(((gw & 0xffu) ^ 0x80u) - 0x80u));
      gw >>= 8;
      const float g1 = static_cast<float>(
          static_cast<int>(((gw & 0xffu) ^ 0x80u) - 0x80u));
      gw >>= 8;
      gate_acc = fmaf(v.x, g0, gate_acc);
      gate_acc = fmaf(v.y, g1, gate_acc);

      const float u0 = static_cast<float>(
          static_cast<int>(((uw & 0xffu) ^ 0x80u) - 0x80u));
      uw >>= 8;
      const float u1 = static_cast<float>(
          static_cast<int>(((uw & 0xffu) ^ 0x80u) - 0x80u));
      uw >>= 8;
      up_acc = fmaf(v.x, u0, up_acc);
      up_acc = fmaf(v.y, u1, up_acc);
    }
  }

#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    gate_acc += __shfl_down_sync(kFullWarpMask, gate_acc, offset);
    up_acc += __shfl_down_sync(kFullWarpMask, up_acc, offset);
  }
  if (lane == 0) {
    warp_sums[0][0][warp] = gate_acc;
    warp_sums[0][1][warp] = up_acc;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float g_sum = 0.0f;
    float u_sum = 0.0f;
#pragma unroll
    for (int source_warp = 0; source_warp < kWarpsPerBlock; ++source_warp) {
      g_sum += warp_sums[0][0][source_warp];
      u_sum += warp_sums[0][1][source_warp];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float g_scale = __bfloat162float(__ldg(args.scales + gate_row));
    const float u_scale = __bfloat162float(__ldg(args.scales + up_row));
#else
    const float g_scale = __bfloat162float(args.scales[gate_row]);
    const float u_scale = __bfloat162float(args.scales[up_row]);
#endif
    const float g = g_sum * g_scale;
    const float u = u_sum * u_scale;
    args.gated[pair] = __float2bfloat16_rn(g / (1.0f + __expf(-g)) * u);
  }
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

extern "C" void LiteRtNvidiaSetSubbyteGemvFlatForTest(int32_t enabled) {
  subbyte_gemv_flat.store(enabled, std::memory_order_relaxed);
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
      args.members[i] = MakeGroupMemberDesc(
          src, static_cast<int32_t>(total_blocks), num_blocks, opb);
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

extern "C" size_t LiteRtNvidiaRotatedGroupFusedStateBytes() {
  return kFusedStateWords * sizeof(uint32_t);
}

extern "C" void LiteRtNvidiaSetRotatedGroupFusedForTest(int32_t enabled) {
  rotated_group_fused.store(enabled, std::memory_order_relaxed);
}

extern "C" void LiteRtNvidiaSetRotatedGroupFusedDebugForTest(
    int32_t help_after, uint32_t skip_tile_mask) {
  rotated_group_fused_help_after.store(help_after, std::memory_order_relaxed);
  rotated_group_fused_skip_tiles.store(skip_tile_mask,
                                       std::memory_order_relaxed);
}

extern "C" cudaError_t LiteRtNvidiaLaunchRotatedGroupFused(
    const void* x, const LiteRtNvidiaRotatedGroupKey* keys, int num_keys,
    const LiteRtNvidiaSubbyteGemvGroupMember* members, int num_members,
    int rows, int input_size, void* state, cudaStream_t stream) {
  if (x == nullptr || keys == nullptr || members == nullptr || num_keys <= 0 ||
      num_members <= 0 || rows <= 0 ||
      rows > kLiteRtNvidiaSubbyteGemvMaxRows || input_size <= 0 ||
      input_size % 16 != 0) {
    return cudaErrorInvalidValue;
  }
  for (int i = 0; i < num_members; ++i) {
    if (!ValidateGroupMember(members[i])) {
      return cudaErrorInvalidValue;
    }
  }
  // Everything below that does not apply leaves the group to the two
  // launches; nothing has been launched.
  if (!RotatedGroupFusedEnabled() || state == nullptr || rows != 1 ||
      num_keys > kFusedMaxKeys) {
    return cudaErrorNotSupported;
  }

  FusedArgs args = {};
  size_t smem_bytes = 0;
  int32_t num_tiles = 0;
  for (int k = 0; k < num_keys; ++k) {
    const LiteRtNvidiaRotatedGroupKey& key = keys[k];
    if (key.rot_d == nullptr || key.rotated == nullptr ||
        key.tile_ranges == nullptr || key.d <= 0 || key.tiles <= 0 ||
        key.rotated == x) {
      return cudaErrorNotSupported;
    }
    for (int other = 0; other < k; ++other) {
      if (keys[other].rotated == key.rotated ||
          keys[other].tile_ranges == key.tile_ranges) {
        return cudaErrorNotSupported;
      }
    }
    // The vectorized tile body with the swizzled row (d a multiple of 32),
    // within the shared memory every kernel has.
    const LiteRtNvidiaRotatedLinearRotationShape shape = {
        1, input_size, key.d, key.two_stage,
        kLiteRtNvidiaRotatedLinearRotationOutFp32};
    LiteRtNvidiaRotatedLinearRotationPlan plan = {};
    if (!LiteRtNvidiaPlanRotatedLinearRotation(
            &shape, x, key.rot_d, key.rot_m, key.rotated, key.tiles,
            kFusedMaxDynamicSmem, &plan) ||
        plan.swizzle == 0 || num_tiles + key.tiles > kFusedMaxTiles) {
      return cudaErrorNotSupported;
    }
    FusedKeyDesc& desc = args.keys[k];
    desc.x = static_cast<const uint2*>(x);
    desc.rot_d4 = reinterpret_cast<const float4*>(key.rot_d);
    desc.rot_m4 = reinterpret_cast<const float4*>(key.rot_m);
    desc.rotated = key.rotated;
    desc.tile_ranges = key.tile_ranges;
    desc.input_size = input_size;
    desc.d = key.d;
    desc.two_stage = key.two_stage;
    desc.tiles = key.tiles;
    desc.first_tile = num_tiles;
    desc.x_stride4 = plan.x_stride4;
    desc.tile_stride4 = plan.tile_stride4;
    desc.rd_stride4 = plan.rd_stride4;
    desc.rm_stride4 = plan.rm_stride4;
    num_tiles += key.tiles;
    if (plan.smem_bytes > smem_bytes) {
      smem_bytes = plan.smem_bytes;
    }
  }
  const size_t row_smem_bytes = static_cast<size_t>(input_size) * sizeof(float);
  if (row_smem_bytes > smem_bytes) {
    smem_bytes = row_smem_bytes;
  }
  if (smem_bytes > kFusedMaxDynamicSmem) {
    return cudaErrorNotSupported;
  }

  // Every member reads one of the rotated rows, with that key's tile ranges.
  // The first members go into the fused launch; any more are a group launch
  // behind it.
  const int fused_members =
      num_members < kLiteRtNvidiaSubbyteGemvGroupMaxMembers
          ? num_members
          : kLiteRtNvidiaSubbyteGemvGroupMaxMembers;
  int64_t total_outputs = 0;
  for (int i = 0; i < num_members; ++i) {
    const LiteRtNvidiaSubbyteGemvGroupMember& src = members[i];
    int key_index = -1;
    for (int k = 0; k < num_keys; ++k) {
      if (src.activation == keys[k].rotated) {
        key_index = k;
      }
    }
    if (key_index < 0 ||
        src.act_mode != kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8 ||
        src.tile_ranges != keys[key_index].tile_ranges ||
        src.num_tiles != keys[key_index].tiles) {
      return cudaErrorNotSupported;
    }
    if (i < fused_members) {
      args.member_key[i] = key_index;
      total_outputs += src.output_size;
    }
  }
  const int32_t opb = SelectDynamicGroupOutputsPerBlock(rows, total_outputs);
  int uniform_bits = members[0].bit_width;
  int64_t total_blocks = 0;
  for (int i = 0; i < fused_members; ++i) {
    const LiteRtNvidiaSubbyteGemvGroupMember& src = members[i];
    if (src.bit_width != uniform_bits) {
      uniform_bits = 0;
    }
    const int32_t num_blocks = (src.output_size + opb - 1) / opb;
    if (total_blocks + num_blocks >
        std::numeric_limits<int32_t>::max() - kFusedMaxTiles) {
      return cudaErrorNotSupported;
    }
    args.group.members[i] = MakeGroupMemberDesc(
        src, static_cast<int32_t>(total_blocks), num_blocks, opb);
    total_blocks += num_blocks;
  }
  args.group.num_members = fused_members;
  args.group.input_size = input_size;
  args.state = static_cast<uint32_t*>(state);
  args.num_keys = num_keys;
  args.num_tiles = num_tiles;
  args.total_blocks = static_cast<int32_t>(total_blocks);
  args.full_mask = num_tiles == 32 ? 0xffffffffu : (1u << num_tiles) - 1u;
  args.skip_tile_mask =
      rotated_group_fused_skip_tiles.load(std::memory_order_relaxed) &
      args.full_mask;
  const int32_t help_after =
      rotated_group_fused_help_after.load(std::memory_order_relaxed);
  args.help_after = help_after < 0 ? kFusedDefaultHelpAfter : help_after;

  bool all_one_stage = true;
  bool all_two_stage = true;
  for (int k = 0; k < num_keys; ++k) {
    if (keys[k].two_stage != 0) {
      all_one_stage = false;
    } else {
      all_two_stage = false;
    }
  }
  const int stage_mode = all_one_stage ? 0 : (all_two_stage ? 1 : 2);
  const int sm_count = DeviceMultiProcessorCount();
  const cudaError_t status =
      input_size >= kLongInputThreshold
          ? LaunchRotatedGroupFusedStage<256>(args, smem_bytes, sm_count, opb,
                                              uniform_bits, stage_mode, stream)
          : LaunchRotatedGroupFusedStage<128>(args, smem_bytes, sm_count, opb,
                                              uniform_bits, stage_mode, stream);
  if (status != cudaSuccess || fused_members == num_members) {
    return status;
  }
  return LiteRtNvidiaLaunchBf16SubbyteGemvGroup(
      members + fused_members, num_members - fused_members, rows, input_size,
      stream);
}

extern "C" void LiteRtNvidiaSetRotatedGroupInlineForTest(int32_t enabled) {
  rotated_group_inline.store(enabled, std::memory_order_relaxed);
}

extern "C" cudaError_t LiteRtNvidiaLaunchRotatedGroupInline(
    const void* x, const LiteRtNvidiaRotatedGroupInlineKey* keys, int num_keys,
    const LiteRtNvidiaSubbyteGemvGroupMember* members,
    const int32_t* member_keys, int num_members, int rows, int input_size,
    cudaStream_t stream) {
  if (x == nullptr || keys == nullptr || members == nullptr ||
      member_keys == nullptr || num_keys <= 0 || num_members <= 0 ||
      rows <= 0 || rows > kLiteRtNvidiaSubbyteGemvMaxRows || input_size <= 0 ||
      input_size % 16 != 0) {
    return cudaErrorInvalidValue;
  }
  for (int i = 0; i < num_members; ++i) {
    if (member_keys[i] < 0 || member_keys[i] >= num_keys ||
        !ValidateInlineGroupMember(members[i])) {
      return cudaErrorInvalidValue;
    }
  }
  // Everything below that does not apply leaves the group to the existing
  // path; nothing has been launched.
  if (!RotatedGroupInlineEnabled() || rows != 1 ||
      input_size > kInlineMaxInputSize || num_keys > kInlineMaxKeys) {
    return cudaErrorNotSupported;
  }
  for (int i = 0; i < num_members; ++i) {
    if (members[i].act_mode != kLiteRtNvidiaSubbyteGemvActFp32DynamicInt8) {
      return cudaErrorNotSupported;
    }
  }

  InlineKeyDesc key_descs[kInlineMaxKeys] = {};
  size_t key_smem_bytes[kInlineMaxKeys] = {};
  alignas(16) float dummy_output = 0.0f;
  for (int k = 0; k < num_keys; ++k) {
    const LiteRtNvidiaRotatedGroupInlineKey& key = keys[k];
    if (key.d <= 0 || key.rot_d == nullptr ||
        (key.two_stage != 0 && key.two_stage != 1) ||
        (key.two_stage != 0 && key.rot_m == nullptr)) {
      return cudaErrorNotSupported;
    }
    const LiteRtNvidiaRotatedLinearRotationShape shape = {
        1, input_size, key.d, key.two_stage,
        kLiteRtNvidiaRotatedLinearRotationOutFp32};
    LiteRtNvidiaRotatedLinearRotationPlan plan = {};
    if (!LiteRtNvidiaPlanRotatedLinearRotation(
            &shape, x, key.rot_d, key.rot_m, &dummy_output, /*tiles=*/1,
            kInlineMaxDynamicSmem, &plan)) {
      return cudaErrorNotSupported;
    }
    // Always use kSwizzle=true in the inline kernel: rounding x_stride4 up to a
    // multiple of 8 keeps (c4 ^ (r & 7)) injective and in-bounds for every d
    // (including d = 16) while halving kernel instantiations and matching
    // RotatedGroupFusedKernel's register profile.
    const int32_t d4 = key.d >> 2;
    const int32_t m = input_size / key.d;
    const int32_t x_stride4 = (d4 + 7) & ~7;
    int32_t tile_stride4 = plan.tile_stride4;
    int32_t rd_stride4 = plan.rd_stride4;
    int32_t rm_stride4 = plan.rm_stride4;
    size_t smem_bytes = plan.smem_bytes;
    if (x_stride4 != plan.x_stride4) {
      const size_t base_bytes =
          static_cast<size_t>(m) *
          static_cast<size_t>(x_stride4 + tile_stride4) * sizeof(float4);
      if (base_bytes > kInlineMaxDynamicSmem) {
        tile_stride4 = key.two_stage != 0 ? d4 : 0;
      }
      const size_t min_base =
          static_cast<size_t>(m) *
          static_cast<size_t>(x_stride4 + tile_stride4) * sizeof(float4);
      if (min_base > kInlineMaxDynamicSmem) {
        return cudaErrorNotSupported;
      }
      const int32_t m4 = m >> 2;
      const int32_t pad_rd = (d4 & 1) == 0 ? (d4 + 1) : d4;
      const int32_t pad_rm = (m4 & 1) == 0 ? (m4 + 1) : m4;
      rd_stride4 = 0;
      rm_stride4 = 0;
      smem_bytes = min_base;
      auto try_stage = [&](int32_t try_rd, int32_t try_rm) -> bool {
        const size_t extra =
            (static_cast<size_t>(key.d) * static_cast<size_t>(try_rd) +
             (key.two_stage != 0
                  ? static_cast<size_t>(m) * static_cast<size_t>(try_rm)
                  : 0u)) *
            sizeof(float4);
        if (min_base + extra <= kInlineMaxDynamicSmem) {
          rd_stride4 = try_rd;
          rm_stride4 = key.two_stage != 0 ? try_rm : 0;
          smem_bytes = min_base + extra;
          return true;
        }
        return false;
      };
      if (key.two_stage != 0) {
        if (!try_stage(pad_rd, pad_rm) && !try_stage(d4, m4) &&
            !try_stage(pad_rd, 0)) {
          try_stage(d4, 0);
        }
      } else {
        if (!try_stage(pad_rd, 0)) {
          try_stage(d4, 0);
        }
      }
    }
    key_descs[k].x = static_cast<const uint2*>(x);
    key_descs[k].rot_d4 = reinterpret_cast<const float4*>(key.rot_d);
    key_descs[k].rot_m4 = reinterpret_cast<const float4*>(key.rot_m);
    key_descs[k].input_size = input_size;
    key_descs[k].d = key.d;
    key_descs[k].two_stage = key.two_stage;
    key_descs[k].x_stride4 = x_stride4;
    key_descs[k].tile_stride4 = tile_stride4;
    key_descs[k].rd_stride4 = rd_stride4;
    key_descs[k].rm_stride4 = rm_stride4;
    key_smem_bytes[k] = smem_bytes;
  }

  // Validate total blocks across all chunks before launching any chunk.
  int64_t grand_total_blocks = 0;
  for (int base = 0; base < num_members;
       base += kLiteRtNvidiaSubbyteGemvGroupMaxMembers) {
    const int chunk =
        (num_members - base) < kLiteRtNvidiaSubbyteGemvGroupMaxMembers
            ? (num_members - base)
            : kLiteRtNvidiaSubbyteGemvGroupMaxMembers;
    int64_t chunk_total_outputs = 0;
    for (int i = 0; i < chunk; ++i) {
      chunk_total_outputs += members[base + i].output_size;
    }
    const int32_t opb =
        SelectDynamicGroupOutputsPerBlock(rows, chunk_total_outputs);
    for (int i = 0; i < chunk; ++i) {
      const int32_t num_blocks = (members[base + i].output_size + opb - 1) / opb;
      grand_total_blocks += num_blocks;
      if (grand_total_blocks > kInlineMaxTotalBlocks) {
        return cudaErrorNotSupported;
      }
    }
  }
  if (grand_total_blocks <= 0) {
    return cudaErrorNotSupported;
  }

  for (int base = 0; base < num_members;
       base += kLiteRtNvidiaSubbyteGemvGroupMaxMembers) {
    const int chunk =
        (num_members - base) < kLiteRtNvidiaSubbyteGemvGroupMaxMembers
            ? (num_members - base)
            : kLiteRtNvidiaSubbyteGemvGroupMaxMembers;
    int64_t chunk_total_outputs = 0;
    for (int i = 0; i < chunk; ++i) {
      chunk_total_outputs += members[base + i].output_size;
    }
    const int32_t opb =
        SelectDynamicGroupOutputsPerBlock(rows, chunk_total_outputs);

    InlineArgs args = {};

    int uniform_bits = members[base].bit_width;
    int32_t chunk_blocks = 0;
    bool all_one_stage = true;
    bool all_two_stage = true;
    size_t smem_bytes = 0;
    for (int i = 0; i < chunk; ++i) {
      const LiteRtNvidiaSubbyteGemvGroupMember& src = members[base + i];
      const int32_t k = member_keys[base + i];
      if (src.bit_width != uniform_bits) {
        uniform_bits = 0;
      }
      if (keys[k].two_stage != 0) {
        all_one_stage = false;
      } else {
        all_two_stage = false;
      }
      if (key_smem_bytes[k] > smem_bytes) {
        smem_bytes = key_smem_bytes[k];
      }
      const int32_t num_blocks = (src.output_size + opb - 1) / opb;
      args.group.members[i] =
          MakeGroupMemberDesc(src, chunk_blocks, num_blocks, opb);
      args.member_keys[i] = key_descs[k];
      args.member_keys[i].end_block = chunk_blocks + num_blocks;
      chunk_blocks += num_blocks;
    }
    args.group.num_members = chunk;
    args.group.input_size = input_size;
    args.num_members = chunk;

    const int stage_mode = all_one_stage ? 0 : (all_two_stage ? 1 : 2);
    const cudaError_t status = LaunchRotatedGroupInlineStage(
        args, chunk_blocks, smem_bytes, opb, uniform_bits, stage_mode, stream);
    if (status != cudaSuccess) {
      return status;
    }
  }
  return cudaSuccess;
}

extern "C" bool LiteRtNvidiaInt8SwigluGemvSupports(int input_size, int rows,
                                                   int gate_first,
                                                   int gate_size) {
  return input_size > 0 && input_size % 16 == 0 && rows > 384 && rows <= 2048 &&
         gate_size > 0 && gate_size <= rows / 2 && gate_first >= 0 &&
         gate_first <= rows - 2 * gate_size;
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8SwigluGemv(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    void* gated, void* plain, int input_size, int rows, int gate_first,
    int gate_size, cudaStream_t stream) {
  if (!LiteRtNvidiaInt8SwigluGemvSupports(input_size, rows, gate_first,
                                          gate_size) ||
      activation == nullptr || packed_weights == nullptr || scales == nullptr ||
      gated == nullptr || (rows > 2 * gate_size && plain == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const int pre_blocks = (gate_first + 1) / 2;
  const int pair_end_block = pre_blocks + gate_size;
  const int post_rows = rows - gate_first - 2 * gate_size;
  const int total_blocks = pair_end_block + (post_rows + 1) / 2;

  Int8SwigluGemvArgs args = {};
  args.activation = static_cast<const __nv_bfloat16*>(activation);
  args.packed_weights = packed_weights;
  args.scales = static_cast<const __nv_bfloat16*>(scales);
  args.gated = static_cast<__nv_bfloat16*>(gated);
  args.plain = static_cast<__nv_bfloat16*>(plain);
  args.input_size = input_size;
  args.rows = rows;
  args.gate_first = gate_first;
  args.gate_size = gate_size;
  args.pre_blocks = pre_blocks;
  args.pair_end_block = pair_end_block;

  if (input_size >= kLongInputThreshold) {
    Bf16Int8SwigluGemvKernel<256><<<total_blocks, 256, 0, stream>>>(args);
  } else {
    Bf16Int8SwigluGemvKernel<128><<<total_blocks, 128, 0, stream>>>(args);
  }
  return cudaGetLastError();
}
