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

// Shared device body computing OutputsPerBlock output channels of a
// per-channel subbyte GEMV. Used by both Bf16SubbytePerChannelGemvKernel and
// Bf16SubbyteGroupGemvKernel so the product arithmetic exists once.
template <int BitWidth, int Rows, int BlockSize, bool kNormed,
          int OutputsPerBlock, int SmemOutputs>
__device__ __forceinline__ void Bf16SubbytePerChannelGemvBody(
    const __nv_bfloat16* __restrict__ activation,
    const uint8_t* __restrict__ packed_weights,
    const __nv_bfloat16* __restrict__ scales,
    const float* __restrict__ norm_scale, float norm_eps, float norm_multiplier,
    __nv_bfloat16* __restrict__ output, int input_size, int output_size,
    int output_stride, int output_offset, int first_output_channel,
    float (*warp_sums)[SmemOutputs][BlockSize / kWarpSize],
    float (*warp_squares)[BlockSize / kWarpSize]) {
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  if (first_output_channel >= output_size) {
    return;
  }

  constexpr int kWeightsPerWord = 32 / BitWidth;
  constexpr uint32_t kMask = (1u << BitWidth) - 1;
  constexpr uint32_t kSignBit = 1u << (BitWidth - 1);
  const int packed_words_per_row = input_size / kWeightsPerWord;
  float accumulators[Rows][OutputsPerBlock] = {};
  float squares[Rows] = {};

  for (int packed_word = threadIdx.x; packed_word < packed_words_per_row;
       packed_word += blockDim.x) {
    uint32_t weights[OutputsPerBlock] = {};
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
    const __nv_bfloat162* activation_pairs[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
      activation_pairs[r] = reinterpret_cast<const __nv_bfloat162*>(
          activation + static_cast<int64_t>(r) * input_size +
          static_cast<int64_t>(packed_word) * kWeightsPerWord);
    }

#pragma unroll
    for (int pair_index = 0; pair_index < kWeightsPerWord / 2; ++pair_index) {
      float2 values[Rows];
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        values[r] = __bfloat1622float2(__ldg(activation_pairs[r] + pair_index));
      }
      if constexpr (kNormed) {
        const float2 norm_pair = __ldg(
            reinterpret_cast<const float2*>(
                norm_scale +
                static_cast<int64_t>(packed_word) * kWeightsPerWord) +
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
        const float weight0 =
            static_cast<float>(static_cast<int>((bits0 ^ kSignBit) - kSignBit));
        weights[row] >>= BitWidth;
        const uint32_t bits1 = weights[row] & kMask;
        const float weight1 =
            static_cast<float>(static_cast<int>((bits1 ^ kSignBit) - kSignBit));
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

  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
      for (int row = 0; row < OutputsPerBlock; ++row) {
        accumulators[r][row] +=
            __shfl_down_sync(kFullWarpMask, accumulators[r][row], offset);
      }
      if constexpr (kNormed) {
        squares[r] += __shfl_down_sync(kFullWarpMask, squares[r], offset);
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
    }
  }
  __syncthreads();

  if (warp == 0 && lane < OutputsPerBlock) {
    const int output_channel = first_output_channel + lane;
    if (output_channel < output_size) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      const float scale = __bfloat162float(__ldg(scales + output_channel));
#else
      const float scale = __bfloat162float(scales[output_channel]);
#endif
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
        output[static_cast<int64_t>(r) * output_stride + output_offset +
               output_channel] = __float2bfloat16_rn(value);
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
    const __nv_bfloat16* __restrict__ scales,
    const float* __restrict__ norm_scale, float norm_eps, float norm_multiplier,
    __nv_bfloat16* __restrict__ output, int input_size, int output_size) {
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  __shared__ float warp_sums[Rows][OutputsPerBlock][kWarpsPerBlock];
  __shared__ float warp_squares[Rows][kWarpsPerBlock];
  Bf16SubbytePerChannelGemvBody<BitWidth, Rows, BlockSize, kNormed,
                                OutputsPerBlock, OutputsPerBlock>(
      activation, packed_weights, scales, norm_scale, norm_eps, norm_multiplier,
      output, input_size, output_size, /*output_stride=*/output_size,
      /*output_offset=*/0,
      /*first_output_channel=*/static_cast<int>(blockIdx.x) * OutputsPerBlock,
      warp_sums, warp_squares);
}

struct GroupMemberDesc {
  const void* activation;
  const uint8_t* packed_weights;
  const void* scales;
  void* output;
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

template <int Rows, int BlockSize, int OutputsPerBlock>
__device__ __forceinline__ void DispatchGroupMemberBits(
    const GroupMemberDesc& member, int input_size, int first_output_channel,
    float (*warp_sums)[kOutputsPerBlock][BlockSize / kWarpSize]) {
  const auto* activation =
      static_cast<const __nv_bfloat16*>(member.activation);
  const auto* scales = static_cast<const __nv_bfloat16*>(member.scales);
  auto* output = static_cast<__nv_bfloat16*>(member.output);
  if (member.bit_width == 2) {
    Bf16SubbytePerChannelGemvBody<2, Rows, BlockSize, false, OutputsPerBlock,
                                  kOutputsPerBlock>(
        activation, member.packed_weights, scales, nullptr, 0.0f, 1.0f, output,
        input_size, member.output_size, member.output_stride,
        member.output_offset, first_output_channel, warp_sums, nullptr);
  } else if (member.bit_width == 4) {
    Bf16SubbytePerChannelGemvBody<4, Rows, BlockSize, false, OutputsPerBlock,
                                  kOutputsPerBlock>(
        activation, member.packed_weights, scales, nullptr, 0.0f, 1.0f, output,
        input_size, member.output_size, member.output_stride,
        member.output_offset, first_output_channel, warp_sums, nullptr);
  } else {
    Bf16SubbytePerChannelGemvBody<8, Rows, BlockSize, false, OutputsPerBlock,
                                  kOutputsPerBlock>(
        activation, member.packed_weights, scales, nullptr, 0.0f, 1.0f, output,
        input_size, member.output_size, member.output_stride,
        member.output_offset, first_output_channel, warp_sums, nullptr);
  }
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
        DispatchGroupMemberBits<Rows, BlockSize, 1>(
            member, args.input_size, first_output_channel, warp_sums);
        return;
      case 2:
        DispatchGroupMemberBits<Rows, BlockSize, 2>(
            member, args.input_size, first_output_channel, warp_sums);
        return;
      case 4:
        DispatchGroupMemberBits<Rows, BlockSize, 4>(
            member, args.input_size, first_output_channel, warp_sums);
        return;
      default:
        DispatchGroupMemberBits<Rows, BlockSize, kOutputsPerBlock>(
            member, args.input_size, first_output_channel, warp_sums);
        return;
    }
  } else {
    DispatchGroupMemberBits<Rows, BlockSize, kOutputsPerBlock>(
        member, args.input_size, first_output_channel, warp_sums);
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
                   const uint8_t* packed_weights, const __nv_bfloat16* scales,
                   const Norm& norm, __nv_bfloat16* output, int input_size,
                   int output_size, cudaStream_t stream) {
  const int blocks = (output_size + OutputsPerBlock - 1) / OutputsPerBlock;
  Bf16SubbytePerChannelGemvKernel<BitWidth, Rows, BlockSize, kNormed,
                                  OutputsPerBlock>
      <<<blocks, BlockSize, 0, stream>>>(activation, packed_weights, scales,
                                         norm.scale, norm.eps, norm.multiplier,
                                         output, input_size, output_size);
  return cudaPeekAtLastError();
}

template <int BitWidth, int BlockSize, bool kNormed>
cudaError_t LaunchRows(const __nv_bfloat16* activation,
                       const uint8_t* packed_weights,
                       const __nv_bfloat16* scales, const Norm& norm,
                       __nv_bfloat16* output, int rows, int input_size,
                       int output_size, cudaStream_t stream) {
  switch (rows) {
    case 1:
      switch (SelectOutputsPerBlock(rows, output_size)) {
        case 1:
          return Launch<BitWidth, 1, BlockSize, kNormed, 1>(
              activation, packed_weights, scales, norm, output, input_size,
              output_size, stream);
        case 2:
          return Launch<BitWidth, 1, BlockSize, kNormed, 2>(
              activation, packed_weights, scales, norm, output, input_size,
              output_size, stream);
        case 4:
          return Launch<BitWidth, 1, BlockSize, kNormed, 4>(
              activation, packed_weights, scales, norm, output, input_size,
              output_size, stream);
        default:
          return Launch<BitWidth, 1, BlockSize, kNormed, kOutputsPerBlock>(
              activation, packed_weights, scales, norm, output, input_size,
              output_size, stream);
      }
#define LITERT_NVIDIA_GEMV_ROWS_CASE(n)                               \
  case n:                                                             \
    return Launch<BitWidth, n, BlockSize, kNormed>(                   \
        activation, packed_weights, scales, norm, output, input_size, \
        output_size, stream);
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
cudaError_t LaunchGroupChunk(const GroupLaunchArgs& args, int total_blocks,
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

bool ValidateGroupMember(const LiteRtNvidiaSubbyteGemvGroupMember& m) {
  if (m.activation == nullptr || m.packed_weights == nullptr ||
      m.scales == nullptr || m.output == nullptr) {
    return false;
  }
  if (m.bit_width != 2 && m.bit_width != 4 && m.bit_width != 8) {
    return false;
  }
  if (m.output_size <= 0 || m.output_offset < 0 ||
      static_cast<int64_t>(m.output_stride) <
          static_cast<int64_t>(m.output_offset) + m.output_size) {
    return false;
  }
  if (m.act_mode != kLiteRtNvidiaSubbyteGemvActBf16Plain || m.centered != 0 ||
      m.tile_ranges != nullptr || m.num_tiles != 0) {
    return false;
  }
  return true;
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
  // uint32_t weight loads require a 16-value row stride. Gemma4 E2B decode
  // fully-connected dimensions satisfy this alignment.
  if (InvalidArguments(activation, packed_weights, scales, output, bit_width,
                       rows, input_size, output_size)) {
    return cudaErrorInvalidValue;
  }
  const auto* typed_activation = static_cast<const __nv_bfloat16*>(activation);
  const auto* typed_scales = static_cast<const __nv_bfloat16*>(scales);
  auto* typed_output = static_cast<__nv_bfloat16*>(output);
  const Norm norm;
  if (input_size >= kLongInputThreshold) {
    switch (bit_width) {
      case 2:
        return LaunchRows<2, 256, false>(typed_activation, packed_weights,
                                         typed_scales, norm, typed_output, rows,
                                         input_size, output_size, stream);
      case 4:
        return LaunchRows<4, 256, false>(typed_activation, packed_weights,
                                         typed_scales, norm, typed_output, rows,
                                         input_size, output_size, stream);
      default:
        return LaunchRows<8, 256, false>(typed_activation, packed_weights,
                                         typed_scales, norm, typed_output, rows,
                                         input_size, output_size, stream);
    }
  }
  switch (bit_width) {
    case 2:
      return LaunchRows<2, 128, false>(typed_activation, packed_weights,
                                       typed_scales, norm, typed_output, rows,
                                       input_size, output_size, stream);
    case 4:
      return LaunchRows<4, 128, false>(typed_activation, packed_weights,
                                       typed_scales, norm, typed_output, rows,
                                       input_size, output_size, stream);
    default:
      return LaunchRows<8, 128, false>(typed_activation, packed_weights,
                                       typed_scales, norm, typed_output, rows,
                                       input_size, output_size, stream);
  }
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRowsNormed(
    const void* activation, const uint8_t* packed_weights, const void* scales,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    void* output, int bit_width, int rows, int input_size, int output_size,
    cudaStream_t stream) {
  if (norm_scale == nullptr) {
    return LiteRtNvidiaLaunchBf16SubbytePerChannelGemvRows(
        activation, packed_weights, scales, output, bit_width, rows,
        input_size, output_size, stream);
  }
  // The fused norm is instantiated for the INT4 weights the models' norms
  // feed.
  if (InvalidArguments(activation, packed_weights, scales, output, bit_width,
                       rows, input_size, output_size) ||
      bit_width != 4 || norm_eps < 0.0f) {
    return cudaErrorInvalidValue;
  }
  const auto* typed_activation = static_cast<const __nv_bfloat16*>(activation);
  const auto* typed_scales = static_cast<const __nv_bfloat16*>(scales);
  auto* typed_output = static_cast<__nv_bfloat16*>(output);
  const Norm norm{norm_scale, norm_eps, norm_multiplier};
  if (input_size >= kLongInputThreshold) {
    return LaunchRows<4, 256, true>(typed_activation, packed_weights,
                                    typed_scales, norm, typed_output, rows,
                                    input_size, output_size, stream);
  }
  return LaunchRows<4, 128, true>(typed_activation, packed_weights,
                                  typed_scales, norm, typed_output, rows,
                                  input_size, output_size, stream);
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

  for (int base = 0; base < num_members;
       base += kLiteRtNvidiaSubbyteGemvGroupMaxMembers) {
    const int chunk =
        (num_members - base) < kLiteRtNvidiaSubbyteGemvGroupMaxMembers
            ? (num_members - base)
            : kLiteRtNvidiaSubbyteGemvGroupMaxMembers;
    GroupLaunchArgs args = {};
    args.num_members = chunk;
    args.input_size = input_size;
    int64_t total_blocks = 0;
    for (int i = 0; i < chunk; ++i) {
      const LiteRtNvidiaSubbyteGemvGroupMember& src = members[base + i];
      const int32_t opb = SelectOutputsPerBlock(rows, src.output_size);
      const int32_t num_blocks = (src.output_size + opb - 1) / opb;
      if (total_blocks + num_blocks > std::numeric_limits<int32_t>::max()) {
        return cudaErrorInvalidValue;
      }
      GroupMemberDesc& dst = args.members[i];
      dst.activation = src.activation;
      dst.packed_weights = src.packed_weights;
      dst.scales = src.scales;
      dst.output = src.output;
      dst.bit_width = src.bit_width;
      dst.output_size = src.output_size;
      dst.output_stride = src.output_stride;
      dst.output_offset = src.output_offset;
      dst.first_block = static_cast<int32_t>(total_blocks);
      dst.num_blocks = num_blocks;
      dst.outputs_per_block = opb;
      total_blocks += num_blocks;
    }
    const cudaError_t status =
        input_size >= kLongInputThreshold
            ? LaunchGroupChunk<256>(args, static_cast<int>(total_blocks), rows,
                                    stream)
            : LaunchGroupChunk<128>(args, static_cast<int>(total_blocks), rows,
                                    stream);
    if (status != cudaSuccess) {
      return status;
    }
  }
  return cudaSuccess;
}
