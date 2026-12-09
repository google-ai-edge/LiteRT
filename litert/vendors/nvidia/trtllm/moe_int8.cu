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

#include "litert/vendors/nvidia/trtllm/moe_int8.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "litert/vendors/nvidia/trtllm/int4_block_gemv.cuh"

namespace litert::nvidia::moe_int8 {
namespace {

constexpr int kWarpSize = 32;
constexpr unsigned kFullWarpMask = 0xffffffffu;
constexpr int kMaxTopK = 32;
constexpr int kMaxExperts = 1024;
constexpr int kChunk = 4;  // four int8 weights (uint32_t) per thread per step
constexpr int kHiddenThreads = 128;
constexpr int kHiddenTileRows = 4;
constexpr int kDownTileRows = 4;

size_t RoundUp256(size_t bytes) { return (bytes + 255) / 256 * 256; }

__device__ __forceinline__ float UnpackInt8(uint32_t word, int byte_index) {
  const uint32_t byte = (word >> (8 * byte_index)) & 0xffu;
  return static_cast<float>(static_cast<int32_t>(byte ^ 0x80u) - 128);
}

// Per-pair gated hidden projection:
//   hidden[pair][o] = Gelu(dot(x[row], gate[o * experts + e]) * gate_scale,
//                          shape.gate)
//                     * (dot(x[row], up[o * experts + e]) * up_scale)
// Each CTA computes up to kHiddenTileRows channels of one routed pair; threads
// accumulate kChunk elements per step in ascending order with fmaf, reduce
// each warp via __shfl_down_sync (offsets 16..1), and sum warp totals in
// ascending warp order. Out-of-range expert indices write zero rows.
__global__ void __launch_bounds__(kHiddenThreads)
    MoeInt8HiddenKernel(const __nv_bfloat16* __restrict__ activation,
                        const int8_t* __restrict__ gate,
                        const int8_t* __restrict__ up,
                        const float* __restrict__ gate_scale,
                        const float* __restrict__ up_scale,
                        const int32_t* __restrict__ top_indices,
                        float* __restrict__ hidden, LiteRtNvidiaMoeShape shape,
                        int hidden_tiles) {
  constexpr int kWarps = kHiddenThreads / kWarpSize;
  __shared__ float warp_gate[kHiddenTileRows][kWarps];
  __shared__ float warp_up[kHiddenTileRows][kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int block = static_cast<int>(blockIdx.x);
  const int pair = block / hidden_tiles;
  const int tile = block - pair * hidden_tiles;
  const int row = pair / shape.top_k;
  const int o0 = tile * kHiddenTileRows;
  const int rem = shape.hidden_dim - o0;
  const int valid = rem < kHiddenTileRows ? rem : kHiddenTileRows;

  const int expert = __ldg(top_indices + pair);
  if (expert < 0 || expert >= shape.experts) {
    if (tid < valid) {
      hidden[static_cast<size_t>(pair) * shape.hidden_dim + o0 + tid] = 0.0f;
    }
    return;
  }

  const uint2* act_vec = reinterpret_cast<const uint2*>(
      activation + static_cast<size_t>(row) * shape.model_dim);
  const uint32_t* gate_rows[kHiddenTileRows];
  const uint32_t* up_rows[kHiddenTileRows];
#pragma unroll
  for (int i = 0; i < kHiddenTileRows; ++i) {
    if (i < valid) {
      const size_t weight_row =
          static_cast<size_t>(o0 + i) * shape.experts + expert;
      gate_rows[i] = reinterpret_cast<const uint32_t*>(
          gate + weight_row * shape.model_dim);
      up_rows[i] =
          reinterpret_cast<const uint32_t*>(up + weight_row * shape.model_dim);
    } else {
      gate_rows[i] = nullptr;
      up_rows[i] = nullptr;
    }
  }

  const int chunks = shape.model_dim / kChunk;
  float gate_acc[kHiddenTileRows] = {};
  float up_acc[kHiddenTileRows] = {};
  for (int c = tid; c < chunks; c += kHiddenThreads) {
    const uint2 act_bits = __ldg(act_vec + c);
    __nv_bfloat162 b0;
    __nv_bfloat162 b1;
    *reinterpret_cast<uint32_t*>(&b0) = act_bits.x;
    *reinterpret_cast<uint32_t*>(&b1) = act_bits.y;
    const float2 a0 = __bfloat1622float2(b0);
    const float2 a1 = __bfloat1622float2(b1);
#pragma unroll
    for (int i = 0; i < kHiddenTileRows; ++i) {
      if (i < valid) {
        const uint32_t g_word = __ldg(gate_rows[i] + c);
        gate_acc[i] = fmaf(a0.x, UnpackInt8(g_word, 0), gate_acc[i]);
        gate_acc[i] = fmaf(a0.y, UnpackInt8(g_word, 1), gate_acc[i]);
        gate_acc[i] = fmaf(a1.x, UnpackInt8(g_word, 2), gate_acc[i]);
        gate_acc[i] = fmaf(a1.y, UnpackInt8(g_word, 3), gate_acc[i]);
        const uint32_t u_word = __ldg(up_rows[i] + c);
        up_acc[i] = fmaf(a0.x, UnpackInt8(u_word, 0), up_acc[i]);
        up_acc[i] = fmaf(a0.y, UnpackInt8(u_word, 1), up_acc[i]);
        up_acc[i] = fmaf(a1.x, UnpackInt8(u_word, 2), up_acc[i]);
        up_acc[i] = fmaf(a1.y, UnpackInt8(u_word, 3), up_acc[i]);
      }
    }
  }

  const int lane = tid % kWarpSize;
  const int warp = tid / kWarpSize;
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
    for (int i = 0; i < kHiddenTileRows; ++i) {
      gate_acc[i] += __shfl_down_sync(kFullWarpMask, gate_acc[i], offset);
      up_acc[i] += __shfl_down_sync(kFullWarpMask, up_acc[i], offset);
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < kHiddenTileRows; ++i) {
      warp_gate[i][warp] = gate_acc[i];
      warp_up[i][warp] = up_acc[i];
    }
  }
  __syncthreads();

  if (tid < valid) {
    float g_sum = 0.0f;
    float u_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      g_sum += warp_gate[tid][w];
      u_sum += warp_up[tid][w];
    }
    const size_t weight_row =
        static_cast<size_t>(o0 + tid) * shape.experts + expert;
    const float g = g_sum * __ldg(gate_scale + weight_row);
    const float u = u_sum * __ldg(up_scale + weight_row);
    hidden[static_cast<size_t>(pair) * shape.hidden_dim + o0 + tid] =
        litert::nvidia::int4_block::Gelu(g, shape.gate) * u;
  }
}

// Per-row down projection and weighted combine in one launch:
//   out[row][o] = bf16_rn(sum_{j: valid} (top_weights[pair] *
//                                         per_expert_scale[e]) *
//                         (dot(hidden[pair], down[o * experts + e]) *
//                          down_scale[o * experts + e]))
// Each CTA computes up to kDownTileRows output channels of one row; each warp
// reduces one slot j at a time with 32 lanes (offsets 16..1), and the final
// combine sums valid slots j = 0 .. top_k - 1 in ascending order with fmaf.
template <int kWarps>
__global__ void __launch_bounds__(kWarps* kWarpSize)
    MoeInt8DownKernel(const float* __restrict__ hidden,
                      const int8_t* __restrict__ down,
                      const float* __restrict__ down_scale,
                      const int32_t* __restrict__ top_indices,
                      const float* __restrict__ top_weights,
                      const float* __restrict__ per_expert_scale,
                      __nv_bfloat16* __restrict__ output,
                      LiteRtNvidiaMoeShape shape, int model_tiles) {
  __shared__ float slot_val[kMaxTopK][kDownTileRows];
  __shared__ float slot_weight[kMaxTopK];
  __shared__ int32_t slot_valid[kMaxTopK];

  const int tid = static_cast<int>(threadIdx.x);
  const int block = static_cast<int>(blockIdx.x);
  const int row = block / model_tiles;
  const int tile = block - row * model_tiles;
  const int o0 = tile * kDownTileRows;
  const int rem = shape.model_dim - o0;
  const int valid = rem < kDownTileRows ? rem : kDownTileRows;

  const int warp = tid / kWarpSize;
  const int lane = tid % kWarpSize;
  const int chunks = shape.hidden_dim / kChunk;

  for (int j = warp; j < shape.top_k; j += kWarps) {
    const int pair = row * shape.top_k + j;
    const int expert = __ldg(top_indices + pair);
    if (expert < 0 || expert >= shape.experts) {
      if (lane == 0) {
        slot_valid[j] = 0;
        slot_weight[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < kDownTileRows; ++i) {
          slot_val[j][i] = 0.0f;
        }
      }
      continue;
    }

    const auto* hidden_vec = reinterpret_cast<const float4*>(
        hidden + static_cast<size_t>(pair) * shape.hidden_dim);
    const uint32_t* weight_rows[kDownTileRows];
#pragma unroll
    for (int i = 0; i < kDownTileRows; ++i) {
      if (i < valid) {
        const size_t weight_row =
            static_cast<size_t>(o0 + i) * shape.experts + expert;
        weight_rows[i] = reinterpret_cast<const uint32_t*>(
            down + weight_row * shape.hidden_dim);
      } else {
        weight_rows[i] = nullptr;
      }
    }

    float acc[kDownTileRows] = {};
    for (int c = lane; c < chunks; c += kWarpSize) {
      const float4 h = __ldg(hidden_vec + c);
#pragma unroll
      for (int i = 0; i < kDownTileRows; ++i) {
        if (i < valid) {
          const uint32_t word = __ldg(weight_rows[i] + c);
          acc[i] = fmaf(h.x, UnpackInt8(word, 0), acc[i]);
          acc[i] = fmaf(h.y, UnpackInt8(word, 1), acc[i]);
          acc[i] = fmaf(h.z, UnpackInt8(word, 2), acc[i]);
          acc[i] = fmaf(h.w, UnpackInt8(word, 3), acc[i]);
        }
      }
    }

#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
#pragma unroll
      for (int i = 0; i < kDownTileRows; ++i) {
        acc[i] += __shfl_down_sync(kFullWarpMask, acc[i], offset);
      }
    }

    if (lane == 0) {
      slot_valid[j] = 1;
      slot_weight[j] =
          __ldg(top_weights + pair) * __ldg(per_expert_scale + expert);
#pragma unroll
      for (int i = 0; i < kDownTileRows; ++i) {
        if (i < valid) {
          const size_t weight_row =
              static_cast<size_t>(o0 + i) * shape.experts + expert;
          slot_val[j][i] = acc[i] * __ldg(down_scale + weight_row);
        } else {
          slot_val[j][i] = 0.0f;
        }
      }
    }
  }

  __syncthreads();

  if (tid < valid) {
    float sum = 0.0f;
    for (int j = 0; j < shape.top_k; ++j) {
      if (slot_valid[j] != 0) {
        sum = fmaf(slot_weight[j], slot_val[j][tid], sum);
      }
    }
    output[static_cast<size_t>(row) * shape.model_dim + o0 + tid] =
        __float2bfloat16_rn(sum);
  }
}

template <int kWarps>
cudaError_t LaunchDownWarps(const LiteRtNvidiaMoeShape& shape,
                            const LiteRtNvidiaMoeInt8Weights& weights,
                            const float* hidden, const int32_t* top_indices,
                            const float* top_weights,
                            const float* per_expert_scale,
                            __nv_bfloat16* output, int model_tiles,
                            unsigned grid_x, cudaStream_t stream) {
  MoeInt8DownKernel<kWarps><<<grid_x, kWarps * kWarpSize, 0, stream>>>(
      hidden, weights.down, weights.down_scale, top_indices, top_weights,
      per_expert_scale, output, shape, model_tiles);
  return cudaPeekAtLastError();
}

}  // namespace
}  // namespace litert::nvidia::moe_int8

extern "C" bool LiteRtNvidiaMoeInt8Supports(const LiteRtNvidiaMoeShape* shape) {
  using namespace litert::nvidia::moe_int8;
  if (shape == nullptr || shape->rows < 1 || shape->top_k < 1 ||
      shape->top_k > kMaxTopK || shape->experts < 1 ||
      shape->experts > kMaxExperts || shape->model_dim < kChunk ||
      shape->model_dim % kChunk != 0 || shape->hidden_dim < kChunk ||
      shape->hidden_dim % kChunk != 0 ||
      (shape->gate != 1 && shape->gate != 2 && shape->gate != 3)) {
    return false;
  }
  const int64_t pairs = static_cast<int64_t>(shape->rows) * shape->top_k;
  if (pairs > std::numeric_limits<int32_t>::max() / 4) {
    return false;
  }
  const int64_t hidden_tiles =
      (static_cast<int64_t>(shape->hidden_dim) + kHiddenTileRows - 1) /
      kHiddenTileRows;
  const int64_t model_tiles =
      (static_cast<int64_t>(shape->model_dim) + kDownTileRows - 1) /
      kDownTileRows;
  if (pairs * hidden_tiles > std::numeric_limits<int32_t>::max() ||
      static_cast<int64_t>(shape->rows) * model_tiles >
          std::numeric_limits<int32_t>::max()) {
    return false;
  }
  const uint64_t hidden_elements =
      static_cast<uint64_t>(pairs) * static_cast<uint64_t>(shape->hidden_dim);
  if (hidden_elements >
      (std::numeric_limits<size_t>::max() - 256) / sizeof(float)) {
    return false;
  }
  return true;
}

extern "C" size_t LiteRtNvidiaMoeInt8WorkspaceBytes(
    const LiteRtNvidiaMoeShape* shape) {
  using namespace litert::nvidia::moe_int8;
  if (!LiteRtNvidiaMoeInt8Supports(shape)) {
    return 0;
  }
  const size_t pairs =
      static_cast<size_t>(shape->rows) * static_cast<size_t>(shape->top_k);
  return RoundUp256(pairs * static_cast<size_t>(shape->hidden_dim) *
                    sizeof(float));
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt8Hidden(
    const LiteRtNvidiaMoeShape* shape,
    const LiteRtNvidiaMoeInt8Weights* weights, const void* activation,
    const int32_t* top_indices, void* workspace, cudaStream_t stream) {
  using namespace litert::nvidia::moe_int8;
  if (!LiteRtNvidiaMoeInt8Supports(shape) || weights == nullptr ||
      weights->gate == nullptr || weights->up == nullptr ||
      weights->gate_scale == nullptr || weights->up_scale == nullptr ||
      activation == nullptr || top_indices == nullptr || workspace == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int hidden_tiles =
      (shape->hidden_dim + kHiddenTileRows - 1) / kHiddenTileRows;
  const unsigned grid_x = static_cast<unsigned>(
      static_cast<int64_t>(shape->rows) * shape->top_k * hidden_tiles);
  MoeInt8HiddenKernel<<<grid_x, kHiddenThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(activation), weights->gate, weights->up,
      weights->gate_scale, weights->up_scale, top_indices,
      static_cast<float*>(workspace), *shape, hidden_tiles);
  return cudaPeekAtLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchMoeInt8Down(
    const LiteRtNvidiaMoeShape* shape,
    const LiteRtNvidiaMoeInt8Weights* weights, const void* workspace,
    const int32_t* top_indices, const float* top_weights,
    const float* per_expert_scale, void* output, cudaStream_t stream) {
  using namespace litert::nvidia::moe_int8;
  if (!LiteRtNvidiaMoeInt8Supports(shape) || weights == nullptr ||
      weights->down == nullptr || weights->down_scale == nullptr ||
      workspace == nullptr || top_indices == nullptr ||
      top_weights == nullptr || per_expert_scale == nullptr ||
      output == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int model_tiles =
      (shape->model_dim + kDownTileRows - 1) / kDownTileRows;
  const unsigned grid_x =
      static_cast<unsigned>(static_cast<int64_t>(shape->rows) * model_tiles);
  const auto* hidden = static_cast<const float*>(workspace);
  auto* typed_output = static_cast<__nv_bfloat16*>(output);
  switch (shape->top_k) {
    case 1:
      return LaunchDownWarps<1>(*shape, *weights, hidden, top_indices,
                                top_weights, per_expert_scale, typed_output,
                                model_tiles, grid_x, stream);
    case 2:
      return LaunchDownWarps<2>(*shape, *weights, hidden, top_indices,
                                top_weights, per_expert_scale, typed_output,
                                model_tiles, grid_x, stream);
    case 3:
      return LaunchDownWarps<3>(*shape, *weights, hidden, top_indices,
                                top_weights, per_expert_scale, typed_output,
                                model_tiles, grid_x, stream);
    case 4:
      return LaunchDownWarps<4>(*shape, *weights, hidden, top_indices,
                                top_weights, per_expert_scale, typed_output,
                                model_tiles, grid_x, stream);
    case 5:
      return LaunchDownWarps<5>(*shape, *weights, hidden, top_indices,
                                top_weights, per_expert_scale, typed_output,
                                model_tiles, grid_x, stream);
    case 6:
      return LaunchDownWarps<6>(*shape, *weights, hidden, top_indices,
                                top_weights, per_expert_scale, typed_output,
                                model_tiles, grid_x, stream);
    case 7:
      return LaunchDownWarps<7>(*shape, *weights, hidden, top_indices,
                                top_weights, per_expert_scale, typed_output,
                                model_tiles, grid_x, stream);
    default:
      return LaunchDownWarps<8>(*shape, *weights, hidden, top_indices,
                                top_weights, per_expert_scale, typed_output,
                                model_tiles, grid_x, stream);
  }
}
