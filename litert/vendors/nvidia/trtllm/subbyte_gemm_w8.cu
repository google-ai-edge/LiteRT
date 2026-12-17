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

// FP16 tensor-core GEMM of BF16 activation rows with signed INT8 per-channel
// row-major weights [output_size, input_size] and BF16 per-channel scales.
//
// Reuses LiteRtNvidiaLaunchGemmScaleRowsNormed (subbyte_gemm.cu) to scale each
// activation row by a power of two into (-1, 1) as FP16 in 128-row tiles,
// stages raw INT8 weights into shared memory with a 3-stage cp.async pipeline,
// converts INT8 pairs exactly to FP16 in registers, and accumulates in FP16
// over 128 input dims (|sum| <= 128 * 128 = 16,384 < 65,504) before flushing
// to FP32. Selects a bit-identical 64x64 tile when the 128x128 grid has fewer
// blocks than device SMs.

#include "litert/vendors/nvidia/trtllm/subbyte_gemm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {

constexpr int kBlockRows = 128;  // ScaleRowsKernel's tile height
constexpr int kChunk = 64;       // input dims staged per pipeline stage
constexpr int kSlices = kChunk / 16;
constexpr int kStages = 3;
// Padded shared-memory row strides avoid bank conflicts on ldmatrix (FP16
// activations) and per-lane uint16_t loads (INT8 weights) while keeping every
// 16-byte cp.async destination 16-byte aligned.
constexpr int kRowBytes = kChunk * 2 + 16;    // 144 B
constexpr int kWeightRowBytes = kChunk + 16;  // 80 B

template <int kTileRows, int kTileCols>
constexpr size_t SharedBytesForTile() {
  return static_cast<size_t>(kStages) *
         (static_cast<size_t>(kTileRows) * kRowBytes +
          static_cast<size_t>(kTileCols) * kWeightRowBytes);
}

constexpr size_t kLargeSharedBytes = SharedBytesForTile<128, 128>();  // 86,016
constexpr size_t kSmallSharedBytes = SharedBytesForTile<64, 64>();    // 43,008

__device__ __forceinline__ void Mma(uint32_t& d0, uint32_t& d1, uint32_t a0,
                                    uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void LoadMatrixX4(uint32_t& r0, uint32_t& r1,
                                             uint32_t& r2, uint32_t& r3,
                                             const void* shared_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(address));
}

__device__ __forceinline__ void CopyAsync16(void* shared_pointer,
                                            const void* global_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(address), "l"(global_pointer)
               : "memory");
}

__device__ __forceinline__ void CopyAsync16Ahead(void* shared_pointer,
                                                 const void* global_pointer) {
  const uint32_t address =
      static_cast<uint32_t>(__cvta_generic_to_shared(shared_pointer));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
               :
               : "r"(address), "l"(global_pointer)
               : "memory");
}

__device__ __forceinline__ void CommitAsync() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void WaitAsync() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void WaitAsyncButOne() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ float2 UnpackHalves(uint32_t word) {
  return __half22float2(*reinterpret_cast<const __half2*>(&word));
}

// Converts two signed INT8 values packed in `pair` into two exact FP16 values:
// 1024 + (uint8(b) ^ 0x80) - 1152 == int8(b) for every b in [-128, 127].
__device__ __forceinline__ uint32_t Int8PairToHalf2(uint16_t pair) {
  const uint32_t spread =
      __byte_perm(static_cast<uint32_t>(pair), 0u, 0x4140u);
  const uint32_t bits = spread ^ 0x64806480u;
  const __half2 bias =
      __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
  const __half2 value =
      __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
  return *reinterpret_cast<const uint32_t*>(&value);
}

// Dense per-channel INT8-weight FP16 tensor-core GEMM parameterized by tile
// size (128x128 with 8 warps, or 64x64 with 4 warps). Both instantiations
// execute identical m16n8k16 slices and 128-dim FP32 flushes in the same order,
// producing bit-identical outputs.
template <int kTileRows, int kTileCols, int kThreads, int kWarpRows,
          int kWarpCols, int kMinBlocks>
__global__ void __launch_bounds__(kThreads, kMinBlocks)
    Int8WeightGemmKernel(const __half* __restrict__ activation,
                         const uint8_t* __restrict__ weights,
                         const __nv_bfloat16* __restrict__ scales,
                         const float* __restrict__ row_scale, int input_size,
                         int output_size,
                         __nv_bfloat16* __restrict__ output) {
  static_assert(kBlockRows % kTileRows == 0, "Tile rows must divide 128");
  static_assert(kWarpRows * kWarpCols * 32 == kThreads,
                "Warp grid must match block threads");
  static_assert(kTileRows % (kWarpRows * 16) == 0,
                "Warp row span must be a multiple of 16");
  static_assert(kTileCols % (kWarpCols * 8) == 0,
                "Warp col span must be a multiple of 8");

  constexpr int kWarpRowGroups = (kTileRows / kWarpRows) / 16;
  constexpr int kWarpColGroups = (kTileCols / kWarpCols) / 8;
  constexpr size_t kActivationStageBytes =
      static_cast<size_t>(kTileRows) * kRowBytes;
  constexpr size_t kWeightStageBytes =
      static_cast<size_t>(kTileCols) * kWeightRowBytes;
  constexpr int kActVecsPerRow = kChunk / 8;
  constexpr int kActRowStep = kThreads / kActVecsPerRow;
  constexpr int kActIters = kTileRows / kActRowStep;
  constexpr int kWeightVecsPerRow = kChunk / 16;
  constexpr int kWeightRowStep = kThreads / kWeightVecsPerRow;
  constexpr int kWeightIters = kTileCols / kWeightRowStep;

  static_assert(kTileRows % kActRowStep == 0,
                "Activation copy rows must tile evenly");
  static_assert(kTileCols % kWeightRowStep == 0,
                "Weight copy rows must tile evenly");

  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* activation_s = smem;
  unsigned char* weight_s = smem + kStages * kActivationStageBytes;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = static_cast<int>(blockIdx.x) * kTileRows;
  const int tile = m0 / kBlockRows;
  const int tile_row_base = m0 % kBlockRows;
  const int n0 = static_cast<int>(blockIdx.y) * kTileCols;
  const int chunks = input_size / kChunk;

  const int act_row = tid / kActVecsPerRow;
  const int act_vec = tid % kActVecsPerRow;
  const __half* activation_base =
      activation + static_cast<size_t>(tile) * kBlockRows * input_size +
      static_cast<size_t>(tile_row_base + act_row) * kChunk + act_vec * 8;
  unsigned char* activation_dst =
      activation_s + act_row * kRowBytes + act_vec * 16;

  const int w_row = tid / kWeightVecsPerRow;
  const int w_vec = tid % kWeightVecsPerRow;
  unsigned char* weight_dst =
      weight_s + w_row * kWeightRowBytes + w_vec * 16;
  const uint8_t* weight_src[kWeightIters];
#pragma unroll
  for (int j = 0; j < kWeightIters; ++j) {
    const int channel = min(n0 + w_row + j * kWeightRowStep, output_size - 1);
    weight_src[j] =
        weights + static_cast<size_t>(channel) * input_size + w_vec * 16;
  }

  auto copy_chunk = [&](int chunk, int stage) {
#pragma unroll
    for (int j = 0; j < kActIters; ++j) {
      CopyAsync16(activation_dst + stage * kActivationStageBytes +
                      j * kActRowStep * kRowBytes,
                  activation_base +
                      static_cast<size_t>(chunk) * kBlockRows * kChunk +
                      j * kActRowStep * kChunk);
    }
#pragma unroll
    for (int j = 0; j < kWeightIters; ++j) {
      CopyAsync16Ahead(
          weight_dst + stage * kWeightStageBytes +
              j * kWeightRowStep * kWeightRowBytes,
          weight_src[j] + static_cast<size_t>(chunk) * kChunk);
    }
  };

  const int warp_row = (warp / kWarpCols) * (kTileRows / kWarpRows);
  const int warp_col = (warp % kWarpCols) * (kTileCols / kWarpCols);
  const unsigned char* activation_lane =
      activation_s +
      (warp_row + (lane & 7) + ((lane >> 3) & 1) * 8) * kRowBytes +
      (lane >> 4) * 16;
  const unsigned char* weight_lane =
      weight_s + (warp_col + g) * kWeightRowBytes + 2 * t;

  float acc[kWarpRowGroups][kWarpColGroups][4];
  uint32_t sums[kWarpRowGroups][kWarpColGroups][2];
#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      acc[rg][cg][0] = acc[rg][cg][1] = acc[rg][cg][2] = acc[rg][cg][3] = 0.0f;
      sums[rg][cg][0] = sums[rg][cg][1] = 0;
    }
  }

  struct Operands {
    uint32_t a[kWarpRowGroups][4];
    uint32_t b[kWarpColGroups][2];
  };
  auto load_operands = [&](int stage, int slice, Operands& operands) {
    const unsigned char* a_slice =
        activation_lane + stage * kActivationStageBytes + slice * 32;
#pragma unroll
    for (int rg = 0; rg < kWarpRowGroups; ++rg) {
      LoadMatrixX4(operands.a[rg][0], operands.a[rg][1], operands.a[rg][2],
                   operands.a[rg][3], a_slice + rg * 16 * kRowBytes);
    }
    const unsigned char* b_slice =
        weight_lane + stage * kWeightStageBytes + slice * 16;
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      const unsigned char* row_ptr = b_slice + cg * 8 * kWeightRowBytes;
      operands.b[cg][0] =
          Int8PairToHalf2(*reinterpret_cast<const uint16_t*>(row_ptr));
      operands.b[cg][1] =
          Int8PairToHalf2(*reinterpret_cast<const uint16_t*>(row_ptr + 8));
    }
  };

  copy_chunk(0, 0);
  CommitAsync();
  if (chunks > 1) {
    copy_chunk(1, 1);
  }
  CommitAsync();
  WaitAsyncButOne();
  __syncthreads();

  int stage = 0;
  for (int chunk = 0; chunk < chunks; ++chunk) {
    if (chunk + 2 < chunks) {
      copy_chunk(chunk + 2, stage == 0 ? 2 : stage - 1);
    }
    CommitAsync();
    Operands operands;
    load_operands(stage, 0, operands);
#pragma unroll
    for (int slice = 0; slice < kSlices; ++slice) {
      Operands next;
      if (slice + 1 < kSlices) {
        load_operands(stage, slice + 1, next);
      }
#pragma unroll
      for (int cg = 0; cg < kWarpColGroups; ++cg) {
#pragma unroll
        for (int rg = 0; rg < kWarpRowGroups; ++rg) {
          Mma(sums[rg][cg][0], sums[rg][cg][1], operands.a[rg][0],
              operands.a[rg][1], operands.a[rg][2], operands.a[rg][3],
              operands.b[cg][0], operands.b[cg][1]);
        }
      }
      if (slice + 1 < kSlices) {
        operands = next;
      }
    }
    // Flush FP16 partial sums to FP32 every two chunks (128 input dims).
    if ((chunk & 1) != 0 || chunk + 1 == chunks) {
#pragma unroll
      for (int rg = 0; rg < kWarpRowGroups; ++rg) {
#pragma unroll
        for (int cg = 0; cg < kWarpColGroups; ++cg) {
          const float2 lo = UnpackHalves(sums[rg][cg][0]);
          const float2 hi = UnpackHalves(sums[rg][cg][1]);
          acc[rg][cg][0] += lo.x;
          acc[rg][cg][1] += lo.y;
          acc[rg][cg][2] += hi.x;
          acc[rg][cg][3] += hi.y;
          sums[rg][cg][0] = sums[rg][cg][1] = 0;
        }
      }
    }
    WaitAsyncButOne();
    __syncthreads();
    stage = stage == kStages - 1 ? 0 : stage + 1;
  }
  WaitAsync();

#pragma unroll
  for (int rg = 0; rg < kWarpRowGroups; ++rg) {
    const int row = warp_row + rg * 16 + g;
    const float unscale_lo = 1.0f / row_scale[m0 + row];
    const float unscale_hi = 1.0f / row_scale[m0 + row + 8];
    __nv_bfloat16* out_lo =
        output + static_cast<size_t>(m0 + row) * output_size;
    __nv_bfloat16* out_hi = out_lo + static_cast<size_t>(8) * output_size;
#pragma unroll
    for (int cg = 0; cg < kWarpColGroups; ++cg) {
      const int n = n0 + warp_col + cg * 8 + 2 * t;
      if (n >= output_size) continue;
      const float2 scale = __bfloat1622float2(
          *reinterpret_cast<const __nv_bfloat162*>(scales + n));
      *reinterpret_cast<__nv_bfloat162*>(out_lo + n) = __floats2bfloat162_rn(
          acc[rg][cg][0] * scale.x * unscale_lo,
          acc[rg][cg][1] * scale.y * unscale_lo);
      *reinterpret_cast<__nv_bfloat162*>(out_hi + n) = __floats2bfloat162_rn(
          acc[rg][cg][2] * scale.x * unscale_hi,
          acc[rg][cg][3] * scale.y * unscale_hi);
    }
  }
}

size_t ScaleBytes(int rows) {
  return (static_cast<size_t>(rows) * sizeof(float) + 255) / 256 * 256;
}

constexpr int kMaxCachedDevices = 64;

cudaError_t EnsureDeviceConfigured(int& multiprocessors) {
  static std::atomic<int> cached_sms[kMaxCachedDevices] = {};
  int device = -1;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  const bool cacheable = device >= 0 && device < kMaxCachedDevices;
  if (cacheable) {
    const int sms = cached_sms[device].load(std::memory_order_acquire);
    if (sms > 0) {
      multiprocessors = sms;
      return cudaSuccess;
    }
  }
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  const bool swapped =
      cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
  status = cudaFuncSetAttribute(Int8WeightGemmKernel<128, 128, 256, 2, 4, 1>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize,
                                static_cast<int>(kLargeSharedBytes));
  if (status == cudaSuccess) {
    status = cudaFuncSetAttribute(Int8WeightGemmKernel<64, 64, 128, 2, 2, 2>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(kSmallSharedBytes));
  }
  int sms = 0;
  if (status == cudaSuccess) {
    status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                    device);
  }
  if (swapped) {
    static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  if (status != cudaSuccess) return status;
  if (cacheable && sms > 0) {
    cached_sms[device].store(sms, std::memory_order_release);
  }
  multiprocessors = sms;
  return cudaSuccess;
}

}  // namespace

extern "C" bool LiteRtNvidiaInt8WeightGemmAvailable() {
  int device = 0;
  int major = 0;
  int shared_memory = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                device) == cudaSuccess &&
         cudaDeviceGetAttribute(&shared_memory,
                                cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                device) == cudaSuccess &&
         major >= 8 && static_cast<size_t>(shared_memory) >= kLargeSharedBytes;
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    int32_t tile_size, cudaStream_t stream) {
  if (!LiteRtNvidiaSubbyteGemmSupports(shape) || shape->weight_bits != 8 ||
      activation == nullptr || weights == nullptr || scales == nullptr ||
      output == nullptr || workspace == nullptr ||
      (norm_scale != nullptr && norm_eps < 0.0f) ||
      (tile_size != 0 && tile_size != 64 && tile_size != 128)) {
    return cudaErrorInvalidValue;
  }
  int multiprocessors = 0;
  cudaError_t status = EnsureDeviceConfigured(multiprocessors);
  if (status != cudaSuccess) return status;
  float* row_scale = static_cast<float*>(workspace);
  void* scaled = static_cast<char*>(workspace) + ScaleBytes(shape->rows);
  status = LiteRtNvidiaLaunchGemmScaleRowsNormed(
      activation, nullptr, shape->rows, shape->input_size, norm_scale, norm_eps,
      norm_multiplier, row_scale, scaled, stream);
  if (status != cudaSuccess) return status;

  const bool use_small =
      tile_size == 64 ||
      (tile_size == 0 && multiprocessors > 0 &&
       LiteRtNvidiaSubbyteGemmBlocks(shape) < multiprocessors);
  if (use_small) {
    const dim3 grid(shape->rows / 64, (shape->output_size + 63) / 64);
    Int8WeightGemmKernel<64, 64, 128, 2, 2, 2>
        <<<grid, 128, kSmallSharedBytes, stream>>>(
            static_cast<const __half*>(scaled), weights,
            static_cast<const __nv_bfloat16*>(scales), row_scale,
            shape->input_size, shape->output_size,
            static_cast<__nv_bfloat16*>(output));
  } else {
    const dim3 grid(shape->rows / 128, (shape->output_size + 127) / 128);
    Int8WeightGemmKernel<128, 128, 256, 2, 4, 1>
        <<<grid, 256, kLargeSharedBytes, stream>>>(
            static_cast<const __half*>(scaled), weights,
            static_cast<const __nv_bfloat16*>(scales), row_scale,
            shape->input_size, shape->output_size,
            static_cast<__nv_bfloat16*>(output));
  }
  return cudaGetLastError();
}

extern "C" cudaError_t LiteRtNvidiaLaunchBf16Int8GemmNormed(
    const LiteRtNvidiaGemmShape* shape, const void* activation,
    const float* norm_scale, float norm_eps, float norm_multiplier,
    const uint8_t* weights, const void* scales, void* output, void* workspace,
    cudaStream_t stream) {
  return LiteRtNvidiaLaunchBf16Int8GemmNormedTile(
      shape, activation, norm_scale, norm_eps, norm_multiplier, weights, scales,
      output, workspace, /*tile_size=*/0, stream);
}
