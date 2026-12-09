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

#include "litert/vendors/nvidia/trtllm/rotated_linear_prologue.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace litert::nvidia::rotated_linear_prologue {
namespace {

constexpr int kWarpSize = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarpSize;
constexpr unsigned kFullWarpMask = 0xffffffffu;
constexpr int32_t kMaxInputSize = 8192;
constexpr int32_t kMaxFactor = 256;
// Default per-block dynamic shared memory threshold before opting in to the
// extended per-block shared memory limit (static smem is ~1.1 KiB, so 44 KiB
// dynamic stays safely below the 48 KiB default across SM 8.x/12.0).
constexpr size_t kDefaultSafeDynamicSmem = 44 * 1024;
constexpr size_t kMaxDynamicSmem =
    2 * static_cast<size_t>(kMaxInputSize) * sizeof(float);

__device__ __forceinline__ float Bf16BitsToFloat(uint16_t bits) {
  return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Rounds to nearest integer with ties to even, canonicalizing -0.0f to +0.0f
// so quantized integers match the host reference bit-for-bit.
__device__ __forceinline__ float RoundHalfToEven(float value) {
  const float rounded = rintf(value);
  return rounded == 0.0f ? 0.0f : rounded;
}

__device__ __forceinline__ float ClampInt8(float value) {
  return fminf(fmaxf(value, -128.0f), 127.0f);
}

// One CTA per activation row. Dynamic shared memory holds one buffer of
// `input_size` floats when d == 0, or two buffers (buf_a, buf_b) of
// `input_size` floats each when d > 0. Every FP32 fmaf and reduction order is
// reproduced bit-for-bit by trtllm/rotated_linear_prologue_reference.h.
__global__ void __launch_bounds__(kThreads)
    RotatedLinearPrologueKernel(const uint16_t* __restrict__ x,
                                const float* __restrict__ rot_d,
                                const float* __restrict__ rot_m,
                                __nv_bfloat16* __restrict__ activation,
                                float* __restrict__ row_scale,
                                float* __restrict__ row_sum, int32_t input_size,
                                int32_t d, int32_t two_stage, int32_t quant,
                                int32_t emit) {
  extern __shared__ float smem[];
  __shared__ float stage_scales[kMaxFactor];
  __shared__ float warp_min[kWarps];
  __shared__ float warp_max[kWarps];
  __shared__ float warp_sum[kWarps];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kWarpSize;
  const int warp = tid / kWarpSize;
  const size_t row = static_cast<size_t>(blockIdx.x);
  const size_t row_offset = row * static_cast<size_t>(input_size);

  float* buf_a = smem;
  float* buf_b = d > 0 ? smem + input_size : nullptr;

  // Load BF16 row into FP32 shared memory.
  const uint16_t* x_row = x + row_offset;
  for (int k = tid; k < input_size; k += kThreads) {
    buf_a[k] = Bf16BitsToFloat(__ldg(x_row + k));
  }
  __syncthreads();

  float* final_buf = buf_a;
  if (d > 0) {
    const int m = input_size / d;

    // Stage d: treat row as [m, d] and compute
    //   y[b][o] = sum_{i=0..d-1} in[b][i] * rot_d[o * d + i].
    // Process in strips of at most kMaxFactor blocks so QuantAll block scales
    // always fit in stage_scales[kMaxFactor] even when two_stage == 0 and
    // m > kMaxFactor.
    for (int b0 = 0; b0 < m; b0 += kMaxFactor) {
      const int rem = m - b0;
      const int strip_blocks = rem < kMaxFactor ? rem : kMaxFactor;
      if (quant == kLiteRtNvidiaRotatedLinearQuantAll) {
        for (int lb = tid; lb < strip_blocks; lb += kThreads) {
          float* block_ptr = buf_a + (b0 + lb) * d;
          float b_min = 0.0f;
          float b_max = 0.0f;
          for (int i = 0; i < d; ++i) {
            const float val = block_ptr[i];
            b_min = fminf(b_min, val);
            b_max = fmaxf(b_max, val);
          }
          const float range = b_max - b_min;
          const float scale = __fdiv_rn(range, 255.0f);
          const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
          const float zp =
              ClampInt8(RoundHalfToEven(fmaf(-b_min, inv, -128.0f)));
          stage_scales[lb] = scale;
          for (int i = 0; i < d; ++i) {
            const float q =
                ClampInt8(RoundHalfToEven(fmaf(block_ptr[i], inv, zp)));
            block_ptr[i] = q - zp;
          }
        }
        __syncthreads();
      }

      // Map adjacent threads to consecutive blocks with the same output channel
      // `o` so rot_d[o * d + i] broadcasts across lanes in a warp.
      const int strip_elems = strip_blocks * d;
      for (int idx = tid; idx < strip_elems; idx += kThreads) {
        const int o = idx / strip_blocks;
        const int lb = idx - o * strip_blocks;
        const int b = b0 + lb;
        const float* block_ptr = buf_a + b * d;
        const float* rot_row = rot_d + o * d;
        float acc = 0.0f;
        for (int i = 0; i < d; ++i) {
          acc = fmaf(block_ptr[i], __ldg(rot_row + i), acc);
        }
        if (quant == kLiteRtNvidiaRotatedLinearQuantAll) {
          acc *= stage_scales[lb];
        }
        buf_b[b * d + o] = acc;
      }
      __syncthreads();
    }

    if (two_stage != 0) {
      // Stage m: treat buf_b as [m, d] (both m and d <= kMaxFactor) and compute
      //   z[p][j] = sum_{k=0..m-1} rot_m[p * m + k] * in[k][j].
      if (quant == kLiteRtNvidiaRotatedLinearQuantAll) {
        for (int j = tid; j < d; j += kThreads) {
          float c_min = 0.0f;
          float c_max = 0.0f;
          for (int k = 0; k < m; ++k) {
            const float val = buf_b[k * d + j];
            c_min = fminf(c_min, val);
            c_max = fmaxf(c_max, val);
          }
          const float range = c_max - c_min;
          const float scale = __fdiv_rn(range, 255.0f);
          const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
          const float zp =
              ClampInt8(RoundHalfToEven(fmaf(-c_min, inv, -128.0f)));
          stage_scales[j] = scale;
          for (int k = 0; k < m; ++k) {
            const float q =
                ClampInt8(RoundHalfToEven(fmaf(buf_b[k * d + j], inv, zp)));
            buf_b[k * d + j] = q - zp;
          }
        }
        __syncthreads();
      }

      // Adjacent threads vary `j` (conflict-free shared reads/writes) while
      // broadcasting rot_m[p * m + k] across lanes.
      for (int idx = tid; idx < input_size; idx += kThreads) {
        const int p = idx / d;
        const int j = idx - p * d;
        const float* rot_row = rot_m + p * m;
        float acc = 0.0f;
        for (int k = 0; k < m; ++k) {
          acc = fmaf(__ldg(rot_row + k), buf_b[k * d + j], acc);
        }
        if (quant == kLiteRtNvidiaRotatedLinearQuantAll) {
          acc *= stage_scales[j];
        }
        buf_a[idx] = acc;
      }
      __syncthreads();
      final_buf = buf_a;
    } else {
      final_buf = buf_b;
    }
  }

  // CTA reduction over the float rotated row: min, max, and float row_sum.
  float t_min = 0.0f;
  float t_max = 0.0f;
  float t_sum = 0.0f;
  for (int k = tid; k < input_size; k += kThreads) {
    const float val = final_buf[k];
    t_min = fminf(t_min, val);
    t_max = fmaxf(t_max, val);
    t_sum += val;
  }

#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    t_min = fminf(t_min, __shfl_down_sync(kFullWarpMask, t_min, offset));
    t_max = fmaxf(t_max, __shfl_down_sync(kFullWarpMask, t_max, offset));
    t_sum += __shfl_down_sync(kFullWarpMask, t_sum, offset);
  }
  if (lane == 0) {
    warp_min[warp] = t_min;
    warp_max[warp] = t_max;
    warp_sum[warp] = t_sum;
  }
  __syncthreads();

  float rmin = 0.0f;
  float rmax = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    rmin = fminf(rmin, warp_min[w]);
    rmax = fmaxf(rmax, warp_max[w]);
  }
  if (tid == 0) {
    float total_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      total_sum += warp_sum[w];
    }
    row_sum[row] = total_sum;
  }

  __nv_bfloat16* out_row = activation + row_offset;
  if (quant == kLiteRtNvidiaRotatedLinearQuantNone) {
    if (tid == 0) {
      row_scale[row] = 1.0f;
    }
    for (int k = tid; k < input_size; k += kThreads) {
      out_row[k] = __float2bfloat16_rn(final_buf[k]);
    }
    return;
  }

  const float range = rmax - rmin;
  const float scale = __fdiv_rn(range, 255.0f);
  const float inv = __fdiv_rn(255.0f, fmaxf(range, 1e-30f));
  const float zp = ClampInt8(RoundHalfToEven(fmaf(-rmin, inv, -128.0f)));
  if (tid == 0) {
    row_scale[row] = scale;
  }
  const bool emit_int = (emit == kLiteRtNvidiaRotatedLinearEmitInteger);
  for (int k = tid; k < input_size; k += kThreads) {
    const float q = ClampInt8(RoundHalfToEven(fmaf(final_buf[k], inv, zp)));
    const float diff = q - zp;
    const float out_val = emit_int ? diff : (diff * scale);
    out_row[k] = __float2bfloat16_rn(out_val);
  }
}

// Opts in to extended dynamic shared memory once per device when needed,
// using relaxed capture mode so first-time launch during CUDA graph capture
// remains capture-safe (matching subbyte_gemm.cu).
cudaError_t EnsureDynamicSharedMemory(size_t smem_bytes) {
  if (smem_bytes <= kDefaultSafeDynamicSmem) {
    return cudaSuccess;
  }
  int device = 0;
  const cudaError_t dev_status = cudaGetDevice(&device);
  if (dev_status != cudaSuccess) {
    return dev_status;
  }
  constexpr int kMaxDevices = 64;
  static std::atomic<int> attribute_set[kMaxDevices]{};
  const bool cacheable = device >= 0 && device < kMaxDevices;
  if (!cacheable ||
      attribute_set[device].load(std::memory_order_acquire) == 0) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool swapped =
        cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess;
    const cudaError_t status = cudaFuncSetAttribute(
        RotatedLinearPrologueKernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kMaxDynamicSmem));
    if (swapped) {
      static_cast<void>(cudaThreadExchangeStreamCaptureMode(&mode));
    }
    if (status != cudaSuccess) {
      return status;
    }
    if (cacheable) {
      attribute_set[device].store(1, std::memory_order_release);
    }
  }
  return cudaSuccess;
}

}  // namespace
}  // namespace litert::nvidia::rotated_linear_prologue

extern "C" bool LiteRtNvidiaRotatedLinearPrologueSupports(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (shape == nullptr || shape->rows < 1 || shape->input_size < 1 ||
      shape->input_size > kMaxInputSize ||
      (shape->two_stage != 0 && shape->two_stage != 1) ||
      shape->quant < kLiteRtNvidiaRotatedLinearQuantNone ||
      shape->quant > kLiteRtNvidiaRotatedLinearQuantAll ||
      (shape->emit != kLiteRtNvidiaRotatedLinearEmitDequantized &&
       shape->emit != kLiteRtNvidiaRotatedLinearEmitInteger)) {
    return false;
  }
  if (shape->d == 0) {
    return shape->two_stage == 0;
  }
  if (shape->d < 1 || shape->d > kMaxFactor ||
      shape->input_size % shape->d != 0) {
    return false;
  }
  const int32_t m = shape->input_size / shape->d;
  if (shape->two_stage != 0 && m > kMaxFactor) {
    return false;
  }
  return true;
}

extern "C" cudaError_t LiteRtNvidiaLaunchRotatedLinearPrologue(
    const LiteRtNvidiaRotatedLinearPrologueShape* shape, const void* x,
    const float* rot_d, const float* rot_m, void* activation,
    float* row_scale, float* row_sum, cudaStream_t stream) {
  using namespace litert::nvidia::rotated_linear_prologue;
  if (!LiteRtNvidiaRotatedLinearPrologueSupports(shape) || x == nullptr ||
      activation == nullptr || row_scale == nullptr || row_sum == nullptr ||
      (shape->d > 0 && rot_d == nullptr) ||
      (shape->two_stage != 0 && rot_m == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const size_t buffers = shape->d > 0 ? 2 : 1;
  const size_t smem_bytes =
      buffers * static_cast<size_t>(shape->input_size) * sizeof(float);
  const cudaError_t smem_status = EnsureDynamicSharedMemory(smem_bytes);
  if (smem_status != cudaSuccess) {
    return smem_status;
  }
  const unsigned grid_x = static_cast<unsigned>(shape->rows);
  RotatedLinearPrologueKernel<<<grid_x, kThreads, smem_bytes, stream>>>(
      static_cast<const uint16_t*>(x), rot_d, rot_m,
      static_cast<__nv_bfloat16*>(activation), row_scale, row_sum,
      shape->input_size, shape->d, shape->two_stage, shape->quant, shape->emit);
  return cudaPeekAtLastError();
}
