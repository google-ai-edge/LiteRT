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

#include "litert/vendors/nvidia/trtllm/concat_last_axis.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <cuda_runtime.h>

namespace litert::nvidia::concat_last_axis {
namespace {

constexpr int kThreads = 256;
constexpr int32_t kMinInputs = kLiteRtNvidiaConcatLastAxisMinInputs;
constexpr int32_t kMaxInputs = kLiteRtNvidiaConcatLastAxisMaxInputs;
constexpr size_t kNarrowThresholdChunks = 128;
constexpr size_t kMaxGridDim = 65535;

struct ConcatParams {
  const char* inputs[kMaxInputs];
  char* output;
  size_t total_bytes;
  size_t out_offsets[kMaxInputs];
  size_t in_bytes[kMaxInputs];
  size_t prefix_chunks[kMaxInputs + 1];
  uint8_t vec_bytes[kMaxInputs];
  int32_t num_inputs;
  int32_t outer_rows;
};

__device__ __forceinline__ uint4 LoadVec16(const char* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
  return __ldg(reinterpret_cast<const uint4*>(src));
#else
  return *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ uint2 LoadVec8(const char* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
  return __ldg(reinterpret_cast<const uint2*>(src));
#else
  return *reinterpret_cast<const uint2*>(src);
#endif
}

__device__ __forceinline__ uint32_t LoadVec4(const char* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
  return __ldg(reinterpret_cast<const uint32_t*>(src));
#else
  return *reinterpret_cast<const uint32_t*>(src);
#endif
}

__device__ __forceinline__ uint16_t LoadVec2(const char* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
  return __ldg(reinterpret_cast<const uint16_t*>(src));
#else
  return *reinterpret_cast<const uint16_t*>(src);
#endif
}

__device__ __forceinline__ uint8_t LoadVec1(const char* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
  return __ldg(reinterpret_cast<const uint8_t*>(src));
#else
  return *reinterpret_cast<const uint8_t*>(src);
#endif
}

__device__ __forceinline__ void CopyVec(char* dst, const char* src,
                                        uint8_t vec_bytes) {
  switch (vec_bytes) {
    case 16:
      *reinterpret_cast<uint4*>(dst) = LoadVec16(src);
      return;
    case 8:
      *reinterpret_cast<uint2*>(dst) = LoadVec8(src);
      return;
    case 4:
      *reinterpret_cast<uint32_t*>(dst) = LoadVec4(src);
      return;
    case 2:
      *reinterpret_cast<uint16_t*>(dst) = LoadVec2(src);
      return;
    default:
      *reinterpret_cast<uint8_t*>(dst) = LoadVec1(src);
      return;
  }
}

__device__ __forceinline__ int LocateInput(const ConcatParams& params,
                                           size_t chunk) {
  int k = 0;
  while (k + 1 < params.num_inputs && chunk >= params.prefix_chunks[k + 1]) {
    ++k;
  }
  return k;
}

// 2D kernel for wide rows (row_chunks >= 128): column chunk index `c` is fixed
// across all `outer_rows` iterations of a thread, eliminating integer division
// and warp divergence across input boundaries.
__global__ void __launch_bounds__(kThreads)
    ConcatLastAxisWideKernel(ConcatParams params) {
  const size_t row_chunks = params.prefix_chunks[params.num_inputs];
  const size_t c = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (c >= row_chunks) {
    return;
  }
  const int k = LocateInput(params, c);
  const size_t local_c = c - params.prefix_chunks[k];
  const uint8_t vec = params.vec_bytes[k];
  const size_t col_bytes = local_c * static_cast<size_t>(vec);
  const size_t in_stride = params.in_bytes[k];
  const size_t out_stride = params.total_bytes;
  const char* src_col = params.inputs[k] + col_bytes;
  char* dst_col = params.output + params.out_offsets[k] + col_bytes;
  const size_t rows = static_cast<size_t>(params.outer_rows);
  for (size_t row = blockIdx.y; row < rows; row += gridDim.y) {
    CopyVec(dst_col + row * out_stride, src_col + row * in_stride, vec);
  }
}

// 1D grid-stride kernel for narrow rows (row_chunks < 128): packs consecutive
// rows into full warps so all 256 threads per CTA remain utilized.
__global__ void __launch_bounds__(kThreads)
    ConcatLastAxisNarrowKernel(ConcatParams params) {
  const size_t row_chunks = params.prefix_chunks[params.num_inputs];
  const size_t total_chunks =
      static_cast<size_t>(params.outer_rows) * row_chunks;
  const size_t stride = static_cast<size_t>(gridDim.x) * kThreads;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * kThreads + threadIdx.x;
       idx < total_chunks; idx += stride) {
    const size_t row = idx / row_chunks;
    const size_t c = idx - row * row_chunks;
    const int k = LocateInput(params, c);
    const size_t local_c = c - params.prefix_chunks[k];
    const uint8_t vec = params.vec_bytes[k];
    const size_t col_bytes = local_c * static_cast<size_t>(vec);
    CopyVec(params.output + row * params.total_bytes + params.out_offsets[k] +
                col_bytes,
            params.inputs[k] + row * params.in_bytes[k] + col_bytes, vec);
  }
}

uint8_t PickVecBytes(std::uintptr_t src_addr, std::uintptr_t dst_addr,
                     size_t in_bytes, size_t total_bytes, int32_t outer_rows) {
  std::uintptr_t combined =
      src_addr | dst_addr | static_cast<std::uintptr_t>(in_bytes);
  if (outer_rows > 1) {
    combined |= static_cast<std::uintptr_t>(total_bytes);
  }
  static constexpr uint8_t kCandidates[4] = {16, 8, 4, 2};
  for (int i = 0; i < 4; ++i) {
    const uint8_t v = kCandidates[i];
    if ((combined & static_cast<std::uintptr_t>(v - 1)) == 0) {
      return v;
    }
  }
  return 1;
}

}  // namespace
}  // namespace litert::nvidia::concat_last_axis

extern "C" bool LiteRtNvidiaConcatLastAxisSupports(
    const LiteRtNvidiaConcatLastAxisShape* shape) {
  using namespace litert::nvidia::concat_last_axis;
  if (shape == nullptr || shape->num_inputs < kMinInputs ||
      shape->num_inputs > kMaxInputs || shape->outer_rows < 1 ||
      (shape->element_bytes != 2 && shape->element_bytes != 4)) {
    return false;
  }
  int64_t total_width = 0;
  for (int32_t i = 0; i < shape->num_inputs; ++i) {
    if (shape->widths[i] < 1) {
      return false;
    }
    total_width += shape->widths[i];
    if (total_width > std::numeric_limits<int32_t>::max()) {
      return false;
    }
  }
  return true;
}

extern "C" cudaError_t LiteRtNvidiaLaunchConcatLastAxis(
    const LiteRtNvidiaConcatLastAxisShape* shape, const void* const* inputs,
    void* output, cudaStream_t stream) {
  using namespace litert::nvidia::concat_last_axis;
  if (!LiteRtNvidiaConcatLastAxisSupports(shape) || inputs == nullptr ||
      output == nullptr) {
    return cudaErrorInvalidValue;
  }
  for (int32_t i = 0; i < shape->num_inputs; ++i) {
    if (inputs[i] == nullptr) {
      return cudaErrorInvalidValue;
    }
  }

  const size_t elem_bytes = static_cast<size_t>(shape->element_bytes);
  size_t total_bytes = 0;
  for (int32_t i = 0; i < shape->num_inputs; ++i) {
    total_bytes += static_cast<size_t>(shape->widths[i]) * elem_bytes;
  }

  ConcatParams params{};
  params.output = static_cast<char*>(output);
  params.total_bytes = total_bytes;
  params.num_inputs = shape->num_inputs;
  params.outer_rows = shape->outer_rows;
  params.prefix_chunks[0] = 0;

  const std::uintptr_t out_addr = reinterpret_cast<std::uintptr_t>(output);
  size_t byte_offset = 0;
  for (int32_t i = 0; i < shape->num_inputs; ++i) {
    const size_t in_bytes = static_cast<size_t>(shape->widths[i]) * elem_bytes;
    const std::uintptr_t in_addr = reinterpret_cast<std::uintptr_t>(inputs[i]);
    const uint8_t vec = PickVecBytes(in_addr, out_addr + byte_offset, in_bytes,
                                     total_bytes, shape->outer_rows);
    params.inputs[i] = static_cast<const char*>(inputs[i]);
    params.out_offsets[i] = byte_offset;
    params.in_bytes[i] = in_bytes;
    params.vec_bytes[i] = vec;
    params.prefix_chunks[i + 1] =
        params.prefix_chunks[i] + (in_bytes / static_cast<size_t>(vec));
    byte_offset += in_bytes;
  }

  const size_t row_chunks = params.prefix_chunks[shape->num_inputs];
  if (row_chunks >= kNarrowThresholdChunks) {
    const size_t grid_x = (row_chunks + kThreads - 1) / kThreads;
    const size_t grid_y =
        std::min<size_t>(static_cast<size_t>(shape->outer_rows), kMaxGridDim);
    const dim3 grid(static_cast<unsigned>(grid_x),
                    static_cast<unsigned>(grid_y));
    ConcatLastAxisWideKernel<<<grid, kThreads, 0, stream>>>(params);
  } else {
    const size_t total_chunks =
        static_cast<size_t>(shape->outer_rows) * row_chunks;
    const size_t grid_x =
        std::min<size_t>((total_chunks + kThreads - 1) / kThreads, kMaxGridDim);
    ConcatLastAxisNarrowKernel<<<static_cast<unsigned>(grid_x), kThreads, 0,
                                 stream>>>(params);
  }
  return cudaPeekAtLastError();
}
