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

#include "litert/vendors/nvidia/dispatch/step_feed_kernel.h"

#include <cstdint>

#include "cuda_fp16.h"
#include "cuda_runtime.h"

namespace {

constexpr int kThreads = 256;

// Element `index` of a packed table of `bits` bits per element, the low bits
// first, two's complement.
__device__ __forceinline__ int Unpack(const uint8_t* table, size_t index,
                                      int bits) {
  if (bits == 4) {
    const int nibble = (table[index / 2] >> ((index & 1) * 4)) & 15;
    return (nibble ^ 8) - 8;
  }
  const int pair = (table[index / 4] >> ((index & 3) * 2)) & 3;
  return (pair ^ 2) - 2;
}

// The embedding of the token (and the tail after it) and the local mask of the
// next position, over the position as it is before the scalars advance; the
// block that finishes last (every other block has read the position by then)
// advances the scalars.
__global__ void StepFeedKernel(LiteRtNvidiaStepFeedParams p) {
  __shared__ bool last;
  const int32_t token = p.token[0];
  const int32_t position = p.positions != nullptr ? p.positions[0] : 0;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const bool in_range = token >= 0 && token < p.vocab;
  if (i < p.dim) {
    float value = 0.0f;
    if (in_range) {
      const int q = Unpack(p.table, static_cast<size_t>(token) * p.dim + i,
                           p.bits);
      float scale;
      if (p.block_scales != nullptr) {
        const size_t block = static_cast<size_t>(token) * (p.dim / p.scale_block) +
                             i / p.scale_block;
        scale = __half2float(__ushort_as_half(p.block_scales[block]));
      } else {
        scale = p.row_scales[token];
      }
      // Two roundings, as the CPU embedder's dequantize then multiply (the
      // difference to the zero point is exact).
      value = __fmul_rn(static_cast<float>(q) - p.zero_point, scale);
      value = __fmul_rn(value, p.multiplier);
    }
    p.embeddings[i] = value;
    if (p.embeddings_mirror != nullptr) p.embeddings_mirror[i] = value;
  }
  if (p.tail != nullptr && i < p.tail_count) {
    const float value = p.tail[i];
    p.embeddings[p.dim + i] = value;
    if (p.embeddings_mirror != nullptr) p.embeddings_mirror[p.dim + i] = value;
  }
  if (p.per_layer != nullptr && i < p.per_layer_count * p.per_layer_width) {
    float value = 0.0f;
    if (in_range) {
      const int layer = i / p.per_layer_width;
      const int column = i - layer * p.per_layer_width;
      const size_t index =
          (static_cast<size_t>(layer) * p.vocab + token) * p.per_layer_width +
          column;
      const int q = Unpack(p.per_layer_table, index, p.per_layer_bits);
      value = __fmul_rn(static_cast<float>(q),
                        p.per_layer_scales[static_cast<size_t>(layer) * p.vocab +
                                           token]);
      value = __fmul_rn(value, p.per_layer_multiplier);
    }
    p.per_layer[i] = value;
    if (p.per_layer_mirror != nullptr) p.per_layer_mirror[i] = value;
  }
  if (p.local_mask != nullptr && i < p.ring) {
    const int next = position + 1;
    const int diff = next - i;
    const int distance = ((diff % p.ring) + p.ring) % p.ring;
    const uint8_t readable = distance <= p.window - 1 && distance <= next &&
                                     distance <= p.ring - 1
                                 ? 1
                                 : 0;
    p.local_mask[i] = readable;
    if (p.local_mask_mirror != nullptr) p.local_mask_mirror[i] = readable;
  }
  if (i == 0 && p.token_mirror != nullptr) p.token_mirror[0] = token;
  if (p.positions == nullptr) return;
  // The scalars: the position, the cache parameter, the global mask's new
  // key, by the last block to finish.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int done = atomicAdd(p.blocks_done, 1u);
    last = done + 1 == gridDim.x;
  }
  __syncthreads();
  if (!last || threadIdx.x != 0) return;
  *p.blocks_done = 0;
  const int32_t next = position + 1;
  p.positions[0] = next;
  if (p.positions_mirror != nullptr) p.positions_mirror[0] = next;
  if (p.param != nullptr) {
    p.param[0] = next;
    p.param[1] = next + 1;
    p.param[2] = next + 1;
    if (p.param_mirror != nullptr) {
      for (int k = 0; k < p.param_count; ++k) p.param_mirror[k] = p.param[k];
    }
  }
  if (p.global_mask != nullptr && next >= 0 && next < p.global_keys) {
    p.global_mask[next] = 1;
  }
}

constexpr int kRowCopiesPerLaunch = 32;
struct RowCopyBatch {
  LiteRtNvidiaRowCopy copies[kRowCopiesPerLaunch];
};

// Whether a copy moves whole 16-byte vectors between 16-byte addresses.
__host__ __device__ bool Vectorized(const LiteRtNvidiaRowCopy& copy) {
  return copy.width % 16 == 0 && copy.src_pitch % 16 == 0 &&
         copy.dst_pitch % 16 == 0 &&
         reinterpret_cast<uintptr_t>(copy.src) % 16 == 0 &&
         reinterpret_cast<uintptr_t>(copy.dst) % 16 == 0;
}

// The `total` 16-byte vectors of a copy of whole vectors, counted in Index.
// A row's offset is 64 bits wide whatever Index is: the pitch and the row
// each fit 32 bits, their product need not (a cache of a long context).
template <typename Index>
__device__ __forceinline__ void CopyVectors(const LiteRtNvidiaRowCopy& copy,
                                            Index total) {
  const Index vectors_per_row = copy.width / 16;
  for (Index i = threadIdx.x; i < total; i += blockDim.x) {
    const Index row = i / vectors_per_row;
    const Index column = i - row * vectors_per_row;
    const size_t in_row = static_cast<size_t>(column) * 16;
    const int4 value = *reinterpret_cast<const int4*>(
        static_cast<const char*>(copy.src) +
        static_cast<size_t>(row) * copy.src_pitch + in_row);
    *reinterpret_cast<int4*>(static_cast<char*>(copy.dst) +
                             static_cast<size_t>(row) * copy.dst_pitch +
                             in_row) = value;
  }
}

// Block b copies batch.copies[b], 16 bytes per thread per step, or one byte
// when the copy is not of whole vectors (a cache whose ring is its last
// axis: every row one value).
__global__ void RowCopiesKernel(RowCopyBatch batch) {
  const LiteRtNvidiaRowCopy copy = batch.copies[blockIdx.x];
  if (!Vectorized(copy)) {
    const size_t total = static_cast<size_t>(copy.width) * copy.height;
    for (size_t i = threadIdx.x; i < total; i += blockDim.x) {
      const size_t row = i / copy.width;
      const size_t column = i - row * copy.width;
      static_cast<char*>(copy.dst)[row * copy.dst_pitch + column] =
          static_cast<const char*>(copy.src)[row * copy.src_pitch + column];
    }
    return;
  }
  // The vectors are counted in 32 bits (the division of every step is then a
  // 32-bit one) unless there are too many: a thread's last step may pass
  // `total` by a block's threads.
  const uint64_t total = static_cast<uint64_t>(copy.width / 16) * copy.height;
  if (total <= 0x7fffffffu) {
    CopyVectors<uint32_t>(copy, static_cast<uint32_t>(total));
  } else {
    CopyVectors<uint64_t>(copy, total);
  }
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchRowCopies(
    const LiteRtNvidiaRowCopy* copies, int count, cudaStream_t stream) {
  if (count < 0 || (count > 0 && copies == nullptr)) return cudaErrorInvalidValue;
  for (int i = 0; i < count; ++i) {
    const LiteRtNvidiaRowCopy& copy = copies[i];
    if (copy.src == nullptr || copy.dst == nullptr || copy.width == 0 ||
        copy.height == 0 ||
        (copy.height > 1 && (copy.src_pitch < copy.width || copy.dst_pitch < copy.width))) {
      return cudaErrorInvalidValue;
    }
  }
  for (int first = 0; first < count; first += kRowCopiesPerLaunch) {
    RowCopyBatch batch;
    const int n = count - first < kRowCopiesPerLaunch ? count - first : kRowCopiesPerLaunch;
    for (int i = 0; i < n; ++i) batch.copies[i] = copies[first + i];
    RowCopiesKernel<<<n, kThreads, 0, stream>>>(batch);
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

extern "C" cudaError_t LiteRtNvidiaLaunchStepFeed(
    const LiteRtNvidiaStepFeedParams* params, cudaStream_t stream) {
  if (params == nullptr || params->token == nullptr ||
      params->table == nullptr ||
      (params->row_scales == nullptr) == (params->block_scales == nullptr) ||
      (params->block_scales != nullptr &&
       (params->scale_block <= 0 || params->dim % params->scale_block != 0)) ||
      params->embeddings == nullptr ||
      (params->positions == nullptr
           ? params->param != nullptr || params->local_mask != nullptr ||
                 params->global_mask != nullptr
           : params->blocks_done == nullptr) ||
      (params->tail != nullptr && params->tail_count <= 0) ||
      (params->bits != 4 && params->bits != 2) ||
      params->vocab <= 0 || params->dim <= 0 ||
      (params->dim * params->bits) % 8 != 0 ||
      (params->per_layer != nullptr &&
       (params->per_layer_table == nullptr ||
        params->per_layer_scales == nullptr || params->per_layer_count <= 0 ||
        params->per_layer_width <= 0 ||
        (params->per_layer_bits != 4 && params->per_layer_bits != 2) ||
        (params->per_layer_width * params->per_layer_bits) % 8 != 0)) ||
      (params->local_mask != nullptr &&
       (params->ring <= 0 || params->window <= 0 ||
        params->window > params->ring)) ||
      (params->global_mask != nullptr && params->global_keys <= 0) ||
      (params->param_mirror != nullptr && params->param_count < 3)) {
    return cudaErrorInvalidValue;
  }
  int span = params->dim;
  if (params->tail != nullptr && params->tail_count > span) {
    span = params->tail_count;
  }
  if (params->local_mask != nullptr && params->ring > span) span = params->ring;
  if (params->per_layer != nullptr &&
      params->per_layer_count * params->per_layer_width > span) {
    span = params->per_layer_count * params->per_layer_width;
  }
  const int blocks = (span + kThreads - 1) / kThreads;
  StepFeedKernel<<<blocks, kThreads, 0, stream>>>(*params);
  return cudaPeekAtLastError();
}
