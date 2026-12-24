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

#include <cstddef>
#include <cstdint>

#include "cuda_runtime.h"
#include "litert/vendors/nvidia/dispatch/zero_copy_scatter_kernel.h"

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 16;
// The bytes of the largest entry that one block's threads take.
constexpr uint32_t kBytesPerBlock = 16384u;

// What a launch copies, passed by value: the kernel reads it from its
// parameters, and nothing else from the host.
struct ZeroCopyScatterBatch {
  LiteRtNvidiaZeroCopyScatterEntry
      entries[kLiteRtNvidiaZeroCopyScatterMaxEntries];
  int32_t count;
};

// Thread g of the grid's S threads copies the units g, g + S, g + 2 S, ... of
// every entry: 16-byte vectors, 4-byte words or bytes, as the entry's two
// pointers allow, then the bytes past the last whole unit. The reads of all
// the threads are in flight together, which is what the copy is made of: no
// thread waits for another (no barrier, no shared memory), and every value is
// read straight from the parameters into registers (no stack).
__global__ void __launch_bounds__(256) ZeroCopyScatterKernel(
    ZeroCopyScatterBatch batch) {
  const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  for (int32_t e = 0; e < batch.count; ++e) {
    unsigned char* const dst =
        static_cast<unsigned char*>(batch.entries[e].dst);
    const unsigned char* const src =
        static_cast<const unsigned char*>(batch.entries[e].src);
    const uint32_t bytes = batch.entries[e].bytes;
    const uint32_t misalignment =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(dst) |
                              reinterpret_cast<uintptr_t>(src)) &
        15u;
    uint32_t done = 0;
    if (misalignment == 0) {
      const uint32_t vectors = bytes >> 4;
      uint4* const dst_vectors = reinterpret_cast<uint4*>(dst);
      const uint4* const src_vectors = reinterpret_cast<const uint4*>(src);
      for (uint32_t i = first; i < vectors; i += stride) {
        dst_vectors[i] = src_vectors[i];
      }
      done = vectors << 4;
    } else if ((misalignment & 3u) == 0) {
      const uint32_t words = bytes >> 2;
      uint32_t* const dst_words = reinterpret_cast<uint32_t*>(dst);
      const uint32_t* const src_words = reinterpret_cast<const uint32_t*>(src);
      for (uint32_t i = first; i < words; i += stride) {
        dst_words[i] = src_words[i];
      }
      done = words << 2;
    }
    for (uint32_t i = done + first; i < bytes; i += stride) {
      dst[i] = src[i];
    }
  }
}

// Whether [a, a + a_bytes) and [b, b + b_bytes) share a byte.
bool Overlap(const void* a, uint32_t a_bytes, const void* b, uint32_t b_bytes) {
  const uintptr_t a_start = reinterpret_cast<uintptr_t>(a);
  const uintptr_t b_start = reinterpret_cast<uintptr_t>(b);
  return a_start < b_start ? b_start - a_start < a_bytes
                           : a_start - b_start < b_bytes;
}

}  // namespace

extern "C" cudaError_t LiteRtNvidiaLaunchZeroCopyScatter(
    const LiteRtNvidiaZeroCopyScatterEntry* entries, int32_t count,
    cudaStream_t stream) {
  if (count < 0 || count > kLiteRtNvidiaZeroCopyScatterMaxEntries ||
      (count > 0 && entries == nullptr)) {
    return cudaErrorInvalidValue;
  }
  if (count == 0) return cudaSuccess;
  uint32_t largest = 0;
  for (int32_t i = 0; i < count; ++i) {
    const LiteRtNvidiaZeroCopyScatterEntry& entry = entries[i];
    if (entry.dst == nullptr || entry.src == nullptr || entry.bytes == 0 ||
        entry.bytes > kLiteRtNvidiaZeroCopyScatterMaxEntryBytes) {
      return cudaErrorInvalidValue;
    }
    if (entry.bytes > largest) largest = entry.bytes;
  }
  // The entries of a launch are copied at the same time: a byte that two of
  // them write, or that one writes and one reads, has no defined value.
  for (int32_t i = 0; i < count; ++i) {
    for (int32_t j = 0; j < count; ++j) {
      if (Overlap(entries[i].src, entries[i].bytes, entries[j].dst,
                  entries[j].bytes) ||
          (i < j && Overlap(entries[i].dst, entries[i].bytes, entries[j].dst,
                            entries[j].bytes))) {
        return cudaErrorInvalidValue;
      }
    }
  }
  ZeroCopyScatterBatch batch;
  for (int32_t i = 0; i < kLiteRtNvidiaZeroCopyScatterMaxEntries; ++i) {
    if (i < count) {
      batch.entries[i] = entries[i];
      batch.entries[i].reserved = 0;
    } else {
      batch.entries[i].dst = nullptr;
      batch.entries[i].src = nullptr;
      batch.entries[i].bytes = 0;
      batch.entries[i].reserved = 0;
    }
  }
  batch.count = count;
  uint32_t blocks = (largest + kBytesPerBlock - 1) / kBytesPerBlock;
  if (blocks > static_cast<uint32_t>(kMaxBlocks)) {
    blocks = static_cast<uint32_t>(kMaxBlocks);
  }
  // The status returned is this launch's: an error that an earlier call of
  // the thread left pending (the query of a stream that was not done, a call
  // whose status nobody took) is dropped here, not returned for the launch.
  static_cast<void>(cudaGetLastError());
  ZeroCopyScatterKernel<<<blocks, kThreads, 0, stream>>>(batch);
  return cudaGetLastError();
}
