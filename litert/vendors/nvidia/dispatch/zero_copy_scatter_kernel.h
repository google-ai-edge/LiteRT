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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_ZERO_COPY_SCATTER_KERNEL_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_ZERO_COPY_SCATTER_KERNEL_H_

#include <cstddef>
#include <cstdint>

#include "cuda_runtime_api.h"

// The small inputs of a step reach the device in one kernel launch instead of
// one host-to-device copy each: the kernel reads every source where it is
// (host memory mapped into the device's address space, or device memory) and
// writes it to its destination. A launch is work of the compute engine, like
// the step that follows it on the stream, where a copy is the copy engine's.

// One run of bytes: `dst` is device memory, `src` what the device reads in
// place (the device address of mapped host memory, or device memory). The
// source is read when the kernel runs, not when it is launched.
struct LiteRtNvidiaZeroCopyScatterEntry {
  void* dst;
  const void* src;
  uint32_t bytes;     // at least 1
  uint32_t reserved;  // 0
};

// The entries of one launch.
constexpr int kLiteRtNvidiaZeroCopyScatterMaxEntries = 16;

// The most bytes of one entry: the kernel counts them in 32 bits, a stride of
// its threads past the last one included.
constexpr uint32_t kLiteRtNvidiaZeroCopyScatterMaxEntryBytes = 0x7fffffffu;

// Enqueues one launch on `stream` that copies every entry, the entries at the
// same time: an entry's threads take 16 bytes each when its two pointers are
// multiples of 16, 4 bytes when they are multiples of 4, single bytes
// otherwise and for what is left over, and the largest entry sets the blocks
// (one per 16 KiB, at most 16).
//
// cudaErrorInvalidValue, and nothing launched, for a count below 0 or above
// kLiteRtNvidiaZeroCopyScatterMaxEntries, null `entries` with a count above
// 0, a null pointer, an entry of 0 bytes or of more than
// kLiteRtNvidiaZeroCopyScatterMaxEntryBytes, two destinations that overlap,
// and a source that overlaps a destination (its own included). No entry:
// cudaSuccess, and nothing launched. The status of a launch is its own: an
// error that an earlier runtime call of the thread left pending is dropped
// before the launch, not returned for it, and a launch that failed leaves no
// error behind.
extern "C" cudaError_t LiteRtNvidiaLaunchZeroCopyScatter(
    const LiteRtNvidiaZeroCopyScatterEntry* entries, int32_t count,
    cudaStream_t stream);

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_ZERO_COPY_SCATTER_KERNEL_H_
