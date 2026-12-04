// Copyright 2024 Google LLC.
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

#include "litert/runtime/ahwb_buffer.h"

#include <cstddef>
#include <cstdint>

#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_event_type.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/runtime/ahwb_wrapper.h"
#include "litert/runtime/event.h"

namespace litert {
namespace internal {

using ::litert::internal::AndroidHardwareBufferWrapper;
auto AhwbWrapper = AndroidHardwareBufferWrapper::Instance;

namespace {

// Returns false if `event` is a sync fence event without a fence fd (fd < 0),
// i.e. there is nothing to wait for. dup() fails for such an fd, so
// AhwbBuffer::Lock() passes -1 to AHardwareBuffer_lock() instead.
bool HasFenceToWaitFor(const LiteRtEventT& event) {
#if LITERT_HAS_SYNC_FENCE_SUPPORT
  return !(event.type == LiteRtEventTypeSyncFenceFd && event.fd < 0);
#else
  return true;
#endif  // LITERT_HAS_SYNC_FENCE_SUPPORT
}

}  // namespace

bool AhwbBuffer::IsSupported() { return AhwbWrapper().Supported(); }

Expected<AhwbBuffer> AhwbBuffer::Alloc(size_t size) {
  if (!IsSupported()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "AHardwareBuffers are not supported on this platform");
  }

  AHardwareBuffer* ahwb = nullptr;
  AHardwareBuffer_Desc ahwb_desc = {
      .width = static_cast<uint32_t>(size),
      .height = 1,
      .layers = 1,
      .format = AHARDWAREBUFFER_FORMAT_BLOB,
      .usage = AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN |
               AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
               AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER};
  if (AhwbWrapper().Allocate(&ahwb_desc, &ahwb) != 0) {
    // Fall back to RARELY usage on Gralloc HALs that reject OFTEN for BLOBs.
    ahwb_desc.usage = AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY |
                      AHARDWAREBUFFER_USAGE_CPU_READ_RARELY |
                      AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
    if (AhwbWrapper().Allocate(&ahwb_desc, &ahwb) != 0) {
      return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                        "Failed to allocate AHWB");
    }
  }
  return AhwbBuffer{/*.ahwb=*/ahwb};
}

void AhwbBuffer::Free(AHardwareBuffer* ahwb) {
  if (!IsSupported()) {
    LITERT_LOG(LITERT_ERROR,
               "AHardwareBuffers are not supported on this platform");
    return;
  }
  AhwbWrapper().Release(ahwb);
}

Expected<size_t> AhwbBuffer::GetSize(AHardwareBuffer* ahwb) {
  if (!IsSupported()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "AHardwareBuffers are not supported on this platform");
  }

  AHardwareBuffer_Desc ahwb_desc;
  AhwbWrapper().Describe(ahwb, &ahwb_desc);

  size_t bytes_per_pixel = 1;
  switch (ahwb_desc.format) {
    case 1:  // AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM
    case 2:  // AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM
      bytes_per_pixel = 4;
      break;
    case 3:  // AHARDWAREBUFFER_FORMAT_R8G8B8_UNORM
      bytes_per_pixel = 3;
      break;
    case 4:  // AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM
      bytes_per_pixel = 2;
      break;
    default:
      bytes_per_pixel = 1;
      break;
  }

  return static_cast<size_t>(ahwb_desc.width) * ahwb_desc.height *
         ahwb_desc.layers * bytes_per_pixel;
}

Expected<void*> AhwbBuffer::Lock(AHardwareBuffer* ahwb, LiteRtEventT* event,
                                 LiteRtTensorBufferLockMode mode) {
  if (!IsSupported()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "AHardwareBuffers are not supported on this platform");
  }
  int fence = -1;
  if (event != nullptr && HasFenceToWaitFor(*event)) {
    // AHardwareBuffer_lock() takes ownership of `fence` and closes it (the
    // gralloc mapper consumes the acquire fence, even on errors), but `event`
    // keeps owning its sync fence fd and closes it when it is destroyed. Pass
    // a duplicate so that the event fd is not closed twice, and stays valid
    // for later users of the event (e.g. as an input fence of the next
    // dispatch invocation).
    LITERT_ASSIGN_OR_RETURN(fence, event->DupFd());
  }
  AHardwareBuffer_Desc desc = {};
  AhwbWrapper().Describe(ahwb, &desc);
  uint64_t lock_usage = 0;
  const bool want_read = (mode == kLiteRtTensorBufferLockModeRead ||
                          mode == kLiteRtTensorBufferLockModeReadWrite);
  const bool want_write = (mode == kLiteRtTensorBufferLockModeWrite ||
                           mode == kLiteRtTensorBufferLockModeReadWrite);
  if (want_read) {
    lock_usage |= ((desc.usage & AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN) ==
                   AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN)
                      ? AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
                      : AHARDWAREBUFFER_USAGE_CPU_READ_RARELY;
  }
  if (want_write) {
    lock_usage |= ((desc.usage & AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN) ==
                   AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN)
                      ? AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN
                      : AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY;
  }
  if (lock_usage == 0) {
    lock_usage = AHARDWAREBUFFER_USAGE_CPU_READ_RARELY |
                 AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY;
  }
  void* host_addr;
  LITERT_RETURN_IF_ERROR(
      AhwbWrapper().Lock(ahwb, lock_usage, fence, /*rect=*/nullptr,
                         &host_addr) == 0,
      Unexpected(kLiteRtStatusErrorRuntimeFailure, "Failed to lock AHWB"));
  return host_addr;
}

Expected<void> AhwbBuffer::Unlock(AHardwareBuffer* ahwb) {
  if (!IsSupported()) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "AHardwareBuffers are not supported on this platform");
  }
  if (AhwbWrapper().Unlock(ahwb, /*fence=*/nullptr) != 0) {
    return Unexpected(kLiteRtStatusErrorRuntimeFailure,
                      "Failed to unlock AHWB");
  }
  return {};
}

}  // namespace internal
}  // namespace litert
