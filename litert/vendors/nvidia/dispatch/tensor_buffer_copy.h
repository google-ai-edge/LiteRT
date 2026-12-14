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

#ifndef ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TENSOR_BUFFER_COPY_H_
#define ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TENSOR_BUFFER_COPY_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/dispatch/tensor_buffer_layout.h"
#include "litert/vendors/nvidia/dispatch/tensor_buffer_view.h"

namespace litert::nvidia {

// Byte width of a fixed-size byte-addressable element type, or 0 for sub-byte
// or non-POD types.
inline size_t CopyElementByteSize(LiteRtElementType element_type) {
  switch (element_type) {
    case kLiteRtElementTypeBool:
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
    case kLiteRtElementTypeFloat8E4M3FN:
    case kLiteRtElementTypeFloat8E5M2:
      return 1;
    case kLiteRtElementTypeInt16:
    case kLiteRtElementTypeUInt16:
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeBFloat16:
      return 2;
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeUInt32:
    case kLiteRtElementTypeFloat32:
      return 4;
    case kLiteRtElementTypeInt64:
    case kLiteRtElementTypeUInt64:
    case kLiteRtElementTypeFloat64:
    case kLiteRtElementTypeComplex64:
      return 8;
    case kLiteRtElementTypeComplex128:
      return 16;
    case kLiteRtElementTypeNone:
    case kLiteRtElementTypeInt2:
    case kLiteRtElementTypeInt4:
    case kLiteRtElementTypeUInt4:
    case kLiteRtElementTypeTfResource:
    case kLiteRtElementTypeTfString:
    case kLiteRtElementTypeTfVariant:
      return 0;
  }
  return 0;
}

// Byte size of the dense packed representation of a static ranked tensor, or
// nullopt if the element type is unsupported, any dimension is dynamic, the
// rank is invalid, or the byte count overflows size_t.
inline std::optional<size_t> DensePackedByteSize(
    const LiteRtRankedTensorType& tensor_type) {
  const size_t element_bytes = CopyElementByteSize(tensor_type.element_type);
  if (element_bytes == 0 || tensor_type.layout.rank > LITERT_TENSOR_MAX_RANK) {
    return std::nullopt;
  }
  size_t elements = 1;
  for (uint32_t i = 0; i < tensor_type.layout.rank; ++i) {
    const int32_t dim = tensor_type.layout.dimensions[i];
    if (dim < 0) {
      return std::nullopt;
    }
    if (dim == 0) {
      return size_t{0};
    }
    const size_t dim_u = static_cast<size_t>(dim);
    if (elements > std::numeric_limits<size_t>::max() / dim_u) {
      return std::nullopt;
    }
    elements *= dim_u;
  }
  if (elements > std::numeric_limits<size_t>::max() / element_bytes) {
    return std::nullopt;
  }
  return elements * element_bytes;
}

// Whether two half-open byte intervals [a_begin, a_begin + a_size) and
// [b_begin, b_begin + b_size) intersect, without arithmetic overflow.
inline bool CopyRangesOverlap(uint64_t a_begin, uint64_t a_size,
                              uint64_t b_begin, uint64_t b_size) {
  if (a_size == 0 || b_size == 0) {
    return false;
  }
  if (a_begin < b_begin) {
    return b_begin - a_begin < a_size;
  }
  return a_begin - b_begin < b_size;
}

struct TensorBufferCopyBufferMeta {
  LiteRtTensorBuffer buffer = nullptr;
  LiteRtTensorBufferType buffer_type = kLiteRtTensorBufferTypeUnknown;
  LiteRtRankedTensorType tensor_type{};
  size_t packed_size = 0;
  // Populated when buffer_type == kNvidiaCudaTensorBufferType.
  void* handle = nullptr;
  size_t allocation_size = 0;
  size_t buffer_offset = 0;
  // Minimum non-zero device allocation registered for `handle` (0 if none).
  size_t registered_device_bytes = 0;
  bool has_snapshot = false;
  bool is_cuda_device_memory = false;
  int device = -1;
};

struct TensorBufferCopyEntryMeta {
  TensorBufferCopyBufferMeta src;
  size_t src_offset = 0;
  TensorBufferCopyBufferMeta dst;
  size_t dst_offset = 0;
  size_t size = 0;
};

struct ResolvedTensorBufferCopy {
  void* dst = nullptr;
  const void* src = nullptr;
  size_t bytes = 0;
  int device = -1;
};

struct TensorBufferCopyBatch {
  size_t begin = 0;
  size_t count = 0;
};

namespace internal {

inline bool TryResolveCudaBaseAddress(const TensorBufferCopyBufferMeta& meta,
                                      uintptr_t* base_addr) {
  if (meta.buffer_type != kNvidiaCudaTensorBufferType ||
      meta.handle == nullptr || !meta.is_cuda_device_memory ||
      meta.device < 0 || meta.buffer_offset > meta.allocation_size ||
      meta.packed_size > meta.allocation_size - meta.buffer_offset) {
    return false;
  }
  auto view = ResolveCudaTensorBufferView(meta.handle, meta.allocation_size,
                                          meta.buffer_offset, meta.packed_size);
  if (!view.HasValue()) {
    return false;
  }
  const uintptr_t addr = reinterpret_cast<uintptr_t>(*view);
  if (meta.packed_size > std::numeric_limits<uintptr_t>::max() - addr) {
    return false;
  }
  *base_addr = addr;
  return true;
}

inline LiteRtStatus ValidateSupportedBuffer(
    const TensorBufferCopyBufferMeta& meta, uintptr_t* base_addr) {
  if (meta.buffer_type != kNvidiaCudaTensorBufferType ||
      !TensorBufferLayoutMatches(meta.tensor_type.layout,
                                 /*transposed_value_cache=*/false)) {
    return kLiteRtStatusErrorUnsupported;
  }
  const std::optional<size_t> dense_bytes =
      DensePackedByteSize(meta.tensor_type);
  if (!dense_bytes.has_value() || meta.packed_size != *dense_bytes) {
    return kLiteRtStatusErrorUnsupported;
  }
  if (meta.has_snapshot) {
    return kLiteRtStatusErrorUnsupported;
  }
  if (meta.registered_device_bytes != 0 &&
      (meta.buffer_offset > meta.registered_device_bytes ||
       meta.packed_size > meta.registered_device_bytes - meta.buffer_offset)) {
    return kLiteRtStatusErrorUnsupported;
  }
  if (!TryResolveCudaBaseAddress(meta, base_addr)) {
    return kLiteRtStatusErrorUnsupported;
  }
  return kLiteRtStatusOk;
}

}  // namespace internal

// Validates all entries before any device work starts. InvalidArgument checks
// run across every entry before Unsupported checks so caller bugs are never
// masked by capability fallbacks.
inline LiteRtStatus ValidateAndResolveTensorBufferCopies(
    const std::vector<TensorBufferCopyEntryMeta>& entries,
    bool step_ahead_active,
    std::vector<ResolvedTensorBufferCopy>* resolved_out) {
  if (resolved_out == nullptr) {
    return kLiteRtStatusErrorInvalidArgument;
  }
  resolved_out->clear();
  if (entries.empty()) {
    return kLiteRtStatusOk;
  }

  // Pass 1: InvalidArgument across every entry.
  for (const TensorBufferCopyEntryMeta& entry : entries) {
    if (entry.src.buffer == nullptr || entry.dst.buffer == nullptr ||
        entry.size == 0) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (entry.src.tensor_type.element_type !=
        entry.dst.tensor_type.element_type) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (entry.src_offset > entry.src.packed_size ||
        entry.size > entry.src.packed_size - entry.src_offset) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (entry.dst_offset > entry.dst.packed_size ||
        entry.size > entry.dst.packed_size - entry.dst_offset) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    const size_t element_bytes =
        CopyElementByteSize(entry.src.tensor_type.element_type);
    if (element_bytes > 0 && (entry.src_offset % element_bytes != 0 ||
                              entry.dst_offset % element_bytes != 0 ||
                              entry.size % element_bytes != 0)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    if (entry.src.buffer == entry.dst.buffer &&
        CopyRangesOverlap(entry.src_offset, entry.size, entry.dst_offset,
                          entry.size)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    uintptr_t src_base = 0;
    uintptr_t dst_base = 0;
    if (entry.src.device == entry.dst.device &&
        internal::TryResolveCudaBaseAddress(entry.src, &src_base) &&
        internal::TryResolveCudaBaseAddress(entry.dst, &dst_base) &&
        CopyRangesOverlap(static_cast<uint64_t>(src_base + entry.src_offset),
                          entry.size,
                          static_cast<uint64_t>(dst_base + entry.dst_offset),
                          entry.size)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
  }

  // Pass 2: Unsupported checks and address resolution.
  if (step_ahead_active) {
    return kLiteRtStatusErrorUnsupported;
  }

  std::vector<ResolvedTensorBufferCopy> resolved;
  resolved.reserve(entries.size());
  int common_device = -1;
  bool have_device = false;

  for (const TensorBufferCopyEntryMeta& entry : entries) {
    if (CopyElementByteSize(entry.src.tensor_type.element_type) == 0) {
      return kLiteRtStatusErrorUnsupported;
    }
    uintptr_t src_base = 0;
    uintptr_t dst_base = 0;
    LiteRtStatus status = internal::ValidateSupportedBuffer(entry.src, &src_base);
    if (status != kLiteRtStatusOk) {
      return status;
    }
    status = internal::ValidateSupportedBuffer(entry.dst, &dst_base);
    if (status != kLiteRtStatusOk) {
      return status;
    }
    if (!have_device) {
      common_device = entry.src.device;
      have_device = true;
    }
    if (entry.src.device != common_device ||
        entry.dst.device != common_device) {
      return kLiteRtStatusErrorUnsupported;
    }
    const uintptr_t src_addr = src_base + entry.src_offset;
    const uintptr_t dst_addr = dst_base + entry.dst_offset;
    if (CopyRangesOverlap(static_cast<uint64_t>(src_addr), entry.size,
                          static_cast<uint64_t>(dst_addr), entry.size)) {
      return kLiteRtStatusErrorInvalidArgument;
    }
    resolved.push_back(ResolvedTensorBufferCopy{
        reinterpret_cast<void*>(dst_addr),
        reinterpret_cast<const void*>(src_addr),
        entry.size,
        common_device,
    });
  }

  *resolved_out = std::move(resolved);
  return kLiteRtStatusOk;
}

// Partitions `copies` into contiguous hazard-free batches of at most
// `max_batch_size` entries. Entries within one batch have no RAW, WAR, or WAW
// byte-range overlaps (RAR / broadcast reads may share a batch), so launching
// each batch concurrently on the same stream preserves exact array order.
inline std::vector<TensorBufferCopyBatch> PlanTensorBufferCopyBatches(
    const std::vector<ResolvedTensorBufferCopy>& copies,
    size_t max_batch_size) {
  std::vector<TensorBufferCopyBatch> batches;
  if (copies.empty()) {
    return batches;
  }
  const size_t limit = max_batch_size == 0 ? 1 : max_batch_size;
  size_t batch_begin = 0;
  for (size_t j = 0; j < copies.size(); ++j) {
    bool can_join = (j - batch_begin) < limit;
    if (can_join) {
      const uint64_t src_j = reinterpret_cast<uintptr_t>(copies[j].src);
      const uint64_t dst_j = reinterpret_cast<uintptr_t>(copies[j].dst);
      const uint64_t bytes_j = copies[j].bytes;
      for (size_t i = batch_begin; i < j; ++i) {
        const uint64_t src_i = reinterpret_cast<uintptr_t>(copies[i].src);
        const uint64_t dst_i = reinterpret_cast<uintptr_t>(copies[i].dst);
        const uint64_t bytes_i = copies[i].bytes;
        if (CopyRangesOverlap(dst_i, bytes_i, src_j, bytes_j) ||
            CopyRangesOverlap(src_i, bytes_i, dst_j, bytes_j) ||
            CopyRangesOverlap(dst_i, bytes_i, dst_j, bytes_j)) {
          can_join = false;
          break;
        }
      }
    }
    if (!can_join) {
      batches.push_back(TensorBufferCopyBatch{batch_begin, j - batch_begin});
      batch_begin = j;
    }
  }
  batches.push_back(
      TensorBufferCopyBatch{batch_begin, copies.size() - batch_begin});
  return batches;
}

}  // namespace litert::nvidia

#endif  // ODML_LITERT_LITERT_VENDORS_NVIDIA_DISPATCH_TENSOR_BUFFER_COPY_H_
