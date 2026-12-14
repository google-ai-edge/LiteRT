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

#include "litert/vendors/nvidia/dispatch/tensor_buffer_copy.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/litert_common.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/vendors/nvidia/cache_layout.h"

namespace litert::nvidia {
namespace {

LiteRtTensorBuffer FakeBuffer(uintptr_t tag) {
  return reinterpret_cast<LiteRtTensorBuffer>(tag);
}

void* FakePtr(uintptr_t address) { return reinterpret_cast<void*>(address); }

TensorBufferCopyBufferMeta MakeCudaBuffer(
    uintptr_t tag, uintptr_t handle_addr, LiteRtElementType element_type,
    std::initializer_list<int32_t> dims, size_t buffer_offset = 0,
    size_t extra_alloc_bytes = 0) {
  TensorBufferCopyBufferMeta meta;
  meta.buffer = FakeBuffer(tag);
  meta.buffer_type = kNvidiaCudaTensorBufferType;
  meta.tensor_type.element_type = element_type;
  meta.tensor_type.layout.rank = static_cast<uint32_t>(dims.size());
  meta.tensor_type.layout.has_strides = false;
  size_t elements = 1;
  uint32_t idx = 0;
  for (int32_t dim : dims) {
    meta.tensor_type.layout.dimensions[idx++] = dim;
    elements *= static_cast<size_t>(dim);
  }
  const size_t elem_bytes = CopyElementByteSize(element_type);
  meta.packed_size = elements * elem_bytes;
  meta.handle = FakePtr(handle_addr);
  meta.buffer_offset = buffer_offset;
  meta.allocation_size = buffer_offset + meta.packed_size + extra_alloc_bytes;
  meta.registered_device_bytes = meta.allocation_size;
  meta.is_cuda_device_memory = true;
  meta.device = 0;
  return meta;
}

TEST(TensorBufferCopyTest, ElementByteSizeAndDensePackedSize) {
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeBool), 1);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeInt8), 1);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeFloat8E4M3FN), 1);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeFloat16), 2);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeBFloat16), 2);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeFloat32), 4);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeInt64), 8);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeComplex128), 16);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeInt4), 0);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeInt2), 0);
  EXPECT_EQ(CopyElementByteSize(kLiteRtElementTypeTfString), 0);

  LiteRtRankedTensorType scalar{};
  scalar.element_type = kLiteRtElementTypeFloat32;
  scalar.layout.rank = 0;
  EXPECT_EQ(DensePackedByteSize(scalar), size_t{4});

  LiteRtRankedTensorType dynamic{};
  dynamic.element_type = kLiteRtElementTypeFloat32;
  dynamic.layout.rank = 2;
  dynamic.layout.dimensions[0] = -1;
  dynamic.layout.dimensions[1] = 8;
  EXPECT_FALSE(DensePackedByteSize(dynamic).has_value());
}

TEST(TensorBufferCopyTest, OverlapHandlesBoundariesAndHighAddresses) {
  EXPECT_FALSE(CopyRangesOverlap(100, 0, 100, 16));
  EXPECT_FALSE(CopyRangesOverlap(100, 16, 116, 16));
  EXPECT_FALSE(CopyRangesOverlap(116, 16, 100, 16));
  EXPECT_TRUE(CopyRangesOverlap(100, 16, 115, 16));
  EXPECT_TRUE(CopyRangesOverlap(115, 16, 100, 16));
  EXPECT_TRUE(CopyRangesOverlap(100, 16, 104, 4));
  const uint64_t high = std::numeric_limits<uint64_t>::max() - 32;
  EXPECT_FALSE(CopyRangesOverlap(high, 16, high + 16, 16));
  EXPECT_TRUE(CopyRangesOverlap(high, 17, high + 16, 16));
}

TEST(TensorBufferCopyTest, EmptyBatchSucceeds) {
  std::vector<ResolvedTensorBufferCopy> resolved;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({}, /*step_ahead_active=*/true,
                                                 &resolved),
            kLiteRtStatusOk);
  EXPECT_TRUE(resolved.empty());
  EXPECT_TRUE(PlanTensorBufferCopyBatches(resolved, 64).empty());
}

TEST(TensorBufferCopyTest, ValidCopiesResolvePointersWithBufferOffsets) {
  TensorBufferCopyEntryMeta entry;
  entry.src = MakeCudaBuffer(1, 0x10000, kLiteRtElementTypeFloat32, {1, 4, 8},
                             /*buffer_offset=*/64, /*extra_alloc_bytes=*/32);
  entry.dst = MakeCudaBuffer(2, 0x20000, kLiteRtElementTypeFloat32, {1, 4, 8},
                             /*buffer_offset=*/128);
  entry.src_offset = 16;
  entry.dst_offset = 32;
  entry.size = 64;

  std::vector<ResolvedTensorBufferCopy> resolved;
  ASSERT_EQ(ValidateAndResolveTensorBufferCopies(
                {entry}, /*step_ahead_active=*/false, &resolved),
            kLiteRtStatusOk);
  ASSERT_EQ(resolved.size(), 1);
  EXPECT_EQ(resolved[0].src, FakePtr(0x10000 + 64 + 16));
  EXPECT_EQ(resolved[0].dst, FakePtr(0x20000 + 128 + 32));
  EXPECT_EQ(resolved[0].bytes, 64);
  EXPECT_EQ(resolved[0].device, 0);
}

TEST(TensorBufferCopyTest, SameBufferDisjointRangesAreValid) {
  auto buf = MakeCudaBuffer(1, 0x10000, kLiteRtElementTypeFloat16, {1, 16});
  TensorBufferCopyEntryMeta entry{buf, 0, buf, 16, 16};
  std::vector<ResolvedTensorBufferCopy> resolved;
  ASSERT_EQ(ValidateAndResolveTensorBufferCopies(
                {entry}, /*step_ahead_active=*/false, &resolved),
            kLiteRtStatusOk);
  ASSERT_EQ(resolved.size(), 1);
  EXPECT_EQ(resolved[0].src, FakePtr(0x10000));
  EXPECT_EQ(resolved[0].dst, FakePtr(0x10010));
}

TEST(TensorBufferCopyTest, InvalidArgumentsRejected) {
  auto a = MakeCudaBuffer(1, 0x10000, kLiteRtElementTypeFloat32, {1, 16});
  auto b = MakeCudaBuffer(2, 0x20000, kLiteRtElementTypeFloat32, {1, 16});
  auto c_fp16 = MakeCudaBuffer(3, 0x30000, kLiteRtElementTypeFloat16, {1, 32});
  std::vector<ResolvedTensorBufferCopy> resolved;

  // Null src or dst.
  auto null_src = a;
  null_src.buffer = nullptr;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies(
                {{null_src, 0, b, 0, 16}}, false, &resolved),
            kLiteRtStatusErrorInvalidArgument);
  auto null_dst = b;
  null_dst.buffer = nullptr;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies(
                {{a, 0, null_dst, 0, 16}}, false, &resolved),
            kLiteRtStatusErrorInvalidArgument);

  // Zero size.
  EXPECT_EQ(
      ValidateAndResolveTensorBufferCopies({{a, 0, b, 0, 0}}, false, &resolved),
      kLiteRtStatusErrorInvalidArgument);

  // Mismatched element types (even with equal packed size).
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, c_fp16, 0, 16}}, false,
                                                 &resolved),
            kLiteRtStatusErrorInvalidArgument);

  // Out of range and size_t overflow.
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 60, b, 0, 8}}, false,
                                                 &resolved),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies(
                {{a, std::numeric_limits<size_t>::max() - 4, b, 0, 8}}, false,
                &resolved),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, b, 68, 4}}, false,
                                                 &resolved),
            kLiteRtStatusErrorInvalidArgument);

  // Offset or size not a multiple of element size.
  EXPECT_EQ(
      ValidateAndResolveTensorBufferCopies({{a, 2, b, 0, 4}}, false, &resolved),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      ValidateAndResolveTensorBufferCopies({{a, 0, b, 2, 4}}, false, &resolved),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      ValidateAndResolveTensorBufferCopies({{a, 0, b, 0, 6}}, false, &resolved),
      kLiteRtStatusErrorInvalidArgument);

  // Same-buffer overlapping range.
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, a, 12, 16}}, false,
                                                 &resolved),
            kLiteRtStatusErrorInvalidArgument);

  // Distinct buffer handles aliasing overlapping device slices.
  auto alias_dst = MakeCudaBuffer(4, 0x10000, kLiteRtElementTypeFloat32,
                                  {1, 16}, /*buffer_offset=*/12);
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, alias_dst, 0, 16}},
                                                 false, &resolved),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(TensorBufferCopyTest, InvalidArgumentTakesPrecedenceOverUnsupported) {
  auto host = MakeCudaBuffer(1, 0x10000, kLiteRtElementTypeFloat32, {1, 16});
  host.buffer_type = kLiteRtTensorBufferTypeHostMemory;
  auto cuda = MakeCudaBuffer(2, 0x20000, kLiteRtElementTypeFloat32, {1, 16});
  std::vector<ResolvedTensorBufferCopy> resolved;

  // Entry 0 is host memory (Unsupported), entry 1 has zero size
  // (InvalidArgument): InvalidArgument wins.
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies(
                {{host, 0, cuda, 0, 16}, {cuda, 0, cuda, 16, 0}},
                /*step_ahead_active=*/true, &resolved),
            kLiteRtStatusErrorInvalidArgument);

  // Mismatched types on a host buffer still returns InvalidArgument.
  auto host_i8 = MakeCudaBuffer(3, 0x30000, kLiteRtElementTypeInt8, {1, 64});
  host_i8.buffer_type = kLiteRtTensorBufferTypeHostMemory;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{host_i8, 0, cuda, 0, 16}},
                                                 false, &resolved),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(TensorBufferCopyTest, UnsupportedLayoutsStorageDevicesAndStepAhead) {
  auto a = MakeCudaBuffer(1, 0x10000, kLiteRtElementTypeFloat32, {1, 2, 4, 8});
  auto b = MakeCudaBuffer(2, 0x20000, kLiteRtElementTypeFloat32, {1, 2, 4, 8});
  std::vector<ResolvedTensorBufferCopy> resolved;

  // Host memory buffer.
  auto host = a;
  host.buffer_type = kLiteRtTensorBufferTypeHostMemory;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{host, 0, b, 0, 16}}, false,
                                                 &resolved),
            kLiteRtStatusErrorUnsupported);

  // Sequence-major value cache strides.
  auto seq_major = a;
  seq_major.tensor_type.layout.has_strides = true;
  ASSERT_TRUE(GetTransposedValueCacheStrides(
      seq_major.tensor_type.layout, seq_major.tensor_type.layout.strides));
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{seq_major, 0, b, 0, 16}},
                                                 false, &resolved),
            kLiteRtStatusErrorUnsupported);

  // Padded strides.
  auto padded = b;
  padded.tensor_type.layout.has_strides = true;
  padded.tensor_type.layout.strides[0] = 128;
  padded.tensor_type.layout.strides[1] = 64;
  padded.tensor_type.layout.strides[2] = 16;
  padded.tensor_type.layout.strides[3] = 1;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, padded, 0, 16}}, false,
                                                 &resolved),
            kLiteRtStatusErrorUnsupported);

  // Explicit dense strides are supported.
  auto dense_strided = b;
  dense_strided.tensor_type.layout.has_strides = true;
  dense_strided.tensor_type.layout.strides[0] = 64;
  dense_strided.tensor_type.layout.strides[1] = 32;
  dense_strided.tensor_type.layout.strides[2] = 8;
  dense_strided.tensor_type.layout.strides[3] = 1;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, dense_strided, 0, 16}},
                                                 false, &resolved),
            kLiteRtStatusOk);

  // Packed size mismatch with dense tensor dimensions.
  auto padded_packed = b;
  padded_packed.packed_size += 16;
  padded_packed.allocation_size += 16;
  padded_packed.registered_device_bytes += 16;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, padded_packed, 0, 16}},
                                                 false, &resolved),
            kLiteRtStatusErrorUnsupported);

  // Half-storage (FP32 cache allocated at FP16 device byte size).
  auto half_alloc = a;
  half_alloc.allocation_size = a.packed_size / 2;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{half_alloc, 0, b, 0, 16}},
                                                 false, &resolved),
            kLiteRtStatusErrorUnsupported);

  auto half_registered = b;
  half_registered.registered_device_bytes = b.packed_size / 2;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies(
                {{a, 0, half_registered, 0, 16}}, false, &resolved),
            kLiteRtStatusErrorUnsupported);

  // Non-device pointer under CUDA buffer type.
  auto non_device = b;
  non_device.is_cuda_device_memory = false;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, non_device, 0, 16}},
                                                 false, &resolved),
            kLiteRtStatusErrorUnsupported);

  // Different CUDA devices.
  auto other_dev = b;
  other_dev.device = 1;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, other_dev, 0, 16}},
                                                 false, &resolved),
            kLiteRtStatusErrorUnsupported);

  // Step ahead active or device snapshot attached to a buffer.
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{a, 0, b, 0, 16}},
                                                 /*step_ahead_active=*/true,
                                                 &resolved),
            kLiteRtStatusErrorUnsupported);
  auto snap = a;
  snap.has_snapshot = true;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{snap, 0, b, 0, 16}}, false,
                                                 &resolved),
            kLiteRtStatusErrorUnsupported);

  // Sub-byte INT4 tensor.
  auto i4_a = MakeCudaBuffer(5, 0x50000, kLiteRtElementTypeInt4, {1, 32});
  i4_a.packed_size = 16;
  i4_a.allocation_size = 16;
  auto i4_b = MakeCudaBuffer(6, 0x60000, kLiteRtElementTypeInt4, {1, 32});
  i4_b.packed_size = 16;
  i4_b.allocation_size = 16;
  EXPECT_EQ(ValidateAndResolveTensorBufferCopies({{i4_a, 0, i4_b, 0, 8}}, false,
                                                 &resolved),
            kLiteRtStatusErrorUnsupported);
}

TEST(TensorBufferCopyTest, BatchPlannerGroupsDisjointAndBroadcastAndSplitsHazards) {
  auto make_copy = [](uintptr_t dst, uintptr_t src, size_t bytes) {
    return ResolvedTensorBufferCopy{FakePtr(dst), FakePtr(src), bytes, 0};
  };

  // 70 disjoint copies split into 64 + 6.
  std::vector<ResolvedTensorBufferCopy> disjoint;
  for (size_t i = 0; i < 70; ++i) {
    disjoint.push_back(make_copy(0x100000 + i * 64, 0x200000 + i * 64, 64));
  }
  auto batches = PlanTensorBufferCopyBatches(disjoint, 64);
  ASSERT_EQ(batches.size(), 2);
  EXPECT_EQ(batches[0].begin, 0);
  EXPECT_EQ(batches[0].count, 64);
  EXPECT_EQ(batches[1].begin, 64);
  EXPECT_EQ(batches[1].count, 6);

  // Broadcast (RAR: same src -> disjoint dsts) stays in one batch.
  std::vector<ResolvedTensorBufferCopy> broadcast = {
      make_copy(0x10000, 0x50000, 64),
      make_copy(0x20000, 0x50000, 64),
      make_copy(0x30000, 0x50020, 32),
  };
  batches = PlanTensorBufferCopyBatches(broadcast, 64);
  ASSERT_EQ(batches.size(), 1);
  EXPECT_EQ(batches[0].begin, 0);
  EXPECT_EQ(batches[0].count, 3);

  // RAW: entry 0 writes A, entry 1 reads A -> two batches.
  batches = PlanTensorBufferCopyBatches(
      {make_copy(0x10000, 0x20000, 64), make_copy(0x30000, 0x10020, 32)}, 64);
  ASSERT_EQ(batches.size(), 2);
  EXPECT_EQ(batches[0].begin, 0);
  EXPECT_EQ(batches[0].count, 1);
  EXPECT_EQ(batches[1].begin, 1);
  EXPECT_EQ(batches[1].count, 1);

  // WAR: entry 0 reads A, entry 1 writes A -> two batches.
  batches = PlanTensorBufferCopyBatches(
      {make_copy(0x20000, 0x10000, 64), make_copy(0x10010, 0x30000, 16)}, 64);
  ASSERT_EQ(batches.size(), 2);

  // WAW: entry 0 writes A, entry 1 writes overlapping A -> two batches.
  batches = PlanTensorBufferCopyBatches(
      {make_copy(0x10000, 0x20000, 64), make_copy(0x10000, 0x30000, 32)}, 64);
  ASSERT_EQ(batches.size(), 2);
}

}  // namespace
}  // namespace litert::nvidia
