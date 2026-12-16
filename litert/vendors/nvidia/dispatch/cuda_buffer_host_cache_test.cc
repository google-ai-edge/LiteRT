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

#include "litert/vendors/nvidia/dispatch/cuda_buffer_host_cache.h"
#include "litert/vendors/nvidia/dispatch/logits_snapshot.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

struct FakeCudaBufferInfo {
  void* memory_handle = nullptr;
  size_t copy_bytes = 0;
  void* host_cache = nullptr;
  bool host_cache_pinned = false;
  BufferCopyState copy_state;
};

size_t FakeCopyBytes(const FakeCudaBufferInfo& info) { return info.copy_bytes; }

using TestIndex =
    CudaBufferHostCacheIndex<FakeCudaBufferInfo, decltype(&FakeCopyBytes)>;

void* Addr(uintptr_t v) { return reinterpret_cast<void*>(v); }

TEST(CudaBufferHostCacheTest, ByteRangesOverlapEdgeCases) {
  EXPECT_FALSE(ByteRangesOverlap(nullptr, 16, Addr(0x1000), 16));
  EXPECT_FALSE(ByteRangesOverlap(Addr(0x1000), 0, Addr(0x1000), 16));
  EXPECT_FALSE(ByteRangesOverlap(Addr(0x1000), 16, Addr(0x1010), 16));
  EXPECT_FALSE(ByteRangesOverlap(Addr(0x1010), 16, Addr(0x1000), 16));
  EXPECT_TRUE(ByteRangesOverlap(Addr(0x1000), 16, Addr(0x100F), 16));
  EXPECT_TRUE(ByteRangesOverlap(Addr(0x100F), 16, Addr(0x1000), 16));
  EXPECT_TRUE(ByteRangesOverlap(Addr(0x1000), 64, Addr(0x1020), 32));
  EXPECT_TRUE(ByteRangesOverlap(Addr(0x1020), 32, Addr(0x1000), 64));

  // Near UINTPTR_MAX without arithmetic overflow.
  const uintptr_t hi = std::numeric_limits<uintptr_t>::max() - 16;
  EXPECT_TRUE(ByteRangesOverlap(Addr(hi), 16, Addr(hi + 8), 8));
  EXPECT_FALSE(ByteRangesOverlap(Addr(hi), 8, Addr(hi + 8), 8));
}

TEST(CudaBufferHostCacheTest,
     ParentOffsetZeroAndOffsetNSubviewsPrefetchAndDiscardAcrossSteps) {
  TestIndex index(&FakeCopyBytes);
  constexpr uintptr_t kBase = 0x100000;
  constexpr size_t kHalf = 32;
  constexpr size_t kFull = 64;

  std::vector<uint8_t> parent_host(kFull, 0);
  std::vector<uint8_t> view0_host(kHalf, 0);
  std::vector<uint8_t> view1_host(kHalf, 0);

  FakeCudaBufferInfo parent{Addr(kBase), kFull, parent_host.data(), true};
  FakeCudaBufferInfo view0{Addr(kBase), kHalf, view0_host.data(), true};
  FakeCudaBufferInfo view1{Addr(kBase + kHalf), kHalf, view1_host.data(), true};
  index.Add(&parent);
  index.Add(&view0);
  index.Add(&view1);

  // Step 1: writer updates offset-0 subview and offset-N subview.
  parent.copy_state.MarkHostCurrent();
  view0.copy_state.MarkHostCurrent();
  view1.copy_state.MarkHostCurrent();

  index.Discard(Addr(kBase), kHalf);
  EXPECT_FALSE(parent.copy_state.host_current());
  EXPECT_FALSE(view0.copy_state.host_current());
  EXPECT_TRUE(view1.copy_state.host_current());

  index.Discard(Addr(kBase + kHalf), kHalf);
  EXPECT_FALSE(parent.copy_state.host_current());
  EXPECT_FALSE(view0.copy_state.host_current());
  EXPECT_FALSE(view1.copy_state.host_current());

  // Prefetching the offset-0 subview targets ONLY view0 (never parent).
  auto t0 = index.FindPrefetchTarget(Addr(kBase), kHalf);
  ASSERT_TRUE(t0.has_value());
  EXPECT_EQ(t0->info, &view0);
  EXPECT_EQ(t0->host_cache, view0_host.data());
  EXPECT_EQ(t0->bytes, kHalf);

  auto t1 = index.FindPrefetchTarget(Addr(kBase + kHalf), kHalf);
  ASSERT_TRUE(t1.has_value());
  EXPECT_EQ(t1->info, &view1);
  EXPECT_EQ(t1->host_cache, view1_host.data());

  EXPECT_TRUE(index.MarkHostCurrent(t0->info));
  EXPECT_TRUE(index.MarkHostCurrent(t1->info));
  EXPECT_TRUE(view0.copy_state.host_current());
  EXPECT_TRUE(view1.copy_state.host_current());
  EXPECT_FALSE(parent.copy_state.host_current());

  // Step 2: writer updates the full parent buffer; Discard must invalidate
  // parent, offset-0 view0, AND offset-N view1.
  index.Discard(Addr(kBase), kFull);
  EXPECT_FALSE(parent.copy_state.host_current());
  EXPECT_FALSE(view0.copy_state.host_current());
  EXPECT_FALSE(view1.copy_state.host_current());

  auto t_parent = index.FindPrefetchTarget(Addr(kBase), kFull);
  ASSERT_TRUE(t_parent.has_value());
  EXPECT_EQ(t_parent->info, &parent);
  EXPECT_EQ(t_parent->host_cache, parent_host.data());

  EXPECT_TRUE(index.MarkHostCurrent(t_parent->info));
  EXPECT_TRUE(parent.copy_state.host_current());
  EXPECT_FALSE(view0.copy_state.host_current());
  EXPECT_FALSE(view1.copy_state.host_current());
}

TEST(CudaBufferHostCacheTest, DuplicateExactSizeAliasesSkipPrefetch) {
  TestIndex index(&FakeCopyBytes);
  constexpr uintptr_t kBase = 0x200000;
  std::vector<uint8_t> host_a(32, 0);
  std::vector<uint8_t> host_b(32, 0);

  FakeCudaBufferInfo a{Addr(kBase), 32, host_a.data(), true};
  FakeCudaBufferInfo b{Addr(kBase), 32, host_b.data(), true};
  index.Add(&a);
  index.Add(&b);

  EXPECT_FALSE(index.FindPrefetchTarget(Addr(kBase), 32).has_value());
}

TEST(CudaBufferHostCacheTest, UnmatchedSliceSizeSkipsPrefetch) {
  TestIndex index(&FakeCopyBytes);
  constexpr uintptr_t kBase = 0x300000;
  std::vector<uint8_t> parent_host(64, 0);

  FakeCudaBufferInfo parent{Addr(kBase), 64, parent_host.data(), true};
  index.Add(&parent);

  // An output writing only the first 32 bytes must not prefetch into the 64B
  // parent cache.
  EXPECT_FALSE(index.FindPrefetchTarget(Addr(kBase), 32).has_value());
  EXPECT_TRUE(index.FindPrefetchTarget(Addr(kBase), 64).has_value());
}

TEST(CudaBufferHostCacheTest, RemovedTargetBeforeMarkOrCopyIsIgnoredSafely) {
  TestIndex index(&FakeCopyBytes);
  constexpr uintptr_t kBase = 0x400000;
  std::vector<uint8_t> host(16, 0x11);
  std::vector<uint8_t> staged(16, 0x22);

  FakeCudaBufferInfo info{Addr(kBase), 16, host.data(), true};
  index.Add(&info);
  auto target = index.FindPrefetchTarget(Addr(kBase), 16);
  ASSERT_TRUE(target.has_value());

  // Live copy updates host_cache and marks current.
  EXPECT_TRUE(
      index.CopyAndMarkHostCurrent(target->info, staged.data(), staged.size()));
  EXPECT_TRUE(info.copy_state.host_current());
  EXPECT_EQ(host, staged);

  // After removal, stale target pointers are ignored without touching them.
  index.Remove(&info);
  info.copy_state.Discard();
  std::vector<uint8_t> staged2(16, 0x33);
  EXPECT_FALSE(index.MarkHostCurrent(target->info));
  EXPECT_FALSE(index.CopyAndMarkHostCurrent(target->info, staged2.data(),
                                            staged2.size()));
  EXPECT_FALSE(info.copy_state.host_current());
  EXPECT_EQ(host, staged);
}

TEST(CudaBufferHostCacheTest,
     HostWriteOnSubviewInvalidatesAndUploadsForParent) {
  TestIndex index(&FakeCopyBytes);
  constexpr uintptr_t kBase = 0x500000;
  std::vector<uint8_t> parent_host(64, 0);
  std::vector<uint8_t> view1_host(32, 0);

  FakeCudaBufferInfo parent{Addr(kBase), 64, parent_host.data(), true};
  FakeCudaBufferInfo view1{Addr(kBase + 32), 32, view1_host.data(), true};
  parent.copy_state.MarkHostCurrent();
  index.Add(&parent);
  index.Add(&view1);

  index.MarkHostWrite(&view1);
  EXPECT_TRUE(view1.copy_state.host_newer());
  EXPECT_FALSE(view1.copy_state.host_current());
  EXPECT_FALSE(parent.copy_state.host_current());

  const std::vector<FakeCudaBufferInfo*> dirty =
      index.DirtyOverlapping(Addr(kBase), 64);
  ASSERT_EQ(dirty.size(), 1u);
  EXPECT_EQ(dirty[0], &view1);
}

TEST(CudaBufferHostCacheTest,
     DisjointFastPathAndFallbackRangesStayExactAcrossAddAndRemove) {
  TestIndex index(&FakeCopyBytes);
  constexpr uintptr_t kBase = 0x600000;
  std::vector<uint8_t> h0(64, 0);
  std::vector<uint8_t> h1(64, 0);
  std::vector<uint8_t> h_sub(32, 0);

  FakeCudaBufferInfo b0{Addr(kBase), 64, h0.data(), true};
  FakeCudaBufferInfo b1{Addr(kBase + 64), 64, h1.data(), true};
  FakeCudaBufferInfo sub{Addr(kBase + 32), 32, h_sub.data(), true};
  index.Add(&b0);
  index.Add(&b1);

  // Disjoint fast path: exact discard affects only b0, not b1.
  b0.copy_state.MarkHostCurrent();
  b1.copy_state.MarkHostCurrent();
  index.Discard(Addr(kBase), 64);
  EXPECT_FALSE(b0.copy_state.host_current());
  EXPECT_TRUE(b1.copy_state.host_current());

  // Unregistered offset subview inside b0 still invalidates b0 even while
  // registered ranges are disjoint.
  b0.copy_state.MarkHostCurrent();
  index.Discard(Addr(kBase + 32), 16);
  EXPECT_FALSE(b0.copy_state.host_current());
  EXPECT_TRUE(b1.copy_state.host_current());

  // Spanning range larger than b0 invalidates both b0 and b1.
  b0.copy_state.MarkHostCurrent();
  b1.copy_state.MarkHostCurrent();
  index.Discard(Addr(kBase), 96);
  EXPECT_FALSE(b0.copy_state.host_current());
  EXPECT_FALSE(b1.copy_state.host_current());

  // Adding and then removing an overlapping subview preserves exactness in both
  // overlapping and restored-disjoint modes.
  index.Add(&sub);
  b0.copy_state.MarkHostCurrent();
  sub.copy_state.MarkHostCurrent();
  index.Discard(Addr(kBase), 64);
  EXPECT_FALSE(b0.copy_state.host_current());
  EXPECT_FALSE(sub.copy_state.host_current());

  index.Remove(&sub);
  b0.copy_state.MarkHostCurrent();
  b1.copy_state.MarkHostCurrent();
  index.Discard(Addr(kBase), 64);
  EXPECT_FALSE(b0.copy_state.host_current());
  EXPECT_TRUE(b1.copy_state.host_current());
}

}  // namespace
}  // namespace litert::nvidia
