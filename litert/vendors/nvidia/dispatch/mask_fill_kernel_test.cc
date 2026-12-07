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

#include "litert/vendors/nvidia/dispatch/mask_fill_kernel.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"

namespace {

using litert::nvidia::BoolMaskScanPool;
using litert::nvidia::ScanBoolMaskRow;

struct CudaDeleter {
  void operator()(void* ptr) const {
    if (ptr != nullptr) cudaFree(ptr);
  }
};
using CudaAllocation = std::unique_ptr<void, CudaDeleter>;

struct HostPinnedDeleter {
  void operator()(void* ptr) const {
    if (ptr != nullptr) cudaFreeHost(ptr);
  }
};
using HostPinnedAllocation = std::unique_ptr<void, HostPinnedDeleter>;

CudaAllocation AllocateCuda(size_t bytes) {
  void* ptr = nullptr;
  if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
    ADD_FAILURE() << "cudaMalloc(" << bytes << ") failed";
  }
  return CudaAllocation(ptr);
}

HostPinnedAllocation AllocatePinned(size_t bytes) {
  void* ptr = nullptr;
  if (cudaMallocHost(&ptr, bytes) != cudaSuccess) {
    ADD_FAILURE() << "cudaMallocHost(" << bytes << ") failed";
  }
  return HostPinnedAllocation(ptr);
}

bool NaiveSingleInterval(const uint8_t* row, int32_t cols, int32_t* out_lo,
                         int32_t* out_hi) {
  int32_t lo = -1;
  int32_t hi = -1;
  bool closed = false;
  for (int32_t c = 0; c < cols; ++c) {
    const uint8_t v = row[c];
    if (v != 0u && v != 1u) {
      return false;
    }
    if (v == 1u) {
      if (closed) {
        return false;
      }
      if (lo < 0) {
        lo = c;
      }
      hi = c + 1;
    } else if (lo >= 0) {
      closed = true;
    }
  }
  if (lo < 0) {
    *out_lo = 0;
    *out_hi = 0;
  } else {
    *out_lo = lo;
    *out_hi = hi;
  }
  return true;
}

void FillReferenceRow(uint8_t* dst, int32_t cols, int32_t lo, int32_t hi) {
  std::memset(dst, 0, static_cast<size_t>(cols));
  const int32_t clamped_lo = std::max<int32_t>(0, lo);
  const int32_t clamped_hi = std::min<int32_t>(cols, hi);
  if (clamped_lo < clamped_hi) {
    std::memset(dst + clamped_lo, 1,
                static_cast<size_t>(clamped_hi - clamped_lo));
  }
}

void BuildMaskWithIntervals(uint8_t* host, int32_t rows, int32_t cols,
                            const std::vector<int32_t>& bounds) {
  for (int32_t r = 0; r < rows; ++r) {
    FillReferenceRow(host + static_cast<size_t>(r) * cols, cols,
                     bounds[static_cast<size_t>(r) * 2],
                     bounds[static_cast<size_t>(r) * 2 + 1]);
  }
}

std::vector<int32_t> MixedPatternBounds(int32_t rows, int32_t cols) {
  std::vector<int32_t> bounds(static_cast<size_t>(rows) * 2, 0);
  for (int32_t r = 0; r < rows; ++r) {
    int32_t lo = 0;
    int32_t hi = 0;
    const int kind = r % 6;
    if (kind == 0) {
      // Causal prefix mask.
      lo = 0;
      hi = std::min<int32_t>(cols, 1024 + r + 1);
    } else if (kind == 1) {
      // Sliding-window mask with unaligned edges.
      hi = std::min<int32_t>(cols, 2003 + r * 3);
      lo = std::max<int32_t>(0, hi - 517);
    } else if (kind == 2) {
      // Padded empty row.
      lo = 0;
      hi = 0;
    } else if (kind == 3) {
      // Full-row ones.
      lo = 0;
      hi = cols;
    } else if (kind == 4) {
      // Unaligned middle slice crossing 16B and 32B boundaries.
      lo = std::min<int32_t>(cols, 17 + (r % 31));
      hi = std::min<int32_t>(cols, lo + 257);
      if (lo >= hi) {
        lo = 0;
        hi = 0;
      }
    } else {
      // Single-element interval.
      const int32_t pos = std::min<int32_t>(cols - 1, 35 + r);
      lo = pos;
      hi = pos + 1;
    }
    bounds[static_cast<size_t>(r) * 2] = lo;
    bounds[static_cast<size_t>(r) * 2 + 1] = hi;
  }
  return bounds;
}

TEST(MaskFillKernelTest, HostScanMatchesNaiveAcrossAlignmentsAndIntervals) {
  std::vector<uint8_t> storage(256, 0xCC);
  for (int offset = 0; offset < 32; ++offset) {
    uint8_t* row = storage.data() + offset;
    for (const int32_t cols : {0, 1, 7, 8, 9, 31, 32, 33, 64, 97}) {
      // Empty all-zero row.
      std::memset(row, 0, static_cast<size_t>(cols));
      int32_t lo = -1;
      int32_t hi = -1;
      ASSERT_TRUE(ScanBoolMaskRow(row, cols, &lo, &hi))
          << "offset=" << offset << " cols=" << cols;
      EXPECT_EQ(lo, 0);
      EXPECT_EQ(hi, 0);

      // Single-interval exhaustive sweep on boundary points.
      for (int32_t target_lo = 0; target_lo < cols; target_lo += 5) {
        for (int32_t target_hi = target_lo + 1; target_hi <= cols;
             target_hi += 7) {
          FillReferenceRow(row, cols, target_lo, target_hi);
          int32_t ref_lo = -1;
          int32_t ref_hi = -1;
          ASSERT_TRUE(NaiveSingleInterval(row, cols, &ref_lo, &ref_hi));
          EXPECT_TRUE(ScanBoolMaskRow(row, cols, &lo, &hi));
          EXPECT_EQ(lo, ref_lo);
          EXPECT_EQ(hi, ref_hi);
        }
      }
    }
  }
}

TEST(MaskFillKernelTest, HostScanRejectsNonBoolBytesAndDisjointIntervals) {
  // Include 0x03 inside all-1s runs to catch bitwise-AND masking pitfalls.
  std::vector<uint8_t> buf(4128, 0);
  for (const int offset : {0, 3, 7, 15, 29}) {
    uint8_t* row = buf.data() + offset;
    const int32_t cols = 4099;

    // Disjoint intervals inside the same 32-byte block and far apart.
    FillReferenceRow(row, cols, 10, 50);
    std::memset(row + 100, 1, 20);
    int32_t lo = -1;
    int32_t hi = -1;
    EXPECT_FALSE(ScanBoolMaskRow(row, cols, &lo, &hi));

    FillReferenceRow(row, cols, 32, 37);
    row[38] = 1;
    EXPECT_FALSE(ScanBoolMaskRow(row, cols, &lo, &hi));

    // Non-boolean bytes in State 0 (leading 0s), State 1 (1s), State 2, tail.
    for (const uint8_t bad : {uint8_t{2}, uint8_t{3}, uint8_t{255}}) {
      for (const int32_t pos : {0, 17, 64, 513, 4096, 4098}) {
        FillReferenceRow(row, cols, 32, 128);
        row[pos] = bad;
        EXPECT_FALSE(ScanBoolMaskRow(row, cols, &lo, &hi))
            << "offset=" << offset << " pos=" << pos
            << " bad=" << static_cast<int>(bad);
      }
    }
  }
}

TEST(MaskFillKernelTest, HostScanPoolMatchesSingleThreadAndRejectsOnDefect) {
  BoolMaskScanPool auto_pool;
  EXPECT_EQ(auto_pool.worker_count(), 0u);

  // Under 8 MiB stays inline without spawning pool threads.
  {
    constexpr int32_t kSmallRows = 64;
    constexpr int32_t kSmallCols = 4096;
    std::vector<uint8_t> small_mask(
        static_cast<size_t>(kSmallRows) * kSmallCols, 0);
    const std::vector<int32_t> expected =
        MixedPatternBounds(kSmallRows, kSmallCols);
    BuildMaskWithIntervals(small_mask.data(), kSmallRows, kSmallCols, expected);
    std::vector<int32_t> got(static_cast<size_t>(kSmallRows) * 2, -1);
    ASSERT_TRUE(
        auto_pool.Scan(small_mask.data(), kSmallRows, kSmallCols, got.data()));
    EXPECT_EQ(got, expected);
    EXPECT_EQ(auto_pool.worker_count(), 0u);
  }

  for (const auto [rows, cols] : std::vector<std::pair<int32_t, int32_t>>{
           {2, 4194304},
           {64, 131072},
           {1024, 8192},
           {257, 32803},
       }) {
    std::vector<uint8_t> mask(static_cast<size_t>(rows) * cols, 0);
    const std::vector<int32_t> expected = MixedPatternBounds(rows, cols);
    BuildMaskWithIntervals(mask.data(), rows, cols, expected);

    std::vector<int32_t> got(static_cast<size_t>(rows) * 2, -1);
    ASSERT_TRUE(auto_pool.Scan(mask.data(), rows, cols, got.data()))
        << "rows=" << rows << " cols=" << cols;
    EXPECT_EQ(got, expected);
    EXPECT_GE(auto_pool.worker_count(), 1u);
    EXPECT_LE(auto_pool.worker_count(), 7u);

    // Inject non-0/1 byte in first, middle, or last row.
    for (const int32_t bad_row : {0, rows / 2, rows - 1}) {
      const size_t idx =
          static_cast<size_t>(bad_row) * cols + static_cast<size_t>(cols / 2);
      const uint8_t saved = mask[idx];
      mask[idx] = 2u;
      EXPECT_FALSE(auto_pool.Scan(mask.data(), rows, cols, got.data()));
      mask[idx] = saved;
    }

    // Inject a disconnected interval in a row.
    const int32_t test_row = std::max<int32_t>(0, rows - 1);
    uint8_t* rptr = mask.data() + static_cast<size_t>(test_row) * cols;
    FillReferenceRow(rptr, cols, 10, 50);
    std::memset(rptr + 100, 1, 20);
    EXPECT_FALSE(auto_pool.Scan(mask.data(), rows, cols, got.data()));
  }
}

TEST(MaskFillKernelTest, InvalidArgumentsReturnCudaErrorInvalidValue) {
  int32_t bounds_dummy[2] = {0, 1};
  uint8_t dst_dummy = 0;
  EXPECT_EQ(LiteRtNvidiaLaunchFillBoolIntervals(nullptr, bounds_dummy, 2, 16,
                                                nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(
      LiteRtNvidiaLaunchFillBoolIntervals(&dst_dummy, nullptr, 2, 16, nullptr),
      cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchFillBoolIntervals(&dst_dummy, bounds_dummy, 0, 16,
                                                nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchFillBoolIntervals(&dst_dummy, bounds_dummy, 2, 0,
                                                nullptr),
            cudaErrorInvalidValue);
}

TEST(MaskFillKernelTest, FillBoolIntervalsBitExactAcrossShapes) {
  struct ShapeCase {
    int32_t rows;
    int32_t cols;
    size_t dst_misalign;
  };
  const ShapeCase cases[] = {
      {2, 4096, 0},  {2, 4099, 3},    {64, 4096, 0},
      {64, 4099, 0}, {1024, 4096, 0}, {1024, 131072, 0},
  };

  for (const ShapeCase& sc : cases) {
    const size_t bytes = static_cast<size_t>(sc.rows) * sc.cols;
    const std::vector<int32_t> expected_bounds =
        MixedPatternBounds(sc.rows, sc.cols);

    std::vector<uint8_t> ref(bytes, 0);
    BuildMaskWithIntervals(ref.data(), sc.rows, sc.cols, expected_bounds);

    BoolMaskScanPool pool;
    std::vector<int32_t> scanned_bounds(static_cast<size_t>(sc.rows) * 2, -1);
    ASSERT_TRUE(pool.Scan(ref.data(), sc.rows, sc.cols, scanned_bounds.data()));
    EXPECT_EQ(scanned_bounds, expected_bounds);

    auto d_dst_alloc = AllocateCuda(bytes + sc.dst_misalign + 32);
    auto d_bounds = AllocateCuda(scanned_bounds.size() * sizeof(int32_t));
    uint8_t* d_dst = static_cast<uint8_t*>(d_dst_alloc.get()) + sc.dst_misalign;

    // Poison destination before filling to verify every 0 and 1 byte is
    // written.
    ASSERT_EQ(cudaMemset(d_dst, 0xAA, bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_bounds.get(), scanned_bounds.data(),
                         scanned_bounds.size() * sizeof(int32_t),
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    ASSERT_EQ(LiteRtNvidiaLaunchFillBoolIntervals(
                  d_dst, static_cast<const int32_t*>(d_bounds.get()), sc.rows,
                  sc.cols, nullptr),
              cudaSuccess);

    std::vector<uint8_t> got(bytes, 0);
    ASSERT_EQ(cudaMemcpy(got.data(), d_dst, bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(got.data(), ref.data(), bytes), 0)
        << "rows=" << sc.rows << " cols=" << sc.cols
        << " misalign=" << sc.dst_misalign;
  }
}

TEST(MaskFillKernelTest, SparseUploadParityAndFallbackOnDevice) {
  constexpr int32_t kRows = 64;
  constexpr int32_t kCols = 131072;
  const size_t bytes = static_cast<size_t>(kRows) * kCols;

  auto h_pinned = AllocatePinned(bytes);
  uint8_t* host = static_cast<uint8_t*>(h_pinned.get());
  auto d_dst = AllocateCuda(bytes);
  auto h_bounds =
      AllocatePinned(static_cast<size_t>(kRows) * 2 * sizeof(int32_t));
  auto d_bounds =
      AllocateCuda(static_cast<size_t>(kRows) * 2 * sizeof(int32_t));
  BoolMaskScanPool pool;

  auto run_upload_and_check = [&](bool expect_sparse) {
    ASSERT_EQ(cudaMemset(d_dst.get(), 0x5A, bytes), cudaSuccess);
    int32_t* hb = static_cast<int32_t*>(h_bounds.get());
    const bool scanned = pool.Scan(host, kRows, kCols, hb);
    EXPECT_EQ(scanned, expect_sparse);
    if (scanned) {
      ASSERT_EQ(
          cudaMemcpyAsync(d_bounds.get(), hb,
                          static_cast<size_t>(kRows) * 2 * sizeof(int32_t),
                          cudaMemcpyHostToDevice, nullptr),
          cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchFillBoolIntervals(
                    d_dst.get(), static_cast<const int32_t*>(d_bounds.get()),
                    kRows, kCols, nullptr),
                cudaSuccess);
    } else {
      ASSERT_EQ(
          cudaMemcpyAsync(d_dst.get(), host, bytes, cudaMemcpyHostToDevice),
          cudaSuccess);
    }
    std::vector<uint8_t> actual(bytes, 0);
    ASSERT_EQ(
        cudaMemcpy(actual.data(), d_dst.get(), bytes, cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(std::memcmp(actual.data(), host, bytes), 0);
  };

  // Case A: valid single-interval mask uses fast path.
  const std::vector<int32_t> bounds = MixedPatternBounds(kRows, kCols);
  BuildMaskWithIntervals(host, kRows, kCols, bounds);
  run_upload_and_check(/*expect_sparse=*/true);

  // Case B: byte == 2 forces fallback and still matches memcmp == 0.
  host[static_cast<size_t>(17) * kCols + 1003] = 2u;
  run_upload_and_check(/*expect_sparse=*/false);

  // Case C: two disconnected 1-runs [10, 50) + [100, 120) force fallback.
  BuildMaskWithIntervals(host, kRows, kCols, bounds);
  uint8_t* bad_row = host + static_cast<size_t>(33) * kCols;
  FillReferenceRow(bad_row, kCols, 10, 50);
  std::memset(bad_row + 100, 1, 20);
  run_upload_and_check(/*expect_sparse=*/false);
}

TEST(MaskFillKernelTest, BackToBackStreamMasksDoNotCollide) {
  constexpr int32_t kRows = 64;
  constexpr int32_t kCols = 4096;
  constexpr size_t kSlots = 4;
  const size_t bytes = static_cast<size_t>(kRows) * kCols;
  const size_t bounds_bytes = static_cast<size_t>(kRows) * 2 * sizeof(int32_t);

  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  BoolMaskScanPool pool;
  std::vector<HostPinnedAllocation> h_bounds_slots;
  std::vector<CudaAllocation> d_bounds_slots;
  std::vector<CudaAllocation> d_dst_slots;
  std::vector<std::vector<uint8_t>> refs(kSlots);
  cudaEvent_t done[kSlots] = {};

  for (size_t s = 0; s < kSlots; ++s) {
    ASSERT_EQ(cudaEventCreateWithFlags(&done[s], cudaEventDisableTiming),
              cudaSuccess);
    h_bounds_slots.push_back(AllocatePinned(bounds_bytes));
    d_bounds_slots.push_back(AllocateCuda(bounds_bytes));
    d_dst_slots.push_back(AllocateCuda(bytes));
    std::vector<int32_t> b(static_cast<size_t>(kRows) * 2, 0);
    for (int32_t r = 0; r < kRows; ++r) {
      b[static_cast<size_t>(r) * 2] = static_cast<int32_t>(s * 11 + r);
      b[static_cast<size_t>(r) * 2 + 1] =
          std::min<int32_t>(kCols, static_cast<int32_t>(s * 11 + r + 513));
    }
    refs[s].resize(bytes, 0);
    BuildMaskWithIntervals(refs[s].data(), kRows, kCols, b);
    ASSERT_TRUE(pool.Scan(refs[s].data(), kRows, kCols,
                          static_cast<int32_t*>(h_bounds_slots[s].get())));
    ASSERT_EQ(cudaMemsetAsync(d_dst_slots[s].get(), 0x55, bytes, stream),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpyAsync(d_bounds_slots[s].get(), h_bounds_slots[s].get(),
                              bounds_bytes, cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchFillBoolIntervals(
                  d_dst_slots[s].get(),
                  static_cast<const int32_t*>(d_bounds_slots[s].get()), kRows,
                  kCols, stream),
              cudaSuccess);
    ASSERT_EQ(cudaEventRecord(done[s], stream), cudaSuccess);
  }
  for (size_t s = 0; s < kSlots; ++s) {
    ASSERT_EQ(cudaEventSynchronize(done[s]), cudaSuccess);
    std::vector<uint8_t> actual(bytes, 0);
    ASSERT_EQ(cudaMemcpy(actual.data(), d_dst_slots[s].get(), bytes,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(std::memcmp(actual.data(), refs[s].data(), bytes), 0)
        << "slot=" << s;
    cudaEventDestroy(done[s]);
  }
  cudaStreamDestroy(stream);
}

TEST(MaskFillKernelTest, TimesSparseMaskUploadVsMemcpy) {
  const char* timing = std::getenv("LITERT_NVIDIA_MASK_FILL_TIMING");
  if (timing == nullptr || timing[0] == '\0' || std::strcmp(timing, "0") == 0) {
    return;
  }
  constexpr int32_t kRows = 1024;
  constexpr int32_t kCols = 262144;  // 256 MiB
  const size_t bytes = static_cast<size_t>(kRows) * kCols;
  const size_t bounds_bytes = static_cast<size_t>(kRows) * 2 * sizeof(int32_t);

  auto h_mask = AllocatePinned(bytes);
  auto h_bounds = AllocatePinned(bounds_bytes);
  auto d_mask = AllocateCuda(bytes);
  auto d_bounds = AllocateCuda(bounds_bytes);
  uint8_t* mask = static_cast<uint8_t*>(h_mask.get());
  int32_t* bounds = static_cast<int32_t*>(h_bounds.get());

  for (int32_t r = 0; r < kRows; ++r) {
    FillReferenceRow(mask + static_cast<size_t>(r) * kCols, kCols, 0,
                     131072 + r + 1);
  }
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  BoolMaskScanPool pool;

  // Warmup both paths.
  ASSERT_TRUE(pool.Scan(mask, kRows, kCols, bounds));
  ASSERT_EQ(cudaMemcpyAsync(d_mask.get(), mask, bytes, cudaMemcpyHostToDevice,
                            stream),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpyAsync(d_bounds.get(), bounds, bounds_bytes,
                            cudaMemcpyHostToDevice, stream),
            cudaSuccess);
  ASSERT_EQ(LiteRtNvidiaLaunchFillBoolIntervals(
                d_mask.get(), static_cast<const int32_t*>(d_bounds.get()),
                kRows, kCols, stream),
            cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

  constexpr int kIters = 10;
  const auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < kIters; ++it) {
    ASSERT_EQ(cudaMemcpyAsync(d_mask.get(), mask, bytes, cudaMemcpyHostToDevice,
                              stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  }
  const auto t1 = std::chrono::steady_clock::now();
  for (int it = 0; it < kIters; ++it) {
    ASSERT_TRUE(pool.Scan(mask, kRows, kCols, bounds));
    ASSERT_EQ(cudaMemcpyAsync(d_bounds.get(), bounds, bounds_bytes,
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchFillBoolIntervals(
                  d_mask.get(), static_cast<const int32_t*>(d_bounds.get()),
                  kRows, kCols, stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  }
  const auto t2 = std::chrono::steady_clock::now();
  const double memcpy_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
  const double sparse_ms =
      std::chrono::duration<double, std::milli>(t2 - t1).count() / kIters;
  std::printf(
      "MASK_UPLOAD_BENCH 256MiB memcpy=%.3f ms sparse=%.3f ms speedup=%.2fx\n",
      memcpy_ms, sparse_ms, memcpy_ms / sparse_ms);
  cudaStreamDestroy(stream);
}

}  // namespace
