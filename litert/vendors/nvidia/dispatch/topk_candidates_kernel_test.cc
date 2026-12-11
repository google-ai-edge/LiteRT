// Copyright 2026 The ODML Authors. Licensed under the Apache License,
// Version 2.0.

#include "litert/vendors/nvidia/dispatch/topk_candidates_kernel.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "cuda_fp16.h"
#include <gtest/gtest.h>
#include "cuda_runtime_api.h"

namespace litert::nvidia {
namespace {

struct Candidate {
  int32_t id;
  float value;
  bool operator==(const Candidate& other) const {
    return id == other.id && value == other.value;
  }
};

// The k largest by logit then index: what the CPU sampler's selection
// gives whenever its k-th value is unique, and what the kernel gives always.
std::vector<Candidate> OrderedTopK(const std::vector<float>& values, int k) {
  std::vector<int32_t> order(values.size());
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + k, order.end(),
                    [&](int32_t a, int32_t b) {
                      if (values[a] != values[b]) return values[a] > values[b];
                      return a < b;
                    });
  std::vector<Candidate> out;
  for (int i = 0; i < k; ++i) out.push_back({order[i], values[order[i]]});
  return out;
}

// LiteRT-LM's TopKTokenIds for k <= 1024 (runtime/components/
// sampling_cpu_util.cc): a min-heap of the first k, a strictly greater value
// evicts the minimum, the survivors sorted by logit then index.
std::vector<Candidate> HeapTopK(const std::vector<float>& values, int k) {
  struct LogitIndex {
    float logit;
    int index;
  };
  auto min_heap_comp = [](const LogitIndex& l, const LogitIndex& r) {
    return l.logit > r.logit;
  };
  std::vector<LogitIndex> heap;
  for (int i = 0; i < k; ++i) heap.push_back({values[i], i});
  std::make_heap(heap.begin(), heap.end(), min_heap_comp);
  for (int i = k; i < static_cast<int>(values.size()); ++i) {
    if (values[i] > heap.front().logit) {
      std::pop_heap(heap.begin(), heap.end(), min_heap_comp);
      heap.back() = {values[i], i};
      std::push_heap(heap.begin(), heap.end(), min_heap_comp);
    }
  }
  std::sort(heap.begin(), heap.end(),
            [](const LogitIndex& a, const LogitIndex& b) {
              if (a.logit != b.logit) return a.logit > b.logit;
              return a.index < b.index;
            });
  std::vector<Candidate> out;
  for (const LogitIndex& entry : heap)
    out.push_back({entry.index, entry.logit});
  return out;
}

// Whether the k-th largest value is unique, so that any correct selection
// gives the same set.
bool CutoffIsUnique(const std::vector<float>& values, int k) {
  if (k >= static_cast<int>(values.size())) return true;
  std::vector<float> sorted(values);
  std::partial_sort(sorted.begin(), sorted.begin() + k + 1, sorted.end(),
                    std::greater<float>());
  return sorted[k - 1] != sorted[k];
}

struct GpuResult {
  std::vector<std::vector<Candidate>> rows;
  std::vector<int32_t> flags;
  cudaError_t status = cudaSuccess;
};

GpuResult RunGpu(const std::vector<float>& values, size_t rows, int k,
                 bool fp16 = false) {
  GpuResult result;
  const size_t count = values.size() / rows;
  std::vector<__half> half_values;
  if (fp16) {
    for (float value : values) half_values.push_back(__float2half_rn(value));
  }
  const size_t input_bytes =
      values.size() * (fp16 ? sizeof(__half) : sizeof(float));
  const void* input = fp16 ? static_cast<const void*>(half_values.data())
                           : static_cast<const void*>(values.data());
  void* device_values = nullptr;
  int32_t* device_ids = nullptr;
  float* device_out = nullptr;
  int32_t* device_flags = nullptr;
  const size_t slots = rows * static_cast<size_t>(std::max(k, 1));
  EXPECT_EQ(cudaMalloc(&device_values, input_bytes), cudaSuccess);
  EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_ids),
                       slots * sizeof(int32_t)),
            cudaSuccess);
  EXPECT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&device_out), slots * sizeof(float)),
      cudaSuccess);
  EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_flags),
                       rows * sizeof(int32_t)),
            cudaSuccess);
  EXPECT_EQ(
      cudaMemcpy(device_values, input, input_bytes, cudaMemcpyHostToDevice),
      cudaSuccess);
  result.status =
      fp16 ? LiteRtNvidiaLaunchF16TopKCandidateRows(
                 static_cast<const uint16_t*>(device_values), rows, count, k,
                 device_ids, device_out, device_flags, nullptr)
           : LiteRtNvidiaLaunchF32TopKCandidateRows(
                 static_cast<const float*>(device_values), rows, count, k,
                 device_ids, device_out, device_flags, nullptr);
  if (result.status == cudaSuccess) {
    result.status = cudaDeviceSynchronize();
  }
  if (result.status == cudaSuccess) {
    std::vector<int32_t> ids(slots);
    std::vector<float> out(slots);
    result.flags.resize(rows);
    EXPECT_EQ(cudaMemcpy(ids.data(), device_ids, slots * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(out.data(), device_out, slots * sizeof(float),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(result.flags.data(), device_flags,
                         rows * sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    for (size_t row = 0; row < rows; ++row) {
      std::vector<Candidate> candidates;
      for (int i = 0; i < k; ++i) {
        candidates.push_back({ids[row * k + i], out[row * k + i]});
      }
      result.rows.push_back(std::move(candidates));
    }
  } else {
    cudaGetLastError();
  }
  cudaFree(device_values);
  cudaFree(device_ids);
  cudaFree(device_out);
  cudaFree(device_flags);
  return result;
}

std::vector<float> RandomLogits(size_t n, std::mt19937& gen) {
  std::normal_distribution<float> dist(0.0f, 4.0f);
  std::vector<float> values(n);
  for (float& value : values) value = dist(gen);
  return values;
}

std::vector<float> RowOf(const std::vector<float>& values, size_t rows,
                         size_t row) {
  const size_t count = values.size() / rows;
  return std::vector<float>(values.begin() + row * count,
                            values.begin() + (row + 1) * count);
}

TEST(TopKCandidatesKernelTest, MatchesTheCpuSelectionOnRandomLogits) {
  constexpr size_t kVocab = 262144;
  constexpr size_t kRows = 3;
  std::mt19937 gen(20261027);
  int unique_cutoffs = 0;
  for (int k : {1, 7, 64, 1024}) {
    const std::vector<float> values = RandomLogits(kRows * kVocab, gen);
    const GpuResult gpu = RunGpu(values, kRows, k);
    ASSERT_EQ(gpu.status, cudaSuccess) << "k=" << k;
    for (size_t row = 0; row < kRows; ++row) {
      const std::vector<float> row_values = RowOf(values, kRows, row);
      EXPECT_EQ(gpu.flags[row], 0);
      EXPECT_EQ(gpu.rows[row], OrderedTopK(row_values, k)) << "k=" << k;
      if (CutoffIsUnique(row_values, k)) {
        ++unique_cutoffs;
        EXPECT_EQ(gpu.rows[row], HeapTopK(row_values, k)) << "k=" << k;
      }
    }
  }
  // Float32 draws from a normal distribution tie almost never.
  EXPECT_GE(unique_cutoffs, 10);
}

TEST(TopKCandidatesKernelTest, Fp16LogitsAreWidenedExactlyAndTieByIndex) {
  constexpr size_t kVocab = 262144;
  std::mt19937 gen(27);
  std::vector<float> values = RandomLogits(kVocab, gen);
  // What the kernel reads: the float16 values, widened.
  for (float& value : values) value = __half2float(__float2half_rn(value));
  for (int k : {1, 64, 1024}) {
    const GpuResult gpu = RunGpu(values, 1, k, /*fp16=*/true);
    ASSERT_EQ(gpu.status, cudaSuccess);
    EXPECT_EQ(gpu.flags[0], 0);
    EXPECT_EQ(gpu.rows[0], OrderedTopK(values, k)) << "k=" << k;
    if (CutoffIsUnique(values, k)) {
      EXPECT_EQ(gpu.rows[0], HeapTopK(values, k)) << "k=" << k;
    }
  }
}

TEST(TopKCandidatesKernelTest, TiesAtTheCutoffTakeTheLowestIndices) {
  constexpr size_t kVocab = 70000;
  std::vector<float> values(kVocab, 1.0f);
  // Five values above the cutoff, then a cutoff value shared by many.
  const std::vector<int32_t> maxima = {65000, 30, 4000, 12345, 69999};
  for (size_t i = 0; i < maxima.size(); ++i) {
    values[maxima[i]] = 10.0f - static_cast<float>(i);
  }
  const GpuResult gpu = RunGpu(values, 1, 8);
  ASSERT_EQ(gpu.status, cudaSuccess);
  const std::vector<Candidate> expected = {
      {65000, 10.0f}, {30, 9.0f}, {4000, 8.0f}, {12345, 7.0f},
      {69999, 6.0f},  {0, 1.0f},  {1, 1.0f},    {2, 1.0f}};
  EXPECT_EQ(gpu.rows[0], expected);
  EXPECT_EQ(gpu.rows[0], OrderedTopK(values, 8));
}

TEST(TopKCandidatesKernelTest, AllEqualLogitsGiveTheFirstK) {
  std::vector<float> values(5000, 0.25f);
  const GpuResult gpu = RunGpu(values, 2, 4);
  ASSERT_EQ(gpu.status, cudaSuccess);
  for (size_t row = 0; row < 2; ++row) {
    const std::vector<Candidate> expected = {
        {0, 0.25f}, {1, 0.25f}, {2, 0.25f}, {3, 0.25f}};
    EXPECT_EQ(gpu.rows[row], expected);
  }
}

TEST(TopKCandidatesKernelTest, MaskedRowsKeepNegativeInfinityByIndex) {
  constexpr size_t kVocab = 9000;
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> values(kVocab, -inf);
  values[8000] = 2.0f;
  values[100] = 3.0f;
  values[5] = 1.0f;
  const GpuResult gpu = RunGpu(values, 1, 6);
  ASSERT_EQ(gpu.status, cudaSuccess);
  EXPECT_EQ(gpu.flags[0], 0);
  const std::vector<Candidate> expected = {
      {100, 3.0f}, {8000, 2.0f}, {5, 1.0f}, {0, -inf}, {1, -inf}, {2, -inf}};
  EXPECT_EQ(gpu.rows[0], expected);
  EXPECT_EQ(gpu.rows[0], OrderedTopK(values, 6));
}

TEST(TopKCandidatesKernelTest, SignedZerosAreOneValue) {
  std::vector<float> values(3000, -1.0f);
  values[7] = -0.0f;
  values[3] = 0.0f;
  values[11] = -0.0f;
  values[2000] = 0.0f;
  const GpuResult gpu = RunGpu(values, 1, 4);
  ASSERT_EQ(gpu.status, cudaSuccess);
  const std::vector<int32_t> ids = {gpu.rows[0][0].id, gpu.rows[0][1].id,
                                    gpu.rows[0][2].id, gpu.rows[0][3].id};
  EXPECT_EQ(ids, (std::vector<int32_t>{3, 7, 11, 2000}));
  for (const Candidate& candidate : gpu.rows[0]) {
    EXPECT_EQ(candidate.value, 0.0f);
  }
}

TEST(TopKCandidatesKernelTest, NaNFlagsTheRow) {
  std::mt19937 gen(3);
  std::vector<float> values = RandomLogits(2 * 20000, gen);
  values[20000 + 777] = std::numeric_limits<float>::quiet_NaN();
  const GpuResult gpu = RunGpu(values, 2, 16);
  ASSERT_EQ(gpu.status, cudaSuccess);
  EXPECT_EQ(gpu.flags[0], 0);
  EXPECT_EQ(gpu.flags[1], kLiteRtNvidiaTopKCandidatesNaN);
  EXPECT_EQ(gpu.rows[0], OrderedTopK(RowOf(values, 2, 0), 16));
}

TEST(TopKCandidatesKernelTest, KEqualsCountAndKOne) {
  std::mt19937 gen(5);
  const std::vector<float> values = RandomLogits(8, gen);
  const GpuResult all = RunGpu(values, 1, 8);
  ASSERT_EQ(all.status, cudaSuccess);
  EXPECT_EQ(all.rows[0], OrderedTopK(values, 8));
  const GpuResult one = RunGpu(values, 1, 1);
  ASSERT_EQ(one.status, cudaSuccess);
  EXPECT_EQ(one.rows[0], OrderedTopK(values, 1));
  EXPECT_EQ(one.rows[0], HeapTopK(values, 1));
}

TEST(TopKCandidatesKernelTest, RejectsBadArguments) {
  const std::vector<float> values(64, 1.0f);
  EXPECT_EQ(RunGpu(values, 1, 0).status, cudaErrorInvalidValue);
  EXPECT_EQ(RunGpu(values, 1, LiteRtNvidiaTopKCandidatesMaxK() + 1).status,
            cudaErrorInvalidValue);
  EXPECT_EQ(RunGpu(values, 1, 65).status, cudaErrorInvalidValue);
  EXPECT_EQ(RunGpu(values, 1, 64).status, cudaSuccess);
  EXPECT_EQ(LiteRtNvidiaTopKCandidatesMaxK(), 1024);
}

struct RawGpuResult {
  std::vector<int32_t> ids;
  std::vector<float> values;
  std::vector<int32_t> flags;
  cudaError_t status = cudaSuccess;
};

RawGpuResult RunGpuRaw(const std::vector<float>& values, size_t rows, int k,
                       bool fp16, bool tiled) {
  RawGpuResult result;
  const size_t count = values.size() / rows;
  std::vector<__half> half_values;
  if (fp16) {
    half_values.reserve(values.size());
    for (float value : values) half_values.push_back(__float2half_rn(value));
  }
  const size_t input_bytes =
      values.size() * (fp16 ? sizeof(__half) : sizeof(float));
  const void* input = fp16 ? static_cast<const void*>(half_values.data())
                           : static_cast<const void*>(values.data());
  void* device_values = nullptr;
  int32_t* device_ids = nullptr;
  float* device_out = nullptr;
  int32_t* device_flags = nullptr;
  void* workspace = nullptr;
  const size_t slots = rows * static_cast<size_t>(std::max(k, 1));
  const size_t ws_bytes =
      tiled ? LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(rows, count, k) : 0;
  EXPECT_EQ(cudaMalloc(&device_values, input_bytes), cudaSuccess);
  EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_ids),
                       slots * sizeof(int32_t)),
            cudaSuccess);
  EXPECT_EQ(
      cudaMalloc(reinterpret_cast<void**>(&device_out), slots * sizeof(float)),
      cudaSuccess);
  EXPECT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_flags),
                       rows * sizeof(int32_t)),
            cudaSuccess);
  if (tiled && ws_bytes > 0) {
    EXPECT_EQ(cudaMalloc(&workspace, ws_bytes), cudaSuccess);
  }
  EXPECT_EQ(
      cudaMemcpy(device_values, input, input_bytes, cudaMemcpyHostToDevice),
      cudaSuccess);
  if (tiled) {
    result.status = fp16 ? LiteRtNvidiaLaunchF16TopKCandidateRowsTiled(
                               static_cast<const uint16_t*>(device_values),
                               rows, count, k, device_ids, device_out,
                               device_flags, workspace, ws_bytes, nullptr)
                         : LiteRtNvidiaLaunchF32TopKCandidateRowsTiled(
                               static_cast<const float*>(device_values), rows,
                               count, k, device_ids, device_out, device_flags,
                               workspace, ws_bytes, nullptr);
  } else {
    result.status =
        fp16 ? LiteRtNvidiaLaunchF16TopKCandidateRows(
                   static_cast<const uint16_t*>(device_values), rows, count, k,
                   device_ids, device_out, device_flags, nullptr)
             : LiteRtNvidiaLaunchF32TopKCandidateRows(
                   static_cast<const float*>(device_values), rows, count, k,
                   device_ids, device_out, device_flags, nullptr);
  }
  if (result.status == cudaSuccess) {
    result.status = cudaDeviceSynchronize();
  }
  if (result.status == cudaSuccess) {
    result.ids.resize(slots);
    result.values.resize(slots);
    result.flags.resize(rows);
    EXPECT_EQ(cudaMemcpy(result.ids.data(), device_ids, slots * sizeof(int32_t),
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(result.values.data(), device_out,
                         slots * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(cudaMemcpy(result.flags.data(), device_flags,
                         rows * sizeof(int32_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
  } else {
    cudaGetLastError();
  }
  if (workspace != nullptr) cudaFree(workspace);
  cudaFree(device_values);
  cudaFree(device_ids);
  cudaFree(device_out);
  cudaFree(device_flags);
  return result;
}

void ExpectTiledMatchesSingleBlock(const std::vector<float>& values,
                                   size_t rows, int k, bool fp16,
                                   bool has_nan_row = false) {
  const RawGpuResult ref = RunGpuRaw(values, rows, k, fp16, /*tiled=*/false);
  const RawGpuResult got = RunGpuRaw(values, rows, k, fp16, /*tiled=*/true);
  ASSERT_EQ(ref.status, cudaSuccess);
  ASSERT_EQ(got.status, cudaSuccess);
  ASSERT_EQ(ref.flags.size(), rows);
  ASSERT_EQ(got.flags.size(), rows);
  EXPECT_EQ(
      std::memcmp(ref.flags.data(), got.flags.data(), rows * sizeof(int32_t)),
      0)
      << "flags mismatch rows=" << rows << " count=" << (values.size() / rows)
      << " k=" << k << " fp16=" << fp16;
  for (size_t row = 0; row < rows; ++row) {
    if (has_nan_row && (ref.flags[row] & kLiteRtNvidiaTopKCandidatesNaN) != 0) {
      continue;
    }
    const size_t base = row * static_cast<size_t>(k);
    EXPECT_EQ(std::memcmp(ref.ids.data() + base, got.ids.data() + base,
                          static_cast<size_t>(k) * sizeof(int32_t)),
              0)
        << "ids mismatch row=" << row << " rows=" << rows
        << " count=" << (values.size() / rows) << " k=" << k
        << " fp16=" << fp16;
    EXPECT_EQ(std::memcmp(ref.values.data() + base, got.values.data() + base,
                          static_cast<size_t>(k) * sizeof(float)),
              0)
        << "values mismatch row=" << row << " rows=" << rows
        << " count=" << (values.size() / rows) << " k=" << k
        << " fp16=" << fp16;
  }
}

TEST(TopKCandidatesKernelTest, TiledMatchesTheSingleBlockKernel) {
  std::mt19937 gen(20261211);

  // Random rows across all required shapes, counts, k values, and both dtypes.
  for (bool fp16 : {false, true}) {
    for (size_t count : {size_t{1}, size_t{100}, size_t{4095}, size_t{4097},
                         size_t{262144}, size_t{262145}}) {
      for (size_t rows : {size_t{1}, size_t{5}, size_t{8}}) {
        const std::vector<float> values = RandomLogits(rows * count, gen);
        for (int k : {1, 40, 64, 100, 256, 1024}) {
          if (static_cast<size_t>(k) > count) continue;
          ExpectTiledMatchesSingleBlock(values, rows, k, fp16);
        }
      }
    }
  }

  // k == count (small and large).
  for (size_t count : {size_t{8}, size_t{1024}}) {
    const std::vector<float> values = RandomLogits(count, gen);
    ExpectTiledMatchesSingleBlock(values, 1, static_cast<int>(count),
                                  /*fp16=*/false);
    ExpectTiledMatchesSingleBlock(values, 1, static_cast<int>(count),
                                  /*fp16=*/true);
  }

  // Ties at the cutoff across tile boundaries.
  for (size_t count : {size_t{70000}, size_t{262144}}) {
    std::vector<float> values(count, 1.0f);
    const std::vector<int32_t> maxima = {65000, 30, 4000, 12345, 69999};
    for (size_t i = 0; i < maxima.size(); ++i) {
      values[maxima[i]] = 10.0f - static_cast<float>(i);
    }
    ExpectTiledMatchesSingleBlock(values, 1, 8, /*fp16=*/false);
    ExpectTiledMatchesSingleBlock(values, 1, 64, /*fp16=*/false);
    ExpectTiledMatchesSingleBlock(values, 1, 64, /*fp16=*/true);
    ExpectTiledMatchesSingleBlock(values, 1, 100, /*fp16=*/false);
  }

  // All equal logits.
  for (size_t count : {size_t{5000}, size_t{262144}}) {
    const std::vector<float> values(2 * count, 0.25f);
    ExpectTiledMatchesSingleBlock(values, 2, 4, /*fp16=*/false);
    ExpectTiledMatchesSingleBlock(values, 2, 64, /*fp16=*/true);
  }

  // Masked rows of negative infinity.
  {
    constexpr size_t kVocab = 9000;
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> values(kVocab, -inf);
    values[8000] = 2.0f;
    values[100] = 3.0f;
    values[5] = 1.0f;
    ExpectTiledMatchesSingleBlock(values, 1, 6, /*fp16=*/false);
    ExpectTiledMatchesSingleBlock(values, 1, 64, /*fp16=*/false);
    ExpectTiledMatchesSingleBlock(values, 1, 64, /*fp16=*/true);
  }

  // Signed zeros across tiles.
  {
    std::vector<float> values(9000, -1.0f);
    values[7] = -0.0f;
    values[3] = 0.0f;
    values[4100] = -0.0f;
    values[8500] = 0.0f;
    ExpectTiledMatchesSingleBlock(values, 1, 4, /*fp16=*/false);
    ExpectTiledMatchesSingleBlock(values, 1, 4, /*fp16=*/true);
  }

  // NaN in one row of a multi-row batch: flags match, non-NaN rows match.
  {
    std::vector<float> values = RandomLogits(5 * 20000, gen);
    values[1 * 20000 + 777] = std::numeric_limits<float>::quiet_NaN();
    values[3 * 20000 + 19999] = std::numeric_limits<float>::quiet_NaN();
    ExpectTiledMatchesSingleBlock(values, 5, 64, /*fp16=*/false,
                                  /*has_nan_row=*/true);
    ExpectTiledMatchesSingleBlock(values, 5, 64, /*fp16=*/true,
                                  /*has_nan_row=*/true);
  }

  // Tiled workspace & argument validation.
  EXPECT_EQ(LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(0, 262144, 64), 0u);
  EXPECT_EQ(LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(1, 64, 65), 0u);
  EXPECT_EQ(LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(
                1, 262144, LiteRtNvidiaTopKCandidatesMaxK() + 1),
            0u);
  const size_t ws_req =
      LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(1, 262144, 64);
  EXPECT_GT(ws_req, 0u);
  void* dummy = nullptr;
  ASSERT_EQ(cudaMalloc(&dummy, 256), cudaSuccess);
  EXPECT_EQ(LiteRtNvidiaLaunchF32TopKCandidateRowsTiled(
                static_cast<const float*>(dummy), 1, 262144, 64,
                static_cast<int32_t*>(dummy), static_cast<float*>(dummy),
                static_cast<int32_t*>(dummy), nullptr, ws_req, nullptr),
            cudaErrorInvalidValue);
  EXPECT_EQ(LiteRtNvidiaLaunchF32TopKCandidateRowsTiled(
                static_cast<const float*>(dummy), 1, 262144, 64,
                static_cast<int32_t*>(dummy), static_cast<float*>(dummy),
                static_cast<int32_t*>(dummy), dummy, ws_req - 1, nullptr),
            cudaErrorInvalidValue);
  cudaFree(dummy);
}

TEST(TopKCandidatesKernelTest, ReportsLaunchTime) {
  constexpr size_t kVocab = 262144;
  constexpr int kK = 64;
  constexpr int kWarmup = 20;
  constexpr int kIters = 200;
  std::mt19937 gen(20261211);

  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);

  for (bool fp16 : {false, true}) {
    for (size_t rows : {size_t{1}, size_t{5}}) {
      const std::vector<float> values = RandomLogits(rows * kVocab, gen);
      std::vector<__half> half_values;
      if (fp16) {
        half_values.reserve(values.size());
        for (float value : values)
          half_values.push_back(__float2half_rn(value));
      }
      const size_t input_bytes =
          values.size() * (fp16 ? sizeof(__half) : sizeof(float));
      const void* host_input =
          fp16 ? static_cast<const void*>(half_values.data())
               : static_cast<const void*>(values.data());
      const size_t slots = rows * static_cast<size_t>(kK);
      const size_t ws_bytes =
          LiteRtNvidiaTopKCandidatesTiledWorkspaceBytes(rows, kVocab, kK);
      ASSERT_GT(ws_bytes, 0u);

      void* device_values = nullptr;
      int32_t* device_ids = nullptr;
      float* device_out = nullptr;
      int32_t* device_flags = nullptr;
      void* workspace = nullptr;
      ASSERT_EQ(cudaMalloc(&device_values, input_bytes), cudaSuccess);
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_ids),
                           slots * sizeof(int32_t)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_out),
                           slots * sizeof(float)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(reinterpret_cast<void**>(&device_flags),
                           rows * sizeof(int32_t)),
                cudaSuccess);
      ASSERT_EQ(cudaMalloc(&workspace, ws_bytes), cudaSuccess);
      ASSERT_EQ(cudaMemcpy(device_values, host_input, input_bytes,
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      auto measure = [&](auto fn, double* us_out) {
        for (int i = 0; i < kWarmup; ++i) {
          ASSERT_EQ(fn(), cudaSuccess);
        }
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
        for (int i = 0; i < kIters; ++i) {
          ASSERT_EQ(fn(), cudaSuccess);
        }
        ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float elapsed_ms = 0.0f;
        ASSERT_EQ(cudaEventElapsedTime(&elapsed_ms, start, stop), cudaSuccess);
        *us_out = static_cast<double>(elapsed_ms) * 1000.0 / kIters;
      };

      double single_us = 0.0;
      double tiled_us = 0.0;
      measure(
          [&]() -> cudaError_t {
            return fp16 ? LiteRtNvidiaLaunchF16TopKCandidateRows(
                              static_cast<const uint16_t*>(device_values), rows,
                              kVocab, kK, device_ids, device_out, device_flags,
                              stream)
                        : LiteRtNvidiaLaunchF32TopKCandidateRows(
                              static_cast<const float*>(device_values), rows,
                              kVocab, kK, device_ids, device_out, device_flags,
                              stream);
          },
          &single_us);
      ASSERT_FALSE(HasFatalFailure());
      measure(
          [&]() -> cudaError_t {
            return fp16 ? LiteRtNvidiaLaunchF16TopKCandidateRowsTiled(
                              static_cast<const uint16_t*>(device_values), rows,
                              kVocab, kK, device_ids, device_out, device_flags,
                              workspace, ws_bytes, stream)
                        : LiteRtNvidiaLaunchF32TopKCandidateRowsTiled(
                              static_cast<const float*>(device_values), rows,
                              kVocab, kK, device_ids, device_out, device_flags,
                              workspace, ws_bytes, stream);
          },
          &tiled_us);
      ASSERT_FALSE(HasFatalFailure());

      std::printf(
          "TopKCandidatesKernel dtype=%s rows=%zu count=%zu k=%d: "
          "single_block=%.2f us/launch, tiled=%.2f us/launch (%.2fx, "
          "workspace=%zu B, %d iters)\n",
          fp16 ? "fp16" : "fp32", rows, kVocab, kK, single_us, tiled_us,
          tiled_us > 0.0 ? single_us / tiled_us : 0.0, ws_bytes, kIters);
      std::fflush(stdout);

      cudaFree(workspace);
      cudaFree(device_values);
      cudaFree(device_ids);
      cudaFree(device_out);
      cudaFree(device_flags);
    }
  }

  cudaEventDestroy(stop);
  cudaEventDestroy(start);
  cudaStreamDestroy(stream);
}

}  // namespace
}  // namespace litert::nvidia
