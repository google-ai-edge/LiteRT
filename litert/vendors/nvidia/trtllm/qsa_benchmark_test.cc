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

// Timing of the QSA kernels (qsa_indexer.h, qsa_sparse_attention.h) at the
// shapes of a 27B Qwen 4 layer, against the bytes each launch must read, and
// of the dense decode attention over the same cache (not a correctness
// test). Prints microseconds per call, stream-launched and in a CUDA graph.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/decode_attention.h"
#include "litert/vendors/nvidia/trtllm/qsa_indexer.h"
#include "litert/vendors/nvidia/trtllm/qsa_sparse_attention.h"

namespace {

struct CudaDeleter {
  void operator()(void* p) const { cudaFree(p); }
};
using Device = std::unique_ptr<void, CudaDeleter>;

Device Allocate(size_t bytes) {
  void* p = nullptr;
  if (cudaMalloc(&p, std::max<size_t>(bytes, 4)) != cudaSuccess) {
    return nullptr;
  }
  cudaMemset(p, 0, std::max<size_t>(bytes, 4));
  return Device(p);
}

template <typename T>
Device Upload(const std::vector<T>& values) {
  Device device = Allocate(values.size() * sizeof(T));
  cudaMemcpy(device.get(), values.data(), values.size() * sizeof(T),
             cudaMemcpyHostToDevice);
  return device;
}

// Random FP16 bits in [-1, 1).
std::vector<uint16_t> RandomHalves(size_t count, uint32_t seed) {
  std::vector<uint16_t> bits(count);
  uint32_t x = seed;
  for (auto& b : bits) {
    x = x * 1664525u + 1013904223u;
    // sign | exponent 13..14 | mantissa: magnitudes in [2^-2, 1).
    b = static_cast<uint16_t>(((x >> 16) & 0x8000u) |
                              (0x3400u + ((x >> 8) & 0x7FFu)));
  }
  return bits;
}

std::vector<float> RandomFloats(size_t count, uint32_t seed) {
  std::vector<float> values(count);
  uint32_t x = seed;
  for (auto& v : values) {
    x = x * 1664525u + 1013904223u;
    v = static_cast<float>(x >> 8) / 8388608.0f - 1.0f;
  }
  return values;
}

// Microseconds per call: stream launches, and the same calls in a CUDA
// graph (as TensorRT-RTX runs an engine).
struct Timing {
  float stream_us;
  float graph_us;
};

Timing Time(const std::function<cudaError_t(cudaStream_t)>& launch) {
  cudaStream_t stream = nullptr;
  EXPECT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (int i = 0; i < 20; ++i) EXPECT_EQ(launch(stream), cudaSuccess);
  EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  constexpr int kIters = 200;
  cudaEventRecord(start, stream);
  for (int i = 0; i < kIters; ++i) launch(stream);
  cudaEventRecord(stop, stream);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  constexpr int kGraphCalls = 20;
  cudaGraph_t graph = nullptr;
  EXPECT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  for (int i = 0; i < kGraphCalls; ++i) launch(stream);
  EXPECT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  EXPECT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  for (int i = 0; i < 3; ++i) cudaGraphLaunch(exec, stream);
  cudaStreamSynchronize(stream);
  constexpr int kGraphIters = 10;
  cudaEventRecord(start, stream);
  for (int i = 0; i < kGraphIters; ++i) cudaGraphLaunch(exec, stream);
  cudaEventRecord(stop, stream);
  cudaEventSynchronize(stop);
  float graph_ms = 0.0f;
  cudaEventElapsedTime(&graph_ms, start, stop);
  EXPECT_EQ(cudaGetLastError(), cudaSuccess);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaStreamDestroy(stream);
  return {ms * 1000.0f / kIters,
          graph_ms * 1000.0f / (kGraphIters * kGraphCalls)};
}

// The 27B's layer: 24 query heads on 4 KV heads of 256; an indexer of 8
// heads of 128 with 64 rotary dims and 512 blocks of 4 per row.
constexpr int kQueryHeads = 24;
constexpr int kKvHeads = 4;
constexpr int kDepth = 256;
constexpr int kIndexHeads = 8;
constexpr int kIndexDim = 128;
constexpr int kRotary = 64;
constexpr int kTopk = 512;

// A causal mask [rows, len] whose rows end at len - rows + r.
std::vector<uint8_t> CausalMask(int rows, int len) {
  std::vector<uint8_t> mask(static_cast<size_t>(rows) * len, 0);
  const int first = len - rows - 3;
  for (int r = 0; r < rows; ++r) {
    std::fill(mask.begin() + static_cast<size_t>(r) * len,
              mask.begin() + static_cast<size_t>(r) * len + first + r + 1, 1);
  }
  return mask;
}

void TimeIndexer(int context, int rows) {
  LiteRtNvidiaQsaIndexerParams p = {};
  p.rows = rows;
  p.index_heads = kIndexHeads;
  p.index_dim = kIndexDim;
  p.rotary_dim = kRotary;
  p.max_blocks = context / 4;
  p.block_topk = kTopk;
  p.mask_len = context;
  p.q_type = kLiteRtNvidiaQsaBFloat16;
  p.state_type = kLiteRtNvidiaQsaFloat32;
  p.mask_type = kLiteRtNvidiaQsaMaskBool;
  p.rms_norm_eps = 1e-6f;
  p.scale = 0.0884f;
  ASSERT_TRUE(LiteRtNvidiaQsaIndexerSupports(&p));
  auto q = Upload(
      RandomHalves(static_cast<size_t>(rows) * kIndexHeads * kIndexDim, 1));
  auto k_new = Upload(RandomHalves(static_cast<size_t>(rows) * kIndexDim, 2));
  auto ring = Upload(RandomFloats(4 * kIndexDim, 3));
  auto pool =
      Upload(RandomFloats(static_cast<size_t>(p.max_blocks) * kIndexDim, 4));
  auto norm = Upload(std::vector<float>(kIndexDim, 1.0f));
  auto cos =
      Upload(RandomFloats(static_cast<size_t>(p.max_blocks) * kRotary, 5));
  auto sin =
      Upload(RandomFloats(static_cast<size_t>(p.max_blocks) * kRotary, 6));
  auto start = Upload(std::vector<int32_t>{context - rows - 3});
  auto mask = Upload(CausalMask(rows, context));
  auto topk = Allocate(static_cast<size_t>(rows) * kTopk * 4);
  auto work = Allocate(LiteRtNvidiaQsaIndexerWorkspaceBytes(&p));
  const Timing t = Time([&](cudaStream_t s) {
    return LiteRtNvidiaLaunchQsaIndexerUpdate(
        &p, q.get(), k_new.get(), ring.get(), pool.get(),
        static_cast<const float*>(norm.get()),
        static_cast<const float*>(cos.get()),
        static_cast<const float*>(sin.get()),
        static_cast<const int32_t*>(start.get()), mask.get(),
        static_cast<int32_t*>(topk.get()), work.get(), s);
  });
  // Must read: the pool once, the rows' mask rows (and write the scores).
  const double bytes = static_cast<double>(context) / 4 * kIndexDim * 4 +
                       static_cast<double>(rows) * context;
  std::printf(
      "QSA indexer      ctx=%6d rows=%4d  stream %8.2f us  graph %8.2f us  "
      "pool+mask %6.1f MB -> %6.0f GB/s\n",
      context, rows, t.stream_us, t.graph_us, bytes / 1e6,
      bytes / (t.graph_us * 1e3));
}

void TimeIndexerWithMaskRows(int context, int rows, int32_t q_type) {
  LiteRtNvidiaQsaIndexerParams p = {};
  p.rows = rows;
  p.index_heads = kIndexHeads;
  p.index_dim = kIndexDim;
  p.rotary_dim = kRotary;
  p.max_blocks = context / 4;
  p.block_topk = kTopk;
  p.mask_len = context;
  p.q_type = q_type;
  p.state_type = kLiteRtNvidiaQsaFloat16;
  p.mask_type = kLiteRtNvidiaQsaMaskBool;
  p.rms_norm_eps = 1e-6f;
  p.scale = 0.0884f;
  ASSERT_TRUE(LiteRtNvidiaQsaIndexerSupports(&p));
  auto q = Upload(
      RandomHalves(static_cast<size_t>(rows) * kIndexHeads * kIndexDim, 1));
  auto k_new = Upload(RandomHalves(static_cast<size_t>(rows) * kIndexDim, 2));
  auto ring = Upload(RandomHalves(4 * kIndexDim, 3));
  auto pool =
      Upload(RandomHalves(static_cast<size_t>(p.max_blocks) * kIndexDim, 4));
  auto norm = Upload(std::vector<float>(kIndexDim, 1.0f));
  auto cos =
      Upload(RandomFloats(static_cast<size_t>(p.max_blocks) * kRotary, 5));
  auto sin =
      Upload(RandomFloats(static_cast<size_t>(p.max_blocks) * kRotary, 6));
  auto start = Upload(std::vector<int32_t>{context - rows - 3});
  auto mask = Upload(CausalMask(rows, context));
  auto mask_rows = Allocate(static_cast<size_t>(rows) * 4 * sizeof(int32_t));
  ASSERT_EQ(LiteRtNvidiaLaunchQsaMaskRows(
                rows, context, kLiteRtNvidiaQsaMaskBool, mask.get(),
                static_cast<int32_t*>(mask_rows.get()), nullptr),
            cudaSuccess);
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  auto topk = Allocate(static_cast<size_t>(rows) * kTopk * 4);
  auto work = Allocate(LiteRtNvidiaQsaIndexerWorkspaceBytes(&p));
  const Timing t = Time([&](cudaStream_t s) {
    return LiteRtNvidiaLaunchQsaIndexerUpdateWithMaskRows(
        &p, q.get(), k_new.get(), ring.get(), pool.get(),
        static_cast<const float*>(norm.get()),
        static_cast<const float*>(cos.get()),
        static_cast<const float*>(sin.get()),
        static_cast<const int32_t*>(start.get()), mask.get(),
        static_cast<const int32_t*>(mask_rows.get()),
        static_cast<int32_t*>(topk.get()), work.get(), s);
  });
  const double bytes = static_cast<double>(context) / 4 * kIndexDim * 2 +
                       static_cast<double>(rows) * p.max_blocks * sizeof(float);
  const char* q_tag = q_type == kLiteRtNvidiaQsaFloat16 ? "fp16" : "bf16";
  std::printf(
      "QSA indexer (fp16 pool+mr, %s) ctx=%6d rows=%4d  stream %8.2f us  "
      "graph %8.2f us  pool+scores %6.1f MB -> %6.0f GB/s\n",
      q_tag, context, rows, t.stream_us, t.graph_us, bytes / 1e6,
      bytes / (t.graph_us * 1e3));
}

void TimeSparseAttention(int context, int rows, bool low_overlap = false) {
  LiteRtNvidiaQsaAttentionParams p = {};
  p.rows = rows;
  p.q_heads = kQueryHeads;
  p.kv_heads = kKvHeads;
  p.head_dim = kDepth;
  p.cache_len = context;
  p.block_topk = kTopk;
  p.q_type = kLiteRtNvidiaQsaBFloat16;
  p.cache_type = kLiteRtNvidiaQsaFloat16;
  p.value_columns = 0;
  p.mask_type = kLiteRtNvidiaQsaMaskBool;
  p.scale = 0.0625f;
  ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p));
  const size_t cache = static_cast<size_t>(kKvHeads) * context * kDepth;
  auto q =
      Upload(RandomHalves(static_cast<size_t>(kQueryHeads) * rows * kDepth, 1));
  auto k = Upload(RandomHalves(cache, 2));
  auto v = Upload(RandomHalves(cache, 3));
  // Each row selects 512 distinct complete blocks spread over the context;
  // when low_overlap is true, adjacent rows shift their selections to exercise
  // disjoint tile unions.
  std::vector<int32_t> topk(static_cast<size_t>(rows) * kTopk);
  const int complete = (context - rows - 3) / 4;
  for (int r = 0; r < rows; ++r) {
    const int shift = low_overlap ? (r * 37) : 0;
    for (int i = 0; i < kTopk; ++i) {
      topk[static_cast<size_t>(r) * kTopk + i] = static_cast<int32_t>(
          ((static_cast<int64_t>(i) * complete) / kTopk + shift) % complete);
    }
  }
  auto topk_d = Upload(topk);
  auto mask = Upload(CausalMask(rows, context));
  auto out = Allocate(static_cast<size_t>(rows) * kQueryHeads * kDepth * 2);
  auto work = Allocate(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p));
  const Timing t = Time([&](cudaStream_t s) {
    return LiteRtNvidiaLaunchQsaAttention(
        &p, q.get(), k.get(), v.get(),
        static_cast<const int32_t*>(topk_d.get()), mask.get(), nullptr,
        out.get(), work.get(), s);
  });
  // Must read: the selected keys and values of every row once (a key read by
  // several rows counts once per row: the upper bound), and the mask rows.
  const double kv =
      static_cast<double>(rows) * (kTopk + 1) * 4 * kDepth * 2 * 2 * kKvHeads;
  const double bytes = kv + static_cast<double>(rows) * context;
  std::printf(
      "%s ctx=%6d rows=%4d  stream %8.2f us  graph %8.2f us  "
      "kv+mask %7.1f MB -> %6.0f GB/s\n",
      low_overlap ? "QSA attention (low-ovl)" : "QSA attention   ", context,
      rows, t.stream_us, t.graph_us, bytes / 1e6, bytes / (t.graph_us * 1e3));
}

// The dense decode attention over the whole cache, as the 27B's attention
// would run without QSA: one launch over the 4 KV heads with the 6 query
// heads of each as rows.
void TimeDenseAttention(int context) {
  const int rows = kQueryHeads / kKvHeads;
  const size_t cache = static_cast<size_t>(kKvHeads) * context * kDepth;
  auto q = Upload(RandomHalves(static_cast<size_t>(kQueryHeads) * kDepth, 1));
  auto k = Upload(RandomHalves(cache, 2));
  auto v = Upload(RandomHalves(cache, 3));
  auto mask = Upload(CausalMask(1, context));
  auto out = Allocate(static_cast<size_t>(kQueryHeads) * kDepth * 2);
  auto work = Allocate(LiteRtNvidiaDecodeAttentionWorkspaceBytes(
      kKvHeads, rows, context, kDepth));
  const Timing t = Time([&](cudaStream_t s) {
    return LiteRtNvidiaLaunchDecodeAttention(
        q.get(), true, k.get(), v.get(), static_cast<const bool*>(mask.get()),
        1, kKvHeads, rows, context, kDepth, -1.0e9f, out.get(), work.get(), s);
  });
  const double bytes = static_cast<double>(cache) * 2 * 2;
  std::printf(
      "dense attention  ctx=%6d rows=%4d  stream %8.2f us  graph %8.2f us  "
      "kv %7.1f MB -> %6.0f GB/s\n",
      context, 1, t.stream_us, t.graph_us, bytes / 1e6,
      bytes / (t.graph_us * 1e3));
}

// QSA_BENCHMARK_CONTEXT and QSA_BENCHMARK_ROWS (decimal) limit the runs to
// one context or one row count (profiling).
int EnvValue(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? 0 : std::atoi(value);
}

TEST(QsaBenchmark, ModelShapes) {
  const int only_context = EnvValue("QSA_BENCHMARK_CONTEXT");
  const int only_rows = EnvValue("QSA_BENCHMARK_ROWS");
  std::vector<int> contexts = {8192, 32768, 131072};
  if (only_context > 0) contexts = {only_context};
  for (int context : contexts) {
    for (int rows : {1, 4, 8, 1024}) {
      if (only_rows == 0 || rows == only_rows) {
        TimeIndexer(context, rows);
        TimeIndexerWithMaskRows(context, rows, kLiteRtNvidiaQsaFloat16);
        TimeIndexerWithMaskRows(context, rows, kLiteRtNvidiaQsaBFloat16);
      }
    }
    for (int rows : {1, 4, 8, 1024}) {
      if (only_rows == 0 || rows == only_rows) {
        TimeSparseAttention(context, rows, /*low_overlap=*/false);
        if (rows >= 16) {
          TimeSparseAttention(context, rows, /*low_overlap=*/true);
        }
      }
    }
    if (only_rows == 0 || only_rows == 1) TimeDenseAttention(context);
  }
}

// Prefill sparse attention over INT8 caches (1024 rows x 512 selected blocks +
// trailing incomplete block = 2,056 keys per row, 16 query heads on 2 KV heads
// of depth 256): compares column-major CUDA-core, row-major CUDA-core,
// single-pass FP16 tiled, and high-precision split-weight tiled paths for both
// FP16 and BF16 queries.
TEST(QsaBenchmark, Int8PrefillPaths) {
  constexpr int kPrefillRows = 1024;
  constexpr int kInt8QueryHeads = 16;
  constexpr int kInt8KvHeads = 2;
  constexpr int kInt8Depth = 256;
  constexpr int kInt8Topk = 512;
  const int only_context = EnvValue("QSA_BENCHMARK_CONTEXT");

  std::vector<int> contexts = {32768, 131072, 262144};
  if (only_context > 0) contexts = {only_context};
  for (int context : contexts) {
    const int complete = (context - kPrefillRows - 3) / 4;
    if (complete < kInt8Topk) continue;
    const size_t cache_elems =
        static_cast<size_t>(kInt8KvHeads) * context * kInt8Depth;
    std::vector<int8_t> k_host(cache_elems);
    std::vector<int8_t> v_host(cache_elems);
    uint32_t rng = 12345u;
    for (size_t i = 0; i < cache_elems; ++i) {
      rng = rng * 1664525u + 1013904223u;
      k_host[i] = static_cast<int8_t>((rng >> 24) - 128);
      rng = rng * 1664525u + 1013904223u;
      v_host[i] = static_cast<int8_t>((rng >> 24) - 128);
    }
    auto q = Upload(RandomHalves(
        static_cast<size_t>(kInt8QueryHeads) * kPrefillRows * kInt8Depth, 1));
    auto k = Upload(k_host);
    auto v = Upload(v_host);
    std::vector<int32_t> topk(static_cast<size_t>(kPrefillRows) * kInt8Topk);
    std::vector<int32_t> topk_low_overlap(static_cast<size_t>(kPrefillRows) *
                                          kInt8Topk);
    for (int r = 0; r < kPrefillRows; ++r) {
      for (int i = 0; i < kInt8Topk; ++i) {
        const int64_t base = (static_cast<int64_t>(i) * complete) / kInt8Topk;
        topk[static_cast<size_t>(r) * kInt8Topk + i] =
            static_cast<int32_t>(base);
        topk_low_overlap[static_cast<size_t>(r) * kInt8Topk + i] =
            static_cast<int32_t>((base + static_cast<int64_t>(r) * 37) %
                                 complete);
      }
    }
    auto topk_d = Upload(topk);
    auto topk_low_d = Upload(topk_low_overlap);
    auto mask = Upload(CausalMask(kPrefillRows, context));
    auto out = Allocate(static_cast<size_t>(kPrefillRows) * kInt8QueryHeads *
                        kInt8Depth * 2);

    struct Mode {
      const char* label;
      int32_t value_columns;
      int32_t int8_tiled;
      int32_t q_type;
      bool low_overlap;
    };
    const Mode modes[] = {
        {"INT8 (columns, baseline,  fp16)", 1, 0, kLiteRtNvidiaQsaFloat16,
         false},
        {"INT8 (rows,    CUDA-core, fp16)", 0, 0, kLiteRtNvidiaQsaFloat16,
         false},
        {"INT8 (rows,    tiled fast,fp16)", 0, 1, kLiteRtNvidiaQsaFloat16,
         false},
        {"INT8 (rows,    tiled hp,  fp16)", 0, 2, kLiteRtNvidiaQsaFloat16,
         false},
        {"INT8 (rows,    tiled fast,bf16)", 0, 1, kLiteRtNvidiaQsaBFloat16,
         false},
        {"INT8 (rows,    tiled hp,  bf16)", 0, 2, kLiteRtNvidiaQsaBFloat16,
         false},
        {"INT8 (rows, tiled hp, fp16, low-ovl)", 0, 2, kLiteRtNvidiaQsaFloat16,
         true},
    };
    for (const Mode& mode : modes) {
      LiteRtNvidiaQsaAttentionParams p = {};
      p.rows = kPrefillRows;
      p.q_heads = kInt8QueryHeads;
      p.kv_heads = kInt8KvHeads;
      p.head_dim = kInt8Depth;
      p.cache_len = context;
      p.block_topk = kInt8Topk;
      p.q_type = mode.q_type;
      p.cache_type = kLiteRtNvidiaQsaCacheInt8;
      p.value_columns = mode.value_columns;
      p.mask_type = kLiteRtNvidiaQsaMaskBool;
      p.scale = 0.0625f;
      p.k_scale = 0.01f;
      p.v_scale = 0.02f;
      p.int8_tiled = mode.int8_tiled;
      ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p));
      const size_t work_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
      auto work = Allocate(work_bytes);
      const Device& sel = mode.low_overlap ? topk_low_d : topk_d;
      const Timing t = Time([&](cudaStream_t s) {
        return LiteRtNvidiaLaunchQsaAttention(
            &p, q.get(), k.get(), v.get(),
            static_cast<const int32_t*>(sel.get()), mask.get(), nullptr,
            out.get(), work.get(), s);
      });
      std::printf(
          "QSA %s ctx=%6d rows=%4d  stream %9.2f us  graph %9.2f us  "
          "ws=%5.1f MiB\n",
          mode.label, context, kPrefillRows, t.stream_us, t.graph_us,
          static_cast<double>(work_bytes) / (1024.0 * 1024.0));
    }
  }
}

TEST(QsaBenchmark, Int8Decode256kPaths) {
  constexpr int kInt8QueryHeads = 16;
  constexpr int kInt8KvHeads = 2;
  constexpr int kInt8Depth = 256;
  constexpr int kInt8Topk = 512;
  const int only_context = EnvValue("QSA_BENCHMARK_CONTEXT");
  std::vector<int> contexts = {32768, 262144};
  if (only_context > 0) contexts = {only_context};

  for (int context : contexts) {
    const size_t cache_elems =
        static_cast<size_t>(kInt8KvHeads) * context * kInt8Depth;
    std::vector<int8_t> k_host(cache_elems);
    std::vector<int8_t> v_host(cache_elems);
    uint32_t rng = 54321u;
    for (size_t i = 0; i < cache_elems; ++i) {
      rng = rng * 1664525u + 1013904223u;
      k_host[i] = static_cast<int8_t>((rng >> 24) - 128);
      rng = rng * 1664525u + 1013904223u;
      v_host[i] = static_cast<int8_t>((rng >> 24) - 128);
    }
    auto q = Upload(RandomHalves(kInt8QueryHeads * kInt8Depth, 1));
    auto k = Upload(k_host);
    auto v = Upload(v_host);
    std::vector<int32_t> topk(kInt8Topk);
    const int complete = (context - 4) / 4;
    for (int i = 0; i < kInt8Topk; ++i) {
      topk[i] = static_cast<int32_t>((static_cast<int64_t>(i) * complete) /
                                     kInt8Topk);
    }
    auto topk_d = Upload(topk);
    auto mask = Upload(CausalMask(1, context));
    auto out = Allocate(kInt8QueryHeads * kInt8Depth * 2);

    std::vector<int32_t> ctx_v = {context - 3};
    std::vector<int32_t> write_v = {context - 2};
    auto ctx_d = Upload(ctx_v);
    auto write_d = Upload(write_v);
    LiteRtNvidiaQsaRows row_model = {};
    row_model.context_len = static_cast<const int32_t*>(ctx_d.get());
    row_model.write_index = static_cast<const int32_t*>(write_d.get());

    struct Mode {
      const char* label;
      int32_t decode_fast;
      int32_t int8_row;
      bool use_row_model;
    };
    const Mode modes[] = {
        {"INT8 decode (baseline,       mask_bool)", 0, 0, false},
        {"INT8 decode (fast_list+vec,  mask_bool)", 1, 0, false},
        {"INT8 decode (row_kernel,     mask_bool)", 1, 1, false},
        {"INT8 decode (baseline,       mask_rows)", 0, 0, true},
        {"INT8 decode (fast_list+vec,  mask_rows)", 1, 0, true},
        {"INT8 decode (row_kernel,     mask_rows)", 1, 1, true},
    };
    for (const Mode& mode : modes) {
      LiteRtNvidiaQsaAttentionParams p = {};
      p.rows = 1;
      p.q_heads = kInt8QueryHeads;
      p.kv_heads = kInt8KvHeads;
      p.head_dim = kInt8Depth;
      p.cache_len = context;
      p.block_topk = kInt8Topk;
      p.q_type = kLiteRtNvidiaQsaBFloat16;
      p.cache_type = kLiteRtNvidiaQsaCacheInt8;
      p.value_columns = 0;
      p.mask_type = mode.use_row_model ? kLiteRtNvidiaQsaMaskRows
                                       : kLiteRtNvidiaQsaMaskBool;
      p.scale = 0.0625f;
      p.k_scale = 0.01f;
      p.v_scale = 0.02f;
      p.int8_tiled = 2;
      struct ScopedQsaDecodeFast {
        explicit ScopedQsaDecodeFast(int32_t enabled) {
          LiteRtNvidiaSetQsaDecodeFast(enabled);
        }
        ~ScopedQsaDecodeFast() { LiteRtNvidiaSetQsaDecodeFast(-1); }
      };
      struct ScopedQsaInt8DecodeRow {
        explicit ScopedQsaInt8DecodeRow(int32_t enabled) {
          LiteRtNvidiaSetQsaInt8DecodeRow(enabled);
        }
        ~ScopedQsaInt8DecodeRow() { LiteRtNvidiaSetQsaInt8DecodeRow(-1); }
      };
      const ScopedQsaDecodeFast fast_guard(mode.decode_fast);
      const ScopedQsaInt8DecodeRow row_guard(mode.int8_row);
      ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p));
      auto work = Allocate(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p));
      const Timing t = Time([&](cudaStream_t s) {
        return LiteRtNvidiaLaunchQsaAttention(
            &p, q.get(), k.get(), v.get(),
            static_cast<const int32_t*>(topk_d.get()),
            mode.use_row_model ? nullptr : mask.get(),
            mode.use_row_model ? &row_model : nullptr, out.get(), work.get(),
            s);
      });
      std::printf("QSA %s ctx=%6d  stream %8.2f us  graph %8.2f us\n",
                  mode.label, context, t.stream_us, t.graph_us);
    }
  }
}

// The median time in microseconds of `launch`: one launch captured in a CUDA
// graph, nine samples of five replays.
void MedianGraphMicros(const std::function<cudaError_t(cudaStream_t)>& launch,
                       double* micros) {
  cudaStream_t stream = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(launch(stream), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  cudaGraph_t graph = nullptr;
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
            cudaSuccess);
  const cudaError_t captured = launch(stream);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(captured, cudaSuccess);
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  constexpr int kSamples = 9;
  constexpr int kReplays = 5;
  std::vector<double> samples;
  for (int i = 0; i < kSamples; ++i) {
    ASSERT_EQ(cudaEventRecord(start, stream), cudaSuccess);
    for (int replay = 0; replay < kReplays; ++replay) {
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    }
    ASSERT_EQ(cudaEventRecord(stop, stream), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
    samples.push_back(static_cast<double>(ms) * 1000.0 / kReplays);
  }
  EXPECT_EQ(cudaEventDestroy(start), cudaSuccess);
  EXPECT_EQ(cudaEventDestroy(stop), cudaSuccess);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
  std::sort(samples.begin(), samples.end());
  *micros = samples[samples.size() / 2];
}

struct ScopedQsaTileLptOrder {
  explicit ScopedQsaTileLptOrder(int32_t enabled) {
    LiteRtNvidiaSetQsaTileLptOrder(enabled);
  }
  ~ScopedQsaTileLptOrder() { LiteRtNvidiaSetQsaTileLptOrder(-1); }
};

// Times the sparse attention of the chunks of a prompt, with the tiles of a
// launch in ascending order and with the last tile first: 1024 rows for each
// of `group` query heads on each of `kv` heads of keys of 256, at position p0
// of a cache of `context` keys, where row r sees keys [0, p0 + r]. A row
// lists every complete block before it while they are no more than the 512
// of a selection, and otherwise as many spread over them: the same ones as
// the rows next to it, or shifted ones (low-ovl). FP16 caches, and INT8
// caches on tensor cores.
TEST(QsaBenchmark, DISABLED_BenchmarkLptOrder) {
  constexpr int kRows = 1024;
  constexpr int kHeadDim = 256;
  constexpr int kBlocks = 512;
  struct Geometry {
    int kv;
    int group;
  };
  for (const Geometry geometry : {Geometry{4, 6}, Geometry{2, 8}}) {
    for (const int context : {2048, 65536}) {
      const int q_heads = geometry.kv * geometry.group;
      const size_t q_elems = static_cast<size_t>(q_heads) * kRows * kHeadDim;
      const size_t cache_elems =
          static_cast<size_t>(geometry.kv) * context * kHeadDim;
      auto q = Upload(RandomHalves(q_elems, 1));
      auto out = Allocate(q_elems * 2);
      std::vector<uint8_t> mask(static_cast<size_t>(kRows) * context);
      auto mask_d = Allocate(mask.size());
      std::vector<int32_t> topk(static_cast<size_t>(kRows) * kBlocks);
      auto topk_d = Allocate(topk.size() * sizeof(int32_t));
      for (const bool int8_cache : {false, true}) {
        LiteRtNvidiaQsaAttentionParams p = {};
        p.rows = kRows;
        p.q_heads = q_heads;
        p.kv_heads = geometry.kv;
        p.head_dim = kHeadDim;
        p.cache_len = context;
        p.block_topk = kBlocks;
        p.q_type = kLiteRtNvidiaQsaBFloat16;
        p.cache_type =
            int8_cache ? kLiteRtNvidiaQsaCacheInt8 : kLiteRtNvidiaQsaFloat16;
        p.value_columns = 0;
        p.mask_type = kLiteRtNvidiaQsaMaskBool;
        p.scale = 0.0625f;
        p.k_scale = int8_cache ? 0.01f : 0.0f;
        p.v_scale = int8_cache ? 0.02f : 0.0f;
        p.int8_tiled = int8_cache ? 2 : 0;
        ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p));
        Device k, v;
        if (int8_cache) {
          std::vector<int8_t> k_host(cache_elems), v_host(cache_elems);
          uint32_t rng = 12345u;
          for (size_t i = 0; i < cache_elems; ++i) {
            rng = rng * 1664525u + 1013904223u;
            k_host[i] = static_cast<int8_t>((rng >> 24) - 128);
            rng = rng * 1664525u + 1013904223u;
            v_host[i] = static_cast<int8_t>((rng >> 24) - 128);
          }
          k = Upload(k_host);
          v = Upload(v_host);
        } else {
          k = Upload(RandomHalves(cache_elems, 2));
          v = Upload(RandomHalves(cache_elems, 3));
        }
        auto work = Allocate(LiteRtNvidiaQsaAttentionWorkspaceBytes(&p));
        const auto launch = [&](cudaStream_t stream) {
          return LiteRtNvidiaLaunchQsaAttention(
              &p, q.get(), k.get(), v.get(),
              static_cast<const int32_t*>(topk_d.get()), mask_d.get(), nullptr,
              out.get(), work.get(), stream);
        };
        for (const int p0 : {0, 1024, 2048, 4096, 8192, 16384, 32768, 63488}) {
          // A prompt leaves the last chunk of the cache free.
          if (p0 >= context - kRows) continue;
          std::fill(mask.begin(), mask.end(), 0);
          for (int r = 0; r < kRows; ++r) {
            std::fill_n(mask.begin() + static_cast<size_t>(r) * context,
                        p0 + r + 1, 1);
          }
          ASSERT_EQ(cudaMemcpy(mask_d.get(), mask.data(), mask.size(),
                               cudaMemcpyHostToDevice),
                    cudaSuccess);
          for (const bool low_overlap : {false, true}) {
            // No row has more complete blocks than it selects: one list.
            if (low_overlap && (p0 + kRows) / 4 <= kBlocks) continue;
            for (int r = 0; r < kRows; ++r) {
              const int complete = (p0 + r + 1) / 4;
              int32_t* list = topk.data() + static_cast<size_t>(r) * kBlocks;
              for (int i = 0; i < kBlocks; ++i) {
                if (complete <= kBlocks) {
                  list[i] = i < complete ? i : -1;
                } else {
                  const int64_t spread =
                      static_cast<int64_t>(i) * complete / kBlocks;
                  list[i] = static_cast<int32_t>(
                      (spread + (low_overlap ? int64_t{r} * 37 : 0)) %
                      complete);
                }
              }
            }
            ASSERT_EQ(cudaMemcpy(topk_d.get(), topk.data(),
                                 topk.size() * sizeof(int32_t),
                                 cudaMemcpyHostToDevice),
                      cudaSuccess);
            // The graph of a launch holds its grid, so each order is captured
            // anew.
            double ascending_us = 0.0;
            double lpt_us = 0.0;
            {
              ScopedQsaTileLptOrder off(0);
              ASSERT_NO_FATAL_FAILURE(MedianGraphMicros(launch, &ascending_us));
            }
            {
              ScopedQsaTileLptOrder on(1);
              ASSERT_NO_FATAL_FAILURE(MedianGraphMicros(launch, &lpt_us));
            }
            std::printf(
                "QSA tile order %s%s kv=%d group=%d ctx=%6d rows=%4d p0=%5d  "
                "ascending %9.2f us  lpt %9.2f us  lpt/ascending %.3f\n",
                int8_cache ? "INT8 (tiled hp)" : "FP16           ",
                low_overlap ? " (low-ovl)" : "          ", geometry.kv,
                geometry.group, context, kRows, p0, ascending_us, lpt_us,
                lpt_us / ascending_us);
            std::fflush(stdout);
          }
        }
      }
    }
  }
}

}  // namespace
