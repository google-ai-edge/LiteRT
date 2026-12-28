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

#include "litert/vendors/nvidia/trtllm/dsa_attention.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/dsa_reference.h"

namespace {

namespace ref = litert::nvidia::dsa_reference;
using IndexParams = LiteRtNvidiaDsaIndexerParams;
using AttentionParams = LiteRtNvidiaDsaAttentionParams;
using Floats = std::vector<float>;
using Bytes = std::vector<uint8_t>;
using Ids = std::vector<int32_t>;
constexpr int kF32 = kLiteRtNvidiaDsaFloat32;
constexpr int kF16 = kLiteRtNvidiaDsaFloat16;
constexpr int kBF16 = kLiteRtNvidiaDsaBFloat16;
constexpr int kI8 = kLiteRtNvidiaDsaInt8Rows;

struct CudaFree {
  void operator()(void* p) const { cudaFree(p); }
};
template <typename T>
using Device = std::unique_ptr<T, CudaFree>;

template <typename T>
Device<T> Allocate(size_t n) {
  void* p = nullptr;
  EXPECT_EQ(cudaMalloc(&p, n * sizeof(T)), cudaSuccess);
  return Device<T>(static_cast<T*>(p));
}

template <typename T>
Device<T> Upload(const std::vector<T>& values) {
  if (values.empty()) return nullptr;
  auto p = Allocate<T>(values.size());
  EXPECT_EQ(cudaMemcpy(p.get(), values.data(), values.size() * sizeof(T),
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  return p;
}

template <typename T>
std::vector<T> Read(const void* p, size_t n) {
  std::vector<T> values(n);
  EXPECT_EQ(cudaMemcpy(values.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost),
            cudaSuccess);
  return values;
}

// Dyadic inputs: the host oracle sees exactly what every activation type holds.
Floats Random(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  Floats result(n);
  for (float& x : result) x = (static_cast<int>(rng() >> 24) - 128) / 128.0f;
  return result;
}

Device<void> Activation(const Floats& values, int type) {
  if (type == kF32) return Upload(values);
  std::vector<uint16_t> bits(values.size());
  for (size_t i = 0; i < bits.size(); ++i) {
    bits[i] = type == kF16 ? ref::FloatToHalfBits(values[i])
                           : ref::FloatToBf16Bits(values[i]);
  }
  return Upload(bits);
}

Floats Output(const void* p, size_t n, int type) {
  if (type == kF32) return Read<float>(p, n);
  auto bits = Read<uint16_t>(p, n);
  Floats result(n);
  for (size_t i = 0; i < n; ++i) {
    result[i] = type == kF16 ? ref::HalfBitsToFloat(bits[i])
                             : ref::Bf16BitsToFloat(bits[i]);
  }
  return result;
}

double Tolerance(int type, double expected) {
  return (type == kF32 ? 1e-4 : 5e-3) * std::max(1.0, std::abs(expected));
}

struct Cache {
  int type, dim, rows;
  size_t stride;
  Bytes bytes;

  // Guard the tail as well as the unwritten rows for chunks ending past L.
  Cache(int type, int dim, int rows)
      : type(type), dim(dim), rows(rows), stride(ref::RowBytes(type, dim)),
        bytes((rows + 8) * stride, 0xa5) {}

  void Store(int row, const float* values) {
    ref::StoreRow(type, dim, values, bytes.data() + row * stride);
  }

  void CheckAndAdvance(const Device<uint8_t>& device, int len, int start,
                       int count) {
    auto got = Read<uint8_t>(device.get(), bytes.size());
    start = std::max(start, 0);
    for (size_t i = 0; i < bytes.size() / stride; ++i) {
      const uint8_t* a = got.data() + i * stride;
      const uint8_t* b = bytes.data() + i * stride;
      if (std::memcmp(a, b, stride) == 0) continue;
      SCOPED_TRACE(::testing::Message() << "cache row=" << i);
      const int pos = i % len;
      ASSERT_TRUE(i < static_cast<size_t>(rows) && pos >= start &&
                  pos < start + count) << "unwritten bytes changed";
      if (type == kI8) {
        ASSERT_EQ(std::memcmp(a, b, dim), 0) << "quantized values";
        const float expected = ref::RowScale(type, dim, b);
        ASSERT_NEAR(ref::RowScale(type, dim, a), expected,
                    1e-4 * std::abs(expected));
      } else {
        for (int d = 0; d < dim; ++d) {
          const float expected = ref::Load(type, dim, b, d);
          ASSERT_NEAR(ref::Load(type, dim, a, d), expected,
                      Tolerance(type, expected)) << "dim=" << d;
        }
      }
    }
    // Compare subsequent replays to the validated bytes actually stored.
    bytes = std::move(got);
  }
};

Cache RandomCache(int type, int dim, int rows, uint32_t seed) {
  Cache cache(type, dim, rows);
  const Floats values = Random(rows * dim, seed);
  for (int i = 0; i < rows; ++i) cache.Store(i, values.data() + i * dim);
  return cache;
}

struct Graph {
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  size_t nodes = 0;

  Graph() = default;
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() {
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (stream) cudaStreamDestroy(stream);
  }

  template <typename Op>
  void Capture(const Op& op) {
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
              cudaSuccess);
    const cudaError_t status = op.Launch(stream);
    ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
    ASSERT_EQ(status, cudaSuccess);
    ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  }

  cudaError_t Replay() const {
    const cudaError_t status = cudaGraphLaunch(exec, stream);
    return status == cudaSuccess ? cudaStreamSynchronize(stream) : status;
  }
};

struct ResetSplits {
  ~ResetSplits() {
    LiteRtNvidiaSetDsaIndexerSplitsForTest(0);
    LiteRtNvidiaSetDsaAttentionSplitsForTest(0);
  }
};

struct IndexInputs {
  IndexParams p;
  Floats q, key, x, proj, norm, bias;
  Cache cache;
};

IndexInputs RandomIndex(const IndexParams& p) {
  const int n = p.batch * p.rows;
  return {p, Random(n * p.index_heads * p.index_dim, 1),
          Random(n * p.index_dim, 2), Random(n * p.model_dim, 3),
          Random(p.index_heads * p.model_dim, 4), Random(p.index_dim, 5),
          Random(p.index_dim, 6),
          RandomCache(p.cache_type, p.index_dim, p.batch * p.cache_len, 7)};
}

struct IndexDevice {
  IndexParams p;
  Device<void> q, key, x;
  Device<float> proj, norm, bias;
  Device<uint8_t> cache, workspace;
  Device<int32_t> pos, ids;

  IndexDevice(const IndexInputs& in, int start)
      : p(in.p), q(Activation(in.q, p.act_type)),
        key(Activation(in.key, p.act_type)), x(Activation(in.x, p.act_type)),
        proj(Upload(in.proj)), norm(Upload(in.norm)), bias(Upload(in.bias)),
        cache(Upload(in.cache.bytes)),
        workspace(Allocate<uint8_t>(LiteRtNvidiaDsaIndexerWorkspaceBytes(&p))),
        pos(Upload(Ids{start})),
        ids(Upload(Ids(p.batch * p.rows * p.topk, -2))) {}

  cudaError_t Launch(cudaStream_t stream = nullptr) const {
    return LiteRtNvidiaLaunchDsaIndexer(
        &p, q.get(), key.get(), x.get(), proj.get(), norm.get(), bias.get(),
        cache.get(), pos.get(), ids.get(), workspace.get(), stream);
  }

  Ids Indices() const {
    return Read<int32_t>(ids.get(), p.batch * p.rows * p.topk);
  }
};

void CheckTopK(const int32_t* ids, int k, const std::vector<double>& scores) {
  auto ranked = scores;
  std::nth_element(ranked.begin(), ranked.begin() + k - 1, ranked.end(),
                   std::greater<double>());
  const double tau = ranked[k - 1];
  const double e = 1e-3 * std::max(1.0, std::abs(tau));
  Bytes selected(scores.size());
  for (int j = 0; j < k; ++j) {
    const int id = ids[j];
    ASSERT_GE(id, 0) << "slot=" << j;
    ASSERT_LT(id, static_cast<int>(scores.size())) << "slot=" << j;
    ASSERT_FALSE(selected[id]) << "duplicate id=" << id;
    selected[id] = 1;
    ASSERT_GE(scores[id], tau - e) << "selected id=" << id;
    if (j > 0) {
      ASSERT_LE(scores[id], scores[ids[j - 1]] + e) << "slot=" << j;
    }
  }
  for (size_t i = 0; i < scores.size(); ++i) {
    if (!selected[i]) {
      ASSERT_LE(scores[i], tau + e) << "omitted id=" << i;
    }
  }
}

// Advance the reference cache too, so successive graph replays share state.
void CheckIndex(IndexInputs& in, const IndexDevice& d, int start, bool exact) {
  const auto& p = in.p;
  const auto ids = d.Indices();
  Ids expected(ids.size());
  ref::Indexer(p, in.q.data(), in.key.data(), in.x.data(), in.proj.data(),
               in.norm.data(), in.bias.data(), in.cache.bytes.data(), start,
               expected.data());
  ASSERT_NO_FATAL_FAILURE(
      in.cache.CheckAndAdvance(d.cache, p.cache_len, start, p.rows));
  for (int i = 0; i < p.batch * p.rows; ++i) {
    const int t = i % p.rows;
    SCOPED_TRACE(::testing::Message() << "row=" << i << " start=" << start);
    const int32_t* row = ids.data() + i * p.topk;
    const int n = std::min(std::max(0, start) + t + 1, p.cache_len);
    if (exact || n <= p.topk) {
      const auto mismatch = std::mismatch(row, row + p.topk,
                                          expected.data() + i * p.topk);
      if (mismatch.first != row + p.topk) {
        FAIL() << "slot=" << mismatch.first - row << " got=" << *mismatch.first
               << " expected=" << *mismatch.second;
      }
    } else {
      const auto scores = ref::Scores(p, in.q.data(), in.x.data(),
                                      in.proj.data(), in.cache.bytes.data(),
                                      start, i / p.rows, t);
      ASSERT_EQ(scores.size(), static_cast<size_t>(n));
      ASSERT_NO_FATAL_FAILURE(CheckTopK(row, p.topk, scores));
    }
  }
}

TEST(DsaIndexerTest, NormalizesOnlyInRangeRowsAndCrossesDenseBoundary) {
  for (int type : {kF32, kF16, kI8}) {
    for (int start : {-3, 3, 15, 19}) {
      SCOPED_TRACE(::testing::Message()
                   << "cache=" << type << " start=" << start);
      auto in =
          RandomIndex({2, 8, 8, 256, 12, 19, 5, kF32, type, 1e-6f, 0.25f});
      // Keep the INT8 maximum fixed and away from half-integer cutoffs:
      // normalized entries are +/-1 (up to epsilon), scale = (289/128)/127.
      in.norm[0] = 0;
      in.bias[0] = 289.0f / 128;
      for (size_t i = 0; i < in.key.size(); ++i) {
        const int row = i / in.p.index_dim;
        in.key[i] = row * 0.25f + ((i + row) % 2 ? 0.75f : -0.75f);
      }
      IndexDevice d(in, start);
      ASSERT_EQ(d.Launch(), cudaSuccess);
      ASSERT_NO_FATAL_FAILURE(CheckIndex(in, d, start, /*exact=*/false));
    }
  }
}

// More than 4096 candidates exercise ties across tiles and split lists. The
// single nonzero query component selects an integer; the projection weight is
// -1/2. A trailing 127 makes every INT8 scale exactly one, even for new keys.
IndexInputs ExactIndex(int rows, int k, int type, int levels) {
  const IndexParams p{1, rows, 1, 64, 4, 4099 + rows, k, kF16, type, 1, 0.25f};
  IndexInputs in{p, Floats(rows * 64), Floats(rows * 64), Floats(rows * 4, 1),
                 {-1, -1, -1, 1}, Floats(64), Floats(64),
                 Cache(type, 64, p.cache_len)};
  for (int t = 0; t < rows; ++t) in.q[t * 64] = 1;
  in.bias[0] = 1;
  in.bias.back() = 127;
  Floats key = in.bias;
  for (int i = 0; i < p.cache_len; ++i) {
    key[0] = 1 + i % levels;
    in.cache.Store(i, key.data());
  }
  return in;
}

TEST(DsaIndexerTest, ExactScoreOrderIncludingTiesAcrossTheCutoff) {
  for (int k : {1, 16, 2047, 2048}) {
    for (int type : {kF16, kI8}) {
      for (int rows : {1, 8, 128}) {
        for (int levels : {1, 2, 5}) {
          SCOPED_TRACE(::testing::Message() << "K=" << k << " cache=" << type
                       << " rows=" << rows << " levels=" << levels);
          auto in = ExactIndex(rows, k, type, levels);
          const int start = in.p.cache_len - rows;
          IndexDevice d(in, start);
          ASSERT_EQ(d.Launch(), cudaSuccess);
          ASSERT_NO_FATAL_FAILURE(CheckIndex(in, d, start, /*exact=*/true));
        }
      }
    }
  }
}

TEST(DsaIndexerTest, LastPrefillRowEqualsDecodeAtThatPosition) {
  auto chunk = ExactIndex(128, 2048, kI8, 5);
  const int start = chunk.p.cache_len - chunk.p.rows;
  IndexDevice prefill(chunk, start);
  ASSERT_EQ(prefill.Launch(), cudaSuccess);
  const Ids all = prefill.Indices();

  // All token inputs are identical. Recreate the prefix of 127 earlier
  // writes, leaving the last key for the one-row launch to write.
  for (int t = 0; t < 127; ++t) chunk.cache.Store(start + t, chunk.bias.data());
  chunk.p.rows = 1;
  IndexDevice decode(chunk, start + 127);
  ASSERT_EQ(decode.Launch(), cudaSuccess);
  EXPECT_EQ(decode.Indices(), Ids(all.end() - chunk.p.topk, all.end()));
}

TEST(DsaIndexerTest, NaNsSortAfterEvenNegativeInfinity) {
  auto in = RandomIndex({1, 1, 1, 64, 4, 6, 5, kF32, kF32, 1, 1});
  in.q.assign(64, 0);
  in.q[0] = 1;
  in.x.assign(4, 1);
  in.proj = {-1, 0, 0, 0};
  for (int i = 0; i < 6; ++i) {
    Floats key(64);
    // The ReLU must not turn a NaN dot product into a winning zero.
    key[0] = i % 2 ? std::numeric_limits<float>::infinity()
                   : std::numeric_limits<float>::quiet_NaN();
    in.cache.Store(i, key.data());
  }
  IndexDevice d(in, /*start=*/6);
  ASSERT_EQ(d.Launch(), cudaSuccess);
  EXPECT_EQ(d.Indices(), (Ids{1, 3, 5, 0, 2}));
}

TEST(DsaIndexerTest, RandomLongContextIsTopKAndBitIdenticalAcrossSplits) {
  ResetSplits reset;
  for (int type : {kF16, kI8}) {
    auto in = RandomIndex({1, 1, 4, 128, 3072, 131072, 2048, kBF16, type,
                           1e-6f, 1.0f / std::sqrt(512.0f)});
    const int start = in.p.cache_len - 1;
    Ids baseline;
    Bytes cache;
    for (int splits : {1, 2, 7, 32}) {
      SCOPED_TRACE(::testing::Message()
                   << "cache=" << type << " splits=" << splits);
      LiteRtNvidiaSetDsaIndexerSplitsForTest(splits);
      IndexDevice d(in, start);
      ASSERT_EQ(d.Launch(), cudaSuccess);
      if (splits == 1) {
        auto reference = in;
        ASSERT_NO_FATAL_FAILURE(
            CheckIndex(reference, d, start, /*exact=*/false));
        baseline = d.Indices();
        cache = std::move(reference.cache.bytes);
      } else {
        EXPECT_EQ(d.Indices(), baseline);
        EXPECT_EQ(Read<uint8_t>(d.cache.get(), cache.size()), cache);
      }
    }
  }
}

TEST(DsaIndexerTest, GraphReplayReadsDevicePositionAgain) {
  for (int rows : {1, 128}) {
    SCOPED_TRACE(rows);
    auto in = ExactIndex(rows, 2048, kI8, 5);
    const int start = in.p.cache_len - rows;
    IndexDevice d(in, start);
    Graph graph;
    ASSERT_NO_FATAL_FAILURE(graph.Capture(d));
    EXPECT_EQ(graph.nodes, rows == 1 ? 3u : 2u);
    ASSERT_EQ(graph.Replay(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(CheckIndex(in, d, start, /*exact=*/true));
    ASSERT_EQ(cudaMemsetAsync(d.pos.get(), 0, sizeof(int32_t), graph.stream),
              cudaSuccess);
    ASSERT_EQ(graph.Replay(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(CheckIndex(in, d, 0, /*exact=*/true));
  }
}

struct AttentionInputs {
  AttentionParams p;
  Floats q;
  Cache k, v;
  Ids ids;
  Floats new_k, new_v;
};

AttentionInputs RandomAttention(const AttentionParams& p) {
  const int n = p.batch * p.rows;
  const int cached = p.batch * p.kv_heads * p.cache_len;
  const int fresh = p.write ? n * p.kv_heads * p.head_dim : 0;
  AttentionInputs in{p, Random(n * p.q_heads * p.head_dim, 11),
                     RandomCache(p.cache_type, p.head_dim, cached, 12),
                     RandomCache(p.cache_type, p.head_dim, cached, 13),
                     Ids(n * p.topk), Random(fresh, 14), Random(fresh, 15)};
  std::mt19937 rng(16);
  Ids prefix(std::max(p.topk, p.cache_len - p.rows));
  std::iota(prefix.begin(), prefix.end(), 0);
  for (int i = 0; i < n; ++i) {
    std::shuffle(prefix.begin(), prefix.end(), rng);
    std::copy_n(prefix.begin(), p.topk, in.ids.begin() + i * p.topk);
  }
  // Odd maxima (in units of 1/128) avoid halfway cases in row quantization.
  for (int i = 0; i < fresh; i += p.head_dim) {
    in.new_k[i] = (131 + 2 * ((i / p.head_dim) % 17)) / 128.0f;
    in.new_v[i] = -(179 + 2 * ((i / p.head_dim) % 23)) / 128.0f;
  }
  return in;
}

struct AttentionDevice {
  AttentionParams p;
  Device<void> q, new_k, new_v;
  Device<uint8_t> k, v, out, workspace;
  Device<int32_t> ids, pos;

  AttentionDevice(const AttentionInputs& in, int start)
      : p(in.p), q(Activation(in.q, p.act_type)),
        new_k(Activation(in.new_k, p.act_type)),
        new_v(Activation(in.new_v, p.act_type)), k(Upload(in.k.bytes)),
        v(Upload(in.v.bytes)),
        out(Upload(Bytes(in.q.size() * (p.act_type == kF32 ? 4 : 2), 0xff))),
        workspace(
            Allocate<uint8_t>(LiteRtNvidiaDsaAttentionWorkspaceBytes(&p))),
        ids(Upload(in.ids)), pos(Upload(Ids{start})) {}

  cudaError_t Launch(cudaStream_t stream = nullptr) const {
    return LiteRtNvidiaLaunchDsaSparseAttention(
        &p, q.get(), k.get(), v.get(), ids.get(), pos.get(), new_k.get(),
        new_v.get(), out.get(), workspace.get(), stream);
  }

  Floats Values() const {
    return Output(out.get(), p.batch * p.rows * p.q_heads * p.head_dim,
                  p.act_type);
  }
};

template <typename T>
void CheckValues(const Floats& got, const std::vector<T>& expected, int type) {
  ASSERT_EQ(got.size(), expected.size());
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], expected[i], Tolerance(type, expected[i])) << "i=" << i;
  }
}

void CheckAttention(AttentionInputs& in, const AttentionDevice& d, int start) {
  const auto& p = in.p;
  std::vector<double> expected(in.q.size());
  ref::SparseAttention(p, in.q.data(), in.k.bytes.data(), in.v.bytes.data(),
                       in.ids.data(), start, in.new_k.data(), in.new_v.data(),
                       expected.data());
  CheckValues(d.Values(), expected, p.act_type);
  const int writes = p.write ? p.rows : 0;
  in.k.CheckAndAdvance(d.k, p.cache_len, start, writes);
  in.v.CheckAndAdvance(d.v, p.cache_len, start, writes);
}

TEST(DsaAttentionTest, DecodeAndPrefillMatchForAllActivationAndCachePairs) {
  struct Shape {
    int q, kv, dim;
  };
  constexpr Shape kShapes[] = {
      {16, 1, 256}, {8, 2, 128}, {4, 4, 64}, {1, 1, 64}};
  for (const auto& [q, kv, dim] : kShapes) {
    for (int rows : {1, 128}) {
      for (int act : {kF32, kF16, kBF16}) {
        for (int cache : {kF32, kF16, kBF16, kI8}) {
          SCOPED_TRACE(::testing::Message() << "heads=" << q << '/' << kv
                       << " dim=" << dim << " rows=" << rows << " act=" << act
                       << " cache=" << cache);
          const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
          auto in = RandomAttention(
              {1, rows, q, kv, dim, 257, 17, act, cache, 0, scale});
          const int start = in.p.cache_len - rows;
          AttentionDevice d(in, start);
          ASSERT_EQ(d.Launch(), cudaSuccess);
          ASSERT_NO_FATAL_FAILURE(CheckAttention(in, d, start));
        }
      }
    }
  }
}

TEST(DsaAttentionTest, NarrowCacheReadsMatchWidenedCacheBitForBit) {
  // RandomAttention uses the same seeds and exactly representable dyadic
  // inputs for all three formats, so FP32 contains the widened cache.
  AttentionParams p = {1, 1, 8, 2, 64, 129, 17, kF32, kF32, 0, 0.125f};
  const int start = p.cache_len - 1;
  const size_t bytes = p.q_heads * p.head_dim * sizeof(float);
  AttentionDevice wide(RandomAttention(p), start);
  ASSERT_EQ(wide.Launch(), cudaSuccess);
  const auto expected = Read<uint8_t>(wide.out.get(), bytes);
  for (int type : {kF16, kBF16}) {
    SCOPED_TRACE(type);
    p.cache_type = type;
    AttentionDevice direct(RandomAttention(p), start);
    ASSERT_EQ(direct.Launch(), cudaSuccess);
    EXPECT_EQ(Read<uint8_t>(direct.out.get(), bytes), expected);
  }
}

TEST(DsaAttentionTest, DenseIgnoresIdsAndSparseCountsOnlyVisibleSlots) {
  auto in = RandomAttention({1, 4, 1, 1, 64, 9, 4, kF32, kF32, 0, 0.125f});
  in.ids = {-1, 8, 9, -17,  // n=4: dense despite the garbage
            2, 2, 1, -1,    // n=5: duplicates count twice
            5, 6, 9, -1,    // n=6: only 5 is visible
            7, 8, 9, -1};   // n=7: no valid slot
  AttentionDevice d(in, /*start=*/3);
  ASSERT_EQ(d.Launch(), cudaSuccess);
  ASSERT_NO_FATAL_FAILURE(CheckAttention(in, d, 3));
  const auto got = d.Values();
  EXPECT_EQ(Floats(got.end() - 64, got.end()), Floats(64, 0));
}

TEST(DsaAttentionTest, WritesBeforeReadingAndSkipsRowsPastCapacity) {
  for (int type : {kF32, kF16, kI8}) {
    SCOPED_TRACE(type);
    auto in = RandomAttention({2, 4, 8, 2, 128, 7, 2, kBF16, type, 1, 0.125f});
    // First row sees only its own value; second reads both new keys. The
    // remaining rows must not overwrite any cache, including the next head.
    in.ids = {5, -1, 5, 6, 1, 6, 6, 3, 5, -1, 5, 6, 1, 6, 6, 3};
    AttentionDevice d(in, /*start=*/5);
    ASSERT_EQ(d.Launch(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(CheckAttention(in, d, 5));
  }
}

TEST(DsaAttentionTest, ExtremeLogitsAreStableAcrossEmptyAndNonemptySplits) {
  auto in = RandomAttention({1, 2, 1, 1, 64, 5, 4, kF32, kF32, 0, 1});
  in.q.assign(128, 0);
  in.q[0] = in.q[64] = 100;
  for (int j = 0; j < 5; ++j) {
    Floats key(64, j == 4 ? 100 : -100);
    in.k.Store(j, key.data());
  }
  in.ids = {0, 1, 2, 3, 0, 1, 2, 4};  // all -1e4, then -1e4 and +1e4
  AttentionDevice d(in, /*start=*/3);
  ASSERT_EQ(d.Launch(), cudaSuccess);
  CheckAttention(in, d, 3);
}

TEST(DsaAttentionTest, ForcedSplitsAgreeWithOneSplitAndReference) {
  ResetSplits reset;
  auto in = RandomAttention(
      {1, 1, 16, 1, 256, 8192, 2048, kF32, kI8, 0, 0.0625f});
  Floats baseline;
  for (int splits : {1, 2, 7, 16}) {
    SCOPED_TRACE(splits);
    LiteRtNvidiaSetDsaAttentionSplitsForTest(splits);
    AttentionDevice d(in, /*start=*/8191);
    ASSERT_EQ(d.Launch(), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(CheckAttention(in, d, 8191));
    if (splits == 1) {
      baseline = d.Values();
    } else {
      CheckValues(d.Values(), baseline, kF32);
    }
  }
}

TEST(DsaAttentionTest, GraphReplayReadsDevicePositionInBothForms) {
  for (int rows : {1, 128}) {
    for (int write : {0, 1}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " write=" << write);
      auto in = RandomAttention(
          {1, rows, 4, 4, 64, 257, 17, kF16, kI8, write, 0.125f});
      const int start = in.p.cache_len - rows;
      AttentionDevice d(in, start);
      Graph graph;
      ASSERT_NO_FATAL_FAILURE(graph.Capture(d));
      EXPECT_EQ(graph.nodes, (rows == 1 ? 2u : 1u) + write);
      ASSERT_EQ(graph.Replay(), cudaSuccess);
      ASSERT_NO_FATAL_FAILURE(CheckAttention(in, d, start));
      ASSERT_EQ(cudaMemsetAsync(d.pos.get(), 0, sizeof(int32_t), graph.stream),
                cudaSuccess);
      ASSERT_EQ(graph.Replay(), cudaSuccess);
      ASSERT_NO_FATAL_FAILURE(CheckAttention(in, d, 0));
    }
  }
}

// Time just the captured work with CUDA events. Synchronize after each
// replay so graph submissions cannot overlap or queue up on the device.
template <typename Op>
void TimeGraph(const char* name, const Op& op) {
  Graph graph;
  ASSERT_NO_FATAL_FAILURE(graph.Capture(op));
  for (int i = 0; i < 10; ++i) {
    ASSERT_EQ(graph.Replay(), cudaSuccess) << i;
  }
  struct ScopedEvent {
    cudaEvent_t event = nullptr;
    ~ScopedEvent() {
      if (event) cudaEventDestroy(event);
    }
  } start, stop;
  ASSERT_EQ(cudaEventCreate(&start.event), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop.event), cudaSuccess);
  constexpr int kIters = 200;
  std::vector<double> us(kIters);
  for (double& sample : us) {
    ASSERT_EQ(cudaEventRecord(start.event, graph.stream), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(graph.exec, graph.stream), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(stop.event, graph.stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(graph.stream), cudaSuccess);
    float ms = 0;
    ASSERT_EQ(cudaEventElapsedTime(&ms, start.event, stop.event), cudaSuccess);
    sample = ms * 1000.0;
  }
  std::sort(us.begin(), us.end());
  std::printf("[TIMING] %s T=%d context=%d act=bf16 cache=%s median_us=%.3f "
              "p90_us=%.3f n=%d\n", name, op.p.rows, op.p.cache_len,
              op.p.cache_type == kI8 ? "int8" : "fp16",
              (us[kIters / 2 - 1] + us[kIters / 2]) * 0.5,
              us[9 * kIters / 10 - 1], kIters);
}

TEST(DsaTimingTest, CapturedDecodeAndPrefill) {
  const char* env = std::getenv("DSA_TIMING");
  if (!env || std::strcmp(env, "1") != 0) {
    GTEST_SKIP() << "Set DSA_TIMING=1";
  }
  struct Case {
    int rows, context;
  };
  constexpr Case kCases[] = {{1, 4096}, {1, 32768}, {1, 131072}, {128, 32768}};
  for (const auto& [rows, context] : kCases) {
    for (int type : {kF16, kI8}) {
      SCOPED_TRACE(::testing::Message()
                   << "rows=" << rows << " context=" << context
                   << " cache=" << type);
      const int start = context - rows;
      const auto index = RandomIndex({1, rows, 4, 128, 3072, context, 2048,
                                      kBF16, type, 1e-6f,
                                      1.0f / std::sqrt(512.0f)});
      ASSERT_NO_FATAL_FAILURE(
          TimeGraph("dsa_indexer", IndexDevice(index, start)));
      const auto attention = RandomAttention(
          {1, rows, 16, 1, 256, context, 2048, kBF16, type, 0, 0.0625f});
      ASSERT_NO_FATAL_FAILURE(TimeGraph("dsa_sparse_attention",
                                        AttentionDevice(attention, start)));
    }
  }
}

}  // namespace
