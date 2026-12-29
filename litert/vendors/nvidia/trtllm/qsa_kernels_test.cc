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

// The QSA kernels (qsa_indexer.h, qsa_sparse_attention.h) against the host
// references of qsa_reference.h: the GPU delegate's own test cases, edge
// cases (start positions on and off block boundaries, the ring cleared by a
// completed block, right-padded chunks, fewer blocks than block_topk, ties,
// repeated and out-of-range selections, rows that see nothing), random
// shapes and types, the 27B's shapes up to a 128k context, and the row model
// of the batched and tree steps; and INT8 caches against FP32 caches of the
// reals they hold.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/qsa_indexer.h"
#include "litert/vendors/nvidia/trtllm/qsa_reference.h"
#include "litert/vendors/nvidia/trtllm/qsa_sparse_attention.h"

namespace {

namespace ref = litert::nvidia::qsa_reference;

struct CudaDeleter {
  void operator()(void* pointer) const { cudaFree(pointer); }
};
using Device = std::unique_ptr<void, CudaDeleter>;

Device Allocate(size_t bytes) {
  void* pointer = nullptr;
  EXPECT_EQ(cudaMalloc(&pointer, std::max<size_t>(bytes, 4)), cudaSuccess);
  return Device(pointer);
}

Device UploadBytes(const void* data, size_t bytes) {
  Device device = Allocate(bytes);
  EXPECT_EQ(cudaMemcpy(device.get(), data, bytes, cudaMemcpyHostToDevice),
            cudaSuccess);
  return device;
}

template <typename T>
Device Upload(const std::vector<T>& values) {
  return UploadBytes(values.data(), values.size() * sizeof(T));
}

template <typename T>
std::vector<T> Download(const Device& device, size_t count) {
  std::vector<T> values(count);
  EXPECT_EQ(cudaMemcpy(values.data(), device.get(), count * sizeof(T),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  return values;
}

// Floats in a kernel's element type: the bytes to upload and the values the
// kernel then sees.
struct Typed {
  std::vector<uint8_t> bytes;
  std::vector<float> held;
};

Typed AsType(const std::vector<float>& values, int32_t type) {
  Typed typed;
  typed.held.resize(values.size());
  const size_t width = type == kLiteRtNvidiaQsaFloat32 ? 4 : 2;
  typed.bytes.resize(values.size() * width);
  for (size_t i = 0; i < values.size(); ++i) {
    if (type == kLiteRtNvidiaQsaFloat32) {
      std::memcpy(typed.bytes.data() + 4 * i, &values[i], 4);
      typed.held[i] = values[i];
    } else if (type == kLiteRtNvidiaQsaFloat16) {
      const uint16_t bits = ref::FloatToHalfBits(values[i]);
      std::memcpy(typed.bytes.data() + 2 * i, &bits, 2);
      typed.held[i] = ref::HalfBitsToFloat(bits);
    } else {
      const uint16_t bits = ref::FloatToBf16Bits(values[i]);
      std::memcpy(typed.bytes.data() + 2 * i, &bits, 2);
      typed.held[i] = ref::Bf16BitsToFloat(bits);
    }
  }
  return typed;
}

std::vector<float> FromType(const std::vector<uint8_t>& bytes, int32_t type) {
  const size_t width = type == kLiteRtNvidiaQsaFloat32 ? 4 : 2;
  std::vector<float> values(bytes.size() / width);
  for (size_t i = 0; i < values.size(); ++i) {
    if (type == kLiteRtNvidiaQsaFloat32) {
      std::memcpy(&values[i], bytes.data() + 4 * i, 4);
    } else {
      uint16_t bits;
      std::memcpy(&bits, bytes.data() + 2 * i, 2);
      values[i] = type == kLiteRtNvidiaQsaFloat16 ? ref::HalfBitsToFloat(bits)
                                                  : ref::Bf16BitsToFloat(bits);
    }
  }
  return values;
}

class Random {
 public:
  explicit Random(uint32_t seed) : state_(seed * 2654435761u + 12345u) {}
  // Uniform in [lo, hi).
  float Uniform(float lo, float hi) {
    state_ = state_ * 1664525u + 1013904223u;
    return lo + (hi - lo) * static_cast<float>(state_ >> 8) / 16777216.0f;
  }
  int Int(int lo, int hi) {  // [lo, hi]
    state_ = state_ * 1664525u + 1013904223u;
    return lo +
           static_cast<int>((state_ >> 8) % static_cast<uint32_t>(hi - lo + 1));
  }
  std::vector<float> Values(size_t count, float lo, float hi) {
    std::vector<float> values(count);
    for (auto& value : values) value = Uniform(lo, hi);
    return values;
  }

 private:
  uint32_t state_;
};

// The GPU delegate's test pattern.
std::vector<float> Pattern(int count, int seed) {
  std::vector<float> values(count);
  for (int i = 0; i < count; ++i) {
    values[i] = 0.25f * std::sin(0.37f * static_cast<float>(i + seed));
  }
  return values;
}

// A mask [rows, len] in bool bytes and as floats (0 visible, `fill` not).
struct HostMask {
  int rows = 0;
  int64_t len = 0;
  std::vector<uint8_t> bools;
  std::vector<float> floats;
  float fill = -10000.0f;

  HostMask(int rows_in, int64_t len_in, float fill_in = -10000.0f)
      : rows(rows_in),
        len(len_in),
        bools(rows_in * len_in, 0),
        floats(rows_in * len_in, fill_in),
        fill(fill_in) {}
  void Set(int row, int64_t column, bool visible) {
    bools[row * len + column] = visible ? 1 : 0;
    floats[row * len + column] = visible ? 0.0f : fill;
  }
  // Row t at position pos0 + t sees [lo, pos0 + t], for the first `valid`
  // rows; the others see nothing.
  void Causal(int pos0, int valid, int window = 0) {
    for (int t = 0; t < rows; ++t) {
      for (int64_t c = 0; c < len; ++c) {
        const int64_t position = pos0 + t;
        const bool in_window = window <= 0 || c > position - window;
        Set(t, c, t < valid && c <= position && in_window);
      }
    }
  }
  ref::Mask View(bool use_bool) const {
    ref::Mask mask;
    mask.len = len;
    if (use_bool) {
      mask.bools = bools.data();
    } else {
      mask.floats = floats.data();
    }
    return mask;
  }
  Device Upload(bool use_bool) const {
    return use_bool ? UploadBytes(bools.data(), bools.size())
                    : UploadBytes(floats.data(), floats.size() * 4);
  }
};

// ---------------------------------------------------------------------------
// odml.qsa_indexer_update
// ---------------------------------------------------------------------------

struct IndexerCase {
  ref::IndexerShape shape;
  int start_pos = 0;
  int32_t q_type = kLiteRtNvidiaQsaFloat32;
  bool bool_mask = true;
  std::vector<float> q, k_new, ring, pool, norm, cos, sin;
  HostMask mask{1, 4};
};

struct IndexerRun {
  std::vector<float> ring, pool;
  std::vector<int32_t> topk;
};

IndexerRun RunIndexer(const IndexerCase& c) {
  const auto& s = c.shape;
  const int32_t state_type =
      s.fp16_state ? kLiteRtNvidiaQsaFloat16 : kLiteRtNvidiaQsaFloat32;
  LiteRtNvidiaQsaIndexerParams params = {};
  params.rows = s.rows;
  params.index_heads = s.index_heads;
  params.index_dim = s.index_dim;
  params.rotary_dim = s.rotary_dim;
  params.max_blocks = s.max_blocks;
  params.block_topk = s.block_topk;
  params.mask_len = static_cast<int32_t>(s.mask_len);
  params.q_type = c.q_type;
  params.state_type = state_type;
  params.mask_type =
      c.bool_mask ? kLiteRtNvidiaQsaMaskBool : kLiteRtNvidiaQsaMaskFloat;
  params.rms_norm_eps = s.eps;
  params.scale = s.scale;
  EXPECT_TRUE(LiteRtNvidiaQsaIndexerSupports(&params));
  const Typed q = AsType(c.q, c.q_type);
  const Typed k_new = AsType(c.k_new, c.q_type);
  const Typed ring = AsType(c.ring, state_type);
  const Typed pool = AsType(c.pool, state_type);
  Device q_d = Upload(q.bytes), k_d = Upload(k_new.bytes);
  Device ring_d = Upload(ring.bytes), pool_d = Upload(pool.bytes);
  Device norm_d = Upload(c.norm), cos_d = Upload(c.cos), sin_d = Upload(c.sin);
  Device start_d = Upload(std::vector<int32_t>{c.start_pos});
  Device mask_d = c.mask.Upload(c.bool_mask);
  Device topk_d = Allocate(static_cast<size_t>(s.rows) * s.block_topk * 4);
  Device work_d = Allocate(LiteRtNvidiaQsaIndexerWorkspaceBytes(&params));
  EXPECT_EQ(LiteRtNvidiaLaunchQsaIndexerUpdate(
                &params, q_d.get(), k_d.get(), ring_d.get(), pool_d.get(),
                static_cast<const float*>(norm_d.get()),
                static_cast<const float*>(cos_d.get()),
                static_cast<const float*>(sin_d.get()),
                static_cast<const int32_t*>(start_d.get()), mask_d.get(),
                static_cast<int32_t*>(topk_d.get()), work_d.get(), nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  IndexerRun run;
  run.ring = FromType(Download<uint8_t>(ring_d, ring.bytes.size()), state_type);
  run.pool = FromType(Download<uint8_t>(pool_d, pool.bytes.size()), state_type);
  run.topk =
      Download<int32_t>(topk_d, static_cast<size_t>(s.rows) * s.block_topk);
  return run;
}

// Rounds the inputs the kernel reads in a narrower type, so the reference
// sees what the kernel sees.
void HoldInTypes(IndexerCase& c) {
  c.q = AsType(c.q, c.q_type).held;
  c.k_new = AsType(c.k_new, c.q_type).held;
  if (c.shape.fp16_state) {
    c.ring = AsType(c.ring, kLiteRtNvidiaQsaFloat16).held;
    c.pool = AsType(c.pool, kLiteRtNvidiaQsaFloat16).held;
  }
}

void ExpectClose(const std::vector<float>& got, const std::vector<float>& want,
                 float relative, const std::string& what) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_NEAR(got[i], want[i], relative * (1.0f + std::fabs(want[i])))
        << what << " at " << i;
  }
}

// Checks the GPU's ring and pool against the reference, and its selection
// against the scores of the GPU's own pool (so a last-bit difference in a
// pool value cannot move the comparison).
void CheckIndexer(IndexerCase c, const std::string& what) {
  HoldInTypes(c);
  const IndexerRun run = RunIndexer(c);
  std::vector<float> ring = c.ring;
  std::vector<float> pool = c.pool;
  const auto mask = c.mask.View(c.bool_mask);
  ref::IndexerUpdate(c.shape, c.q, c.k_new, ring, pool, c.norm, c.cos, c.sin,
                     c.start_pos, mask);
  const float state_tolerance = c.shape.fp16_state ? 2e-3f : 2e-5f;
  ExpectClose(run.ring, ring, state_tolerance, what + " ring");
  ExpectClose(run.pool, pool, state_tolerance, what + " pool");
  const ref::IndexerResult scored =
      ref::IndexerScores(c.shape, c.q, run.pool, c.start_pos, mask);
  for (int t = 0; t < c.shape.rows; ++t) {
    std::string why;
    EXPECT_TRUE(ref::IsTopk(
        scored.scores.data() + static_cast<size_t>(t) * scored.bound,
        scored.bound,
        run.topk.data() + static_cast<size_t>(t) * c.shape.block_topk,
        c.shape.block_topk, 2e-5, &why))
        << what << " row " << t << ": " << why;
  }
}

IndexerCase MakeIndexerCase(const ref::IndexerShape& shape, int start_pos,
                            uint32_t seed) {
  IndexerCase c;
  c.shape = shape;
  c.start_pos = start_pos;
  Random random(seed);
  const int dim = shape.index_dim;
  c.q = random.Values(static_cast<size_t>(shape.rows) * shape.index_heads * dim,
                      -1.0f, 1.0f);
  c.k_new = random.Values(static_cast<size_t>(shape.rows) * dim, -1.0f, 1.0f);
  c.ring = random.Values(4 * dim, -1.0f, 1.0f);
  c.pool =
      random.Values(static_cast<size_t>(shape.max_blocks) * dim, -1.0f, 1.0f);
  c.norm = random.Values(dim, 0.5f, 1.5f);
  c.cos.resize(static_cast<size_t>(shape.max_blocks) * shape.rotary_dim);
  c.sin.resize(c.cos.size());
  for (int b = 0; b < shape.max_blocks; ++b) {
    for (int i = 0; i < shape.rotary_dim; ++i) {
      const int pair = i % (shape.rotary_dim / 2);
      const double angle =
          b * 4.0 * std::pow(10000.0, -2.0 * pair / shape.rotary_dim);
      c.cos[static_cast<size_t>(b) * shape.rotary_dim + i] =
          static_cast<float>(std::cos(angle));
      c.sin[static_cast<size_t>(b) * shape.rotary_dim + i] =
          static_cast<float>(std::sin(angle));
    }
  }
  c.mask = HostMask(shape.rows, shape.mask_len);
  c.mask.Causal(std::max(start_pos, 0), shape.rows);
  return c;
}

// The GPU delegate's EndToEndIndexer1DNormWeightRotaryAndInPlaceStateAliasing:
// a decode token completes block 4 (tokens 16..19), five blocks compete for
// two places, and blocks 1 and 3 are identical (a tie).
TEST(QsaIndexerTest, DecodeCompletesBlockAndBreaksTiesToTheLowerBlock) {
  IndexerCase c;
  c.shape.rows = 1;
  c.shape.index_heads = 5;
  c.shape.index_dim = 16;
  c.shape.rotary_dim = 8;
  c.shape.max_blocks = 8;
  c.shape.block_topk = 2;
  c.shape.mask_len = 32;
  c.shape.scale = 1.0f / std::sqrt(16.0f);
  c.start_pos = 19;
  c.q = Pattern(5 * 16, 2);
  c.k_new = Pattern(16, 5);
  c.ring = Pattern(4 * 16, 9);
  c.pool = Pattern(8 * 16, 11);
  for (int d = 0; d < 16; ++d) c.pool[3 * 16 + d] = c.pool[1 * 16 + d];
  c.norm = Pattern(16, 31);
  for (float& w : c.norm) w += 0.8f;
  c.cos.resize(8 * 8);
  c.sin.resize(8 * 8);
  for (int i = 0; i < 64; ++i) {
    c.cos[i] = std::cos(0.13f * (i + 1));
    c.sin[i] = std::sin(0.13f * (i + 1));
  }
  c.mask = HostMask(1, 32);
  for (int t = 0; t <= 19; ++t) c.mask.Set(0, t, true);
  for (bool use_bool : {true, false}) {
    c.bool_mask = use_bool;
    const IndexerRun run = RunIndexer(c);
    std::vector<float> ring = c.ring, pool = c.pool;
    const auto result =
        ref::IndexerUpdate(c.shape, c.q, c.k_new, ring, pool, c.norm, c.cos,
                           c.sin, c.start_pos, c.mask.View(use_bool));
    ExpectClose(run.ring, std::vector<float>(64, 0.0f), 0.0f, "cleared ring");
    ExpectClose(run.pool, pool, 2e-5f, "pool");
    EXPECT_EQ(run.topk, result.topk);
  }
}

// The GPU delegate's PaddedPrefillDoesNotCorruptRingOrBlockPool: eight rows
// at position 0 of which five are real; block 0 completes, the ring keeps
// token 4, block 1 stays as it was.
TEST(QsaIndexerTest, PaddedPrefillLeavesPaddingOutOfRingAndPool) {
  IndexerCase c;
  c.shape.rows = 8;
  c.shape.index_heads = 2;
  c.shape.index_dim = 8;
  c.shape.rotary_dim = 8;
  c.shape.max_blocks = 4;
  c.shape.block_topk = 2;
  c.shape.mask_len = 16;
  c.shape.scale = 0.25f;
  c.q = Pattern(8 * 2 * 8, 1);
  c.k_new = Pattern(8 * 8, 2);
  for (int t = 5; t < 8; ++t) {
    for (int d = 0; d < 8; ++d) c.k_new[t * 8 + d] = 999.0f;
  }
  c.ring.assign(4 * 8, -7.0f);
  c.pool = Pattern(4 * 8, 9);
  c.norm.assign(8, 1.0f);
  c.cos.assign(4 * 8, 1.0f);
  c.sin.assign(4 * 8, 0.0f);
  c.mask = HostMask(8, 16);
  c.mask.Causal(0, 5);
  const IndexerRun run = RunIndexer(c);
  std::vector<float> want_ring(32, 0.0f);
  for (int d = 0; d < 8; ++d) want_ring[d] = c.k_new[4 * 8 + d];
  ExpectClose(run.ring, want_ring, 0.0f, "ring");
  std::vector<float> want_pool = c.pool;
  double square = 0.0;
  std::vector<double> pooled(8);
  for (int d = 0; d < 8; ++d) {
    for (int r = 0; r < 4; ++r) pooled[d] += c.k_new[r * 8 + d] / 4.0;
    square += pooled[d] * pooled[d];
  }
  for (int d = 0; d < 8; ++d) {
    want_pool[d] = static_cast<float>(pooled[d] / std::sqrt(square / 8 + 1e-6));
  }
  ExpectClose(run.pool, want_pool, 2e-5f, "pool");
  CheckIndexer(c, "padded prefill");
}

// The GPU delegate's IndexerShortContextFastPathAndLargePoolTopkMatchesCpu:
// four complete blocks for eight places (every one taken, no scores), then
// 35 for eight.
TEST(QsaIndexerTest, ShortContextTakesEveryBlockAndLongContextSelects) {
  for (int start_pos : {18, 142}) {
    IndexerCase c;
    c.shape.rows = 1;
    c.shape.index_heads = 8;
    c.shape.index_dim = 32;
    c.shape.rotary_dim = 16;
    c.shape.max_blocks = 64;
    c.shape.block_topk = 8;
    c.shape.mask_len = 256;
    c.shape.scale = 1.0f / std::sqrt(32.0f);
    c.start_pos = start_pos;
    c.q = Pattern(8 * 32, 2);
    c.k_new = Pattern(32, 5);
    c.ring = Pattern(4 * 32, 9);
    c.pool = Pattern(64 * 32, 11);
    c.norm.assign(32, 1.0f);
    c.cos.assign(64 * 16, 1.0f);
    c.sin.assign(64 * 16, 0.0f);
    c.mask = HostMask(1, 256);
    for (int t = 0; t <= start_pos; ++t) c.mask.Set(0, t, true);
    const IndexerRun run = RunIndexer(c);
    std::vector<float> ring = c.ring, pool = c.pool;
    const auto result =
        ref::IndexerUpdate(c.shape, c.q, c.k_new, ring, pool, c.norm, c.cos,
                           c.sin, c.start_pos, c.mask.View(true));
    EXPECT_EQ(run.topk, result.topk) << "start_pos " << start_pos;
    if (start_pos == 18) {
      EXPECT_EQ(run.topk, (std::vector<int32_t>{0, 1, 2, 3, -1, -1, -1, -1}));
    }
  }
}

// Every score ties (zero queries: relu(0) everywhere): the lowest blocks win.
// Rows of more than 4,096 blocks select in two stages (a chunk's best, then
// the best of those): ties still go to the lowest blocks, across chunks.
TEST(QsaIndexerTest, TwoStageSelectionKeepsTiesAcrossChunks) {
  ref::IndexerShape shape;
  shape.rows = 2;
  shape.index_heads = 4;
  shape.index_dim = 64;
  shape.rotary_dim = 32;
  shape.max_blocks = 9000;
  shape.block_topk = 300;
  shape.mask_len = 4 * 9000;
  IndexerCase c = MakeIndexerCase(shape, 35990, 8);
  std::fill(c.q.begin(), c.q.end(), 0.0f);
  const IndexerRun run = RunIndexer(c);
  for (int t = 0; t < 2; ++t) {
    for (int i = 0; i < 300; ++i) EXPECT_EQ(run.topk[t * 300 + i], i);
  }
  // Equal scores in two chunks, a few higher ones in the last: the higher
  // ones, then the lowest tied blocks.
  std::fill(c.q.begin(), c.q.end(), 1.0f);
  std::fill(c.pool.begin(), c.pool.end(), 0.5f);
  for (int b : {8000, 8995, 4100}) {
    for (int d = 0; d < 64; ++d)
      c.pool[static_cast<size_t>(b) * 64 + d] = 0.75f;
  }
  const IndexerRun higher = RunIndexer(c);
  for (int t = 0; t < 2; ++t) {
    std::vector<int32_t> want;
    for (int i = 0; i < 297; ++i) want.push_back(i);
    want.insert(want.end(), {4100, 8000, 8995});
    const std::vector<int32_t> got(higher.topk.begin() + t * 300,
                                   higher.topk.begin() + (t + 1) * 300);
    EXPECT_EQ(got, want) << "row " << t;
  }
}

// A step of `rows` rows (1 or 2) over `values.size()` complete blocks whose
// scores are, for every row, in the order of `values` (queries of ones
// against constant pool rows; multiples of 1/4096 below 1 sum exactly, so
// equal values tie exactly). The rows hold `max_blocks` blocks: one more than
// the complete ones when 0.
IndexerCase ScoredBlocks(const std::vector<float>& values, int topk, int rows,
                         int max_blocks = 0) {
  ref::IndexerShape shape;
  shape.rows = rows;
  shape.index_heads = 1;
  shape.index_dim = 16;
  shape.rotary_dim = 8;
  shape.max_blocks =
      max_blocks > 0 ? max_blocks : static_cast<int>(values.size()) + 1;
  shape.block_topk = topk;
  shape.mask_len = 4 * shape.max_blocks;
  IndexerCase c =
      MakeIndexerCase(shape, 4 * static_cast<int>(values.size()), 21);
  std::fill(c.q.begin(), c.q.end(), 1.0f);
  for (size_t b = 0; b < values.size(); ++b) {
    std::fill(c.pool.begin() + b * 16, c.pool.begin() + (b + 1) * 16,
              values[b]);
  }
  return c;
}

// The best `topk` of `values` (ties to the lower index), ascending, padded.
std::vector<int32_t> BestBlocks(const std::vector<float>& values, int topk) {
  std::vector<int32_t> order(values.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int32_t>(i);
  std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    return values[a] > values[b];
  });
  order.resize(std::min<size_t>(order.size(), topk));
  std::sort(order.begin(), order.end());
  order.resize(topk, -1);
  return order;
}

// A step of one row selects from groups of blocks (group t of 1,024 holds
// the blocks t, t + 1024, ...), and rows of 8,193 to 32,768 blocks of a
// longer step from threads that hold the same blocks: both bound the k-th
// largest score from below by the largest scores of the groups, then find it
// among the scores above the bound. Score layouts for each of their paths.
TEST(QsaIndexerTest, RowSelectionPaths) {
  for (int rows : {1, 2}) {
    for (int blocks : {8000, 32767}) {
      const int topk = 512;
      const auto value = [](int m) { return static_cast<float>(m) / 4096.0f; };
      const auto expect = [&](const IndexerCase& c,
                              const std::vector<int32_t>& want,
                              const std::string& what) {
        const IndexerRun run = RunIndexer(c);
        for (int r = 0; r < rows; ++r) {
          const std::vector<int32_t> got(run.topk.begin() + r * topk,
                                         run.topk.begin() + (r + 1) * topk);
          EXPECT_EQ(got, want) << what << ", " << blocks << " blocks, row "
                               << r << " of " << rows;
        }
      };
      const auto check = [&](const std::vector<float>& values,
                             const std::string& what) {
        expect(ScoredBlocks(values, topk, rows), BestBlocks(values, topk),
               what);
      };
      // The bound is the threshold: a few scores above it, the rest tied.
      std::vector<float> values(blocks, value(100));
      for (int i = 0; i < 100; ++i) {
        values[(i * 7919 + 13) % blocks] = value(200 + i);
      }
      check(values, "few above a tie");
      // Ties at the threshold among the scores above the bound: 100
      // distinct, then 600 equal ones for 412 places.
      for (int i = 0; i < 600; ++i) values[(i * 37 + 5) % blocks] = value(150);
      for (int i = 0; i < 100; ++i) {
        values[(i * 7919 + 13) % blocks] = value(200 + i);
      }
      check(values, "ties above the bound");
      // Distinct scores everywhere.
      for (int b = 0; b < blocks; ++b) {
        values[b] = static_cast<float>((b * 40503u) % 65536u) / 65536.0f;
      }
      check(values, "distinct");
      // Fewer candidates than places: most blocks have a hidden key.
      {
        IndexerCase c = ScoredBlocks(values, topk, rows);
        std::vector<int32_t> want;
        for (int b = 0; b < blocks; ++b) {
          if (b % 97 == 0) {
            want.push_back(b);
          } else {
            for (int r = 0; r < rows; ++r) c.mask.Set(r, 4 * b + 1, false);
          }
        }
        want.resize(topk, -1);
        expect(c, want, "hidden");
      }
      // A loose bound: the high scores sit in few groups, whole groups of
      // them, more than a thread holds or gathers.
      std::fill(values.begin(), values.end(), value(100));
      int high = 0;
      for (int b = 0; b < blocks; ++b) {
        if (b % 1024 < (blocks > 8192 ? 94 : 300) && high < 3000) {
          values[b] = value(200 + (++high * 7) % 3001);
        }
      }
      check(values, "many above a loose bound");
    }
  }
}

// The selections of a step of `rows` rows (1 or 2) whose rows hold
// `max_blocks` blocks, for `topk` places, over score layouts that put the
// best blocks where a stage of the selection could lose them: in one of its
// chunks, at the row's end, tied across chunks, among hidden blocks, and in
// contexts much shorter than the rows.
void CheckLongRowSelection(int max_blocks, int topk, int rows) {
  const int blocks = max_blocks - 1;
  // Multiples of 2^-19 below 1: 16 of them sum exactly.
  const auto value = [](uint32_t m) {
    return static_cast<float>(m) / 524288.0f;
  };
  const auto expect = [&](const IndexerCase& c,
                          const std::vector<int32_t>& want,
                          const std::string& what) {
    const IndexerRun run = RunIndexer(c);
    for (int r = 0; r < rows; ++r) {
      const std::vector<int32_t> got(run.topk.begin() + r * topk,
                                     run.topk.begin() + (r + 1) * topk);
      EXPECT_EQ(got, want) << what << ": rows of " << max_blocks
                           << " blocks for " << topk << " places, row " << r
                           << " of " << rows;
    }
  };
  const auto check = [&](const std::vector<float>& values,
                         const std::string& what) {
    expect(ScoredBlocks(values, topk, rows, max_blocks),
           BestBlocks(values, topk), what);
  };
  // Fewer complete blocks than places: every one of them, without scores.
  check(std::vector<float>(100, value(7)), "a short context");
  {
    // One block more than places: all but the lowest.
    std::vector<float> values(topk + 1);
    for (int b = 0; b <= topk; ++b) values[b] = value(1000 + b);
    values[40] = value(1);
    check(values, "one block more than places");
  }
  std::vector<float> values(blocks, value(100));
  check(values, "every score tied");
  // More of the best than places within a few hundred blocks: one chunk of
  // a first stage holds them all.
  const int crowd = blocks / 2 / 8192 * 8192 + 100;
  for (int i = 0; i < topk + 40; ++i) {
    values[crowd + i] = value(200 + (i * 7919u) % 1024u);
  }
  check(values, "the best in one chunk");
  // Half of the best close the row; ties from its start take the rest.
  std::fill(values.begin(), values.end(), value(100));
  for (int i = 0; i < topk / 2; ++i) values[blocks - 1 - i] = value(200 + i);
  check(values, "the best at the end and ties from the start");
  // Ties at the threshold all over the row: 100 distinct scores, then 600
  // equal ones for the other places.
  std::fill(values.begin(), values.end(), value(100));
  for (int i = 0; i < 600; ++i) {
    values[(i * (blocks / 600) + 5) % blocks] = value(150);
  }
  for (int i = 0; i < 100; ++i) {
    values[(i * (blocks / 100) + 13) % blocks] = value(200 + i);
  }
  check(values, "ties at the threshold");
  // Distinct scores everywhere.
  for (int b = 0; b < blocks; ++b) {
    values[b] = value((static_cast<uint32_t>(b) * 40503u) % 524288u);
  }
  check(values, "distinct");
  {
    // Two of three blocks hidden: the best of the others.
    IndexerCase c = ScoredBlocks(values, topk, rows, max_blocks);
    std::vector<float> seen = values;
    for (int b = 0; b < blocks; ++b) {
      if (b % 3 == 0) continue;
      seen[b] = -1.0f;
      for (int r = 0; r < rows; ++r) c.mask.Set(r, 4 * b + 1, false);
    }
    expect(c, BestBlocks(seen, topk), "two of three hidden");
  }
  {
    // Fewer candidates than places: about 100 blocks all over the row.
    IndexerCase c = ScoredBlocks(values, topk, rows, max_blocks);
    std::vector<int32_t> want;
    for (int b = 0; b < blocks; ++b) {
      if (b % (blocks / 100) == 0) {
        want.push_back(b);
      } else {
        for (int r = 0; r < rows; ++r) c.mask.Set(r, 4 * b + 1, false);
      }
    }
    want.resize(topk, -1);
    expect(c, want, "few candidates");
  }
}

// Rows longer than one CTA's registers hold select in two stages: the best of
// each chunk of blocks, then the best of those candidates in one CTA. The
// chunks grow with the row, so that the second stage holds every candidate: a
// row of 2^18 blocks (a context of 2^20 tokens) with 512 places takes 64
// chunks of 4,096 blocks, where 128 chunks of 2,048 would leave the second
// stage twice the candidates it reads. Rows of that context for the fewest
// places that need the larger chunks, of a few blocks more (no multiple of 4,
// and a last chunk of a few blocks), and of twice the context too.
TEST(QsaIndexerTest, LongRowsSelectAmongEveryChunksCandidates) {
  CheckLongRowSelection(1 << 18, 512, 1);
  CheckLongRowSelection(1 << 18, 512, 2);
  CheckLongRowSelection(1 << 18, 257, 2);
  CheckLongRowSelection((1 << 18) + 5, 512, 2);
  CheckLongRowSelection(1 << 19, 512, 2);
}

// Random keys and the queries of several heads at 2^18 blocks, against the
// reference: a step that completes a block.
TEST(QsaIndexerTest, LongRowsMatchTheReference) {
  ref::IndexerShape shape;
  shape.rows = 2;
  shape.index_heads = 8;
  shape.index_dim = 64;
  shape.rotary_dim = 32;
  shape.max_blocks = 1 << 18;
  shape.block_topk = 512;
  shape.mask_len = 4 << 18;
  shape.scale = 1.0f / std::sqrt(64.0f);
  IndexerCase c = MakeIndexerCase(shape, (4 << 18) - 6, 17);
  c.q_type = kLiteRtNvidiaQsaBFloat16;
  CheckIndexer(c, "2^18 blocks");
}

// Rows that neither the registers of one CTA nor the candidates of two
// stages hold select from the scores in memory: more places than a quarter
// of the smallest chunk, or more blocks than the largest chunks leave few
// enough candidates of.
TEST(QsaIndexerTest, LongestRowsSelectFromTheScoresInMemory) {
  CheckLongRowSelection(40000, 513, 2);
  CheckLongRowSelection((1 << 19) + 2, 512, 1);
}

TEST(QsaIndexerTest, AllTiedScoresTakeTheLowestBlocks) {
  ref::IndexerShape shape;
  shape.rows = 2;
  shape.index_heads = 4;
  shape.index_dim = 64;
  shape.rotary_dim = 32;
  shape.max_blocks = 200;
  shape.block_topk = 16;
  shape.mask_len = 800;
  IndexerCase c = MakeIndexerCase(shape, 401, 7);
  std::fill(c.q.begin(), c.q.end(), 0.0f);
  const IndexerRun run = RunIndexer(c);
  for (int t = 0; t < 2; ++t) {
    for (int i = 0; i < 16; ++i) EXPECT_EQ(run.topk[t * 16 + i], i);
  }
}

// Start positions on and off block boundaries, short and long steps,
// completed and cleared rings, fewer blocks than places, both mask kinds,
// every query and state type.
TEST(QsaIndexerTest, RandomStepsMatchTheReference) {
  int seed = 0;
  for (int rows : {1, 2, 3, 4, 5, 8, 13, 64}) {
    for (int start_pos : {0, 1, 3, 4, 5, 7, 37, 250}) {
      ++seed;
      Random random(seed);
      ref::IndexerShape shape;
      shape.rows = rows;
      shape.index_heads = std::vector<int>{1, 4, 8}[seed % 3];
      shape.index_dim = std::vector<int>{16, 64, 128}[(seed / 3) % 3];
      shape.rotary_dim = std::min(shape.index_dim, 8 << (seed % 3));
      shape.max_blocks = 96;
      shape.block_topk = std::vector<int>{4, 16, 64, 512}[seed % 4];
      shape.mask_len = 4 * shape.max_blocks + (seed % 2) * 3;
      shape.scale = 1.0f / std::sqrt(static_cast<float>(shape.index_dim));
      shape.fp16_state = seed % 5 == 0;
      IndexerCase c = MakeIndexerCase(shape, start_pos, seed);
      c.q_type = (seed % 3 == 0)   ? kLiteRtNvidiaQsaFloat32
                 : (seed % 3 == 1) ? kLiteRtNvidiaQsaFloat16
                                   : kLiteRtNvidiaQsaBFloat16;
      c.bool_mask = seed % 2 == 0;
      // Right padding on some chunks.
      const int valid = rows > 2 && seed % 4 == 1 ? rows - 2 : rows;
      c.mask =
          HostMask(rows, shape.mask_len, seed % 3 == 0 ? -INFINITY : -10000.0f);
      c.mask.Causal(start_pos, valid);
      CheckIndexer(c, "rows " + std::to_string(rows) + " start " +
                          std::to_string(start_pos));
    }
  }
}

// A negative start position counts as 0.
TEST(QsaIndexerTest, NegativeStartPositionIsZero) {
  ref::IndexerShape shape;
  shape.rows = 6;
  shape.index_heads = 2;
  shape.index_dim = 16;
  shape.rotary_dim = 16;
  shape.max_blocks = 8;
  shape.block_topk = 2;
  shape.mask_len = 32;
  IndexerCase c = MakeIndexerCase(shape, -5, 3);
  c.mask.Causal(0, 6);
  CheckIndexer(c, "negative start");
}

// The 27B's indexer: 8 heads of 128 dims, 64 rotary dims, 512 blocks of a
// budget of 2,048 tokens; decode, a verify of 4 rows and a 64-row chunk at
// 32k, decode and a verify at the 128k context (decode also with an FP16
// pool and a float mask, on a step that completes a block), and beyond it
// (160k: the selection that does not hold a row's scores in registers; one
// row there scores as a step of several).
TEST(QsaIndexerTest, ModelShapesMatchTheReference) {
  struct Case {
    int max_blocks;
    int rows;
    int start_pos;
    bool fp16_state_and_float_mask;
  };
  for (const Case& shape_case :
       {Case{8192, 1, 30001, false}, Case{8192, 4, 29998, false},
        Case{8192, 64, 4096, false}, Case{32768, 1, 131000, false},
        Case{32768, 4, 130997, false},
        Case{32768, 1, 131067, true}, Case{2048, 1, 8001, true},
        Case{40000, 2, 159990, false}, Case{40000, 1, 159990, false}}) {
    ref::IndexerShape shape;
    shape.rows = shape_case.rows;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = shape_case.max_blocks;
    shape.block_topk = 512;
    shape.mask_len = 4 * shape_case.max_blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    shape.fp16_state = shape_case.fp16_state_and_float_mask;
    IndexerCase c = MakeIndexerCase(shape, shape_case.start_pos, 11);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    c.bool_mask = !shape_case.fp16_state_and_float_mask;
    CheckIndexer(c, "model shape " + std::to_string(shape_case.max_blocks) +
                        " x " + std::to_string(shape_case.rows));
  }
}

// Reproduces [C7]: BF16 queries in the tensor-core prefill path (rows >= 64,
// pos >= 4 * block_topk) must match single-row decode (QsaRowScoreKernel) and
// the FP64 reference across full BF16 dynamic range (including values outside
// FP16 normal range [6.1e-5, 65504]) and long-context top-k boundaries
// (pos = 1024..65536).
TEST(QsaIndexerTest, Bf16PrefillMatchesDecodeAndReference) {
  const auto check_prefill_vs_decode = [&](IndexerCase prefill,
                                           const std::vector<int>& check_rows,
                                           double topk_tol,
                                           const std::string& label) {
    HoldInTypes(prefill);
    const IndexerRun prefill_run = RunIndexer(prefill);
    const auto mask_view = prefill.mask.View(prefill.bool_mask);
    const ref::IndexerResult ref_scored =
        ref::IndexerScores(prefill.shape, prefill.q, prefill_run.pool,
                           prefill.start_pos, mask_view);
    const int topk = prefill.shape.block_topk;
    const int heads = prefill.shape.index_heads;
    const int dim = prefill.shape.index_dim;
    for (int r : check_rows) {
      const std::vector<int32_t> prefill_topk(
          prefill_run.topk.begin() + static_cast<size_t>(r) * topk,
          prefill_run.topk.begin() + static_cast<size_t>(r + 1) * topk);
      std::string why;
      EXPECT_TRUE(ref::IsTopk(
          ref_scored.scores.data() + static_cast<size_t>(r) * ref_scored.bound,
          ref_scored.bound, prefill_topk.data(), topk, topk_tol, &why))
          << label << " row=" << r << " vs FP64 ref: " << why;

      // Single-row decode at the exact same position over the same pool
      // (rows % 4 == 0 so decode does not overwrite completed blocks).
      IndexerCase decode = prefill;
      decode.shape.rows = 1;
      decode.start_pos = prefill.start_pos + r;
      decode.q.assign(
          prefill.q.begin() + static_cast<size_t>(r) * heads * dim,
          prefill.q.begin() + static_cast<size_t>(r + 1) * heads * dim);
      decode.k_new.assign(
          prefill.k_new.begin() + static_cast<size_t>(r) * dim,
          prefill.k_new.begin() + static_cast<size_t>(r + 1) * dim);
      decode.pool = prefill_run.pool;
      decode.mask = HostMask(1, prefill.shape.mask_len);
      decode.mask.Causal(decode.start_pos, 1);
      const IndexerRun decode_run = RunIndexer(decode);
      int mismatches = 0;
      for (int i = 0; i < topk; ++i) {
        if (prefill_topk[i] != decode_run.topk[i]) ++mismatches;
      }
      EXPECT_EQ(mismatches, 0)
          << label << " row=" << r << " prefill vs decode topk mismatches";
    }
  };

  // Case 1: BF16 query dynamic range (outlier > 65504 paired with zero pool
  // entry, and sub-FP16 tiny queries ~2^-20 paired with large pool entries)
  // across both FP32 and FP16 state pools at pos >= 4 * block_topk.
  for (bool fp16_state : {false, true}) {
    ref::IndexerShape shape;
    shape.rows = 64;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = 1200;
    shape.block_topk = 256;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    shape.fp16_state = fp16_state;

    // 1a) Extreme BF16 query outlier (80000.0 > FP16 max 65504) with zero
    // pool coordinates: FP16 conversion produces (+Inf) * 0 = NaN.
    {
      IndexerCase c = MakeIndexerCase(shape, 4096, 601 + (fp16_state ? 1 : 0));
      c.q_type = kLiteRtNvidiaQsaBFloat16;
      for (int r = 0; r < shape.rows; ++r) {
        for (int h = 0; h < shape.index_heads; ++h) {
          c.q[(static_cast<size_t>(r) * shape.index_heads + h) *
              shape.index_dim] = 80000.0f;
        }
      }
      for (int b = 0; b < shape.max_blocks; ++b) {
        c.pool[static_cast<size_t>(b) * shape.index_dim] =
            (b % 3 == 0) ? 0.0f : (b % 2 == 0 ? 1e-4f : -1e-4f);
      }
      check_prefill_vs_decode(
          c, {0, 60}, 1e-5,
          "BF16 outlier fp16_state=" + std::to_string(fp16_state));
    }

    // 1b) Tiny BF16 queries (~2^-22, exact in BF16, heavily truncated/flushed
    // in FP16 subnormals) paired with scaled pool entries so dot products are
    // O(1) and rank-sensitive.
    {
      IndexerCase c = MakeIndexerCase(shape, 4096, 611 + (fp16_state ? 1 : 0));
      c.q_type = kLiteRtNvidiaQsaBFloat16;
      for (float& v : c.q) v *= 1.0f / 4194304.0f;  // ~2^-22
      const float pool_scale = fp16_state ? 32768.0f : 4194304.0f;
      for (float& v : c.pool) v *= pool_scale;
      check_prefill_vs_decode(
          c, {0, 60}, 1e-5,
          "BF16 sub-fp16 query fp16_state=" + std::to_string(fp16_state));
    }
  }

  // Case 2: Long-context parity (pos = 1024, 4096, 65536) with rows = 64
  // prefill vs rows = 1 decode and FP64 reference, including small FP32 pool
  // coordinates (< 2^-14) near rotary zero crossings.
  struct LongCase {
    int max_blocks;
    int block_topk;
    int start_pos;
    bool fp16_state;
  };
  for (const LongCase& lc :
       {LongCase{512, 256, 1024, false}, LongCase{512, 256, 1024, true},
        LongCase{2048, 256, 4096, false}, LongCase{16448, 512, 65472, false},
        LongCase{16448, 512, 65472, true}}) {
    ref::IndexerShape shape;
    shape.rows = 64;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = lc.max_blocks;
    shape.block_topk = lc.block_topk;
    shape.mask_len = 4 * lc.max_blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    shape.fp16_state = lc.fp16_state;

    IndexerCase c = MakeIndexerCase(
        shape, lc.start_pos, 700 + lc.start_pos + (lc.fp16_state ? 1 : 0));
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    check_prefill_vs_decode(c, {0, 60}, 1e-5,
                            "long pos=" + std::to_string(lc.start_pos) +
                                " fp16_state=" + std::to_string(lc.fp16_state));
  }
}

TEST(QsaIndexerTest, ExtendedGroupSelectionPaths) {
  const auto value = [](int m) { return static_cast<float>(m) / 4096.0f; };
  for (int max_blocks : {32769, 40000, 65536}) {
    const int blocks = max_blocks - 1;
    for (int topk : {512, 1280}) {
      const auto expect = [&](const IndexerCase& c,
                              const std::vector<int32_t>& want,
                              const std::string& what) {
        const IndexerRun run = RunIndexer(c);
        EXPECT_EQ(run.topk, want)
            << what << ", max_blocks=" << max_blocks << ", topk=" << topk;
      };
      const auto check = [&](const std::vector<float>& values,
                             const std::string& what) {
        expect(ScoredBlocks(values, topk, /*rows=*/1, max_blocks),
               BestBlocks(values, topk), what);
      };
      // Bound equals threshold: a few scores above it, the rest tied.
      std::vector<float> values(blocks, value(100));
      for (int i = 0; i < 100; ++i) {
        values[(i * 7919 + 13) % blocks] = value(200 + i);
      }
      check(values, "few above a tie");
      // Ties at threshold across groups and slots.
      for (int i = 0; i < topk + 200; ++i) {
        values[(i * 37 + 5) % blocks] = value(150);
      }
      for (int i = 0; i < 100; ++i) {
        values[(i * 7919 + 13) % blocks] = value(200 + i);
      }
      check(values, "ties above bound");
      // Distinct scores everywhere.
      for (int b = 0; b < blocks; ++b) {
        values[b] = static_cast<float>((b * 40503u) % 65536u) / 65536.0f;
      }
      check(values, "distinct");
      if (topk != 512) continue;
      // Fewer candidates than places: most blocks have a hidden key.
      {
        IndexerCase c = ScoredBlocks(values, topk, /*rows=*/1, max_blocks);
        std::vector<int32_t> want;
        for (int b = 0; b < blocks; ++b) {
          if (b % 199 == 0) {
            want.push_back(b);
          } else {
            c.mask.Set(0, 4 * b + 1, false);
          }
        }
        want.resize(topk, -1);
        expect(c, want, "hidden");
      }
      // Loose bound: high scores packed into few of the 2048 groups (>16 slots
      // active per group, exercising more_slots loading).
      std::fill(values.begin(), values.end(), value(100));
      int high = 0;
      for (int b = 0; b < blocks; ++b) {
        if (b % 2048 < 94 && high < 3000) {
          values[b] = value(200 + (++high * 7) % 3001);
        }
      }
      check(values, "many above a loose bound");
      // Short active contexts inside large max_blocks capacity (dense and
      // sparse with most rounds past bound).
      check(std::vector<float>(200, value(42)), "short dense within capacity");
      std::vector<float> short_sparse(1500);
      for (int b = 0; b < 1500; ++b) {
        short_sparse[b] =
            static_cast<float>((b * 2654435761u) >> 16) / 65536.0f;
      }
      check(short_sparse, "short sparse within capacity");
    }
  }
  // All 65,536 blocks tied at score 0 (exercises exact 65,536-tie scan): takes
  // blocks 0..topk-1, including when block_topk > 2048 (rank > 64).
  for (int topk : {512, 2500}) {
    ref::IndexerShape shape;
    shape.rows = 1;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = 65536;
    shape.block_topk = topk;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    shape.fp16_state = true;
    IndexerCase c = MakeIndexerCase(shape, 4 * shape.max_blocks - 1, 71);
    std::fill(c.q.begin(), c.q.end(), 0.0f);
    const IndexerRun run = RunIndexer(c);
    std::vector<int32_t> want(topk);
    for (int i = 0; i < topk; ++i) want[i] = i;
    EXPECT_EQ(run.topk, want) << "all 65536 tied, topk=" << topk;
  }
}

TEST(QsaIndexerTest, ExtendedGroupMatchesReferenceAndMultiRowBitForBit) {
  struct Case {
    int max_blocks;
    int start_pos;
    bool fp16_state;
    bool bool_mask;
  };
  const Case cases[] = {
      {32769, 32768 * 4 + 3, false, true},
      {32769, 32768 * 4 + 1, true, false},
      {40000, 39998 * 4 + 3, true, true},
      {65536, 65534 * 4 + 3, true, true},    // completes block 65534
      {65536, 65534 * 4 + 1, false, false},  // mid-block, float state + mask
      {65536, 1500 * 4 + 3, true, true},     // short active context in 256k cap
  };
  for (const Case& tc : cases) {
    ref::IndexerShape shape;
    shape.rows = 1;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = tc.max_blocks;
    shape.block_topk = 512;
    shape.mask_len = 4 * tc.max_blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    shape.fp16_state = tc.fp16_state;
    IndexerCase single = MakeIndexerCase(shape, tc.start_pos, 37);
    single.q_type = kLiteRtNvidiaQsaBFloat16;
    single.bool_mask = tc.bool_mask;
    const std::string label = "max_blocks=" + std::to_string(tc.max_blocks) +
                              " start_pos=" + std::to_string(tc.start_pos) +
                              " fp16=" + std::to_string(tc.fp16_state);
    CheckIndexer(single, label);

    // Compare the single-row 2048-group path against the 2-row legacy path
    // (row 1 right-padded so ring/pool update and row 0 scoring are identical):
    // topk, ring, and pool must match bit-for-bit.
    IndexerCase multi = single;
    multi.shape.rows = 2;
    multi.q.insert(multi.q.end(), single.q.begin(), single.q.end());
    multi.k_new.insert(multi.k_new.end(), single.k_new.begin(),
                       single.k_new.end());
    multi.mask = HostMask(2, shape.mask_len);
    multi.mask.Causal(tc.start_pos, /*valid=*/1);
    const IndexerRun single_run = RunIndexer(single);
    const IndexerRun multi_run = RunIndexer(multi);
    const std::vector<int32_t> multi_row0(
        multi_run.topk.begin(), multi_run.topk.begin() + shape.block_topk);
    EXPECT_EQ(single_run.topk, multi_row0) << label;
    EXPECT_EQ(single_run.ring, multi_run.ring) << label;
    EXPECT_EQ(single_run.pool, multi_run.pool) << label;
  }

  // Workspace for > 128k 1-row steps must cover both the 2048-group layout and
  // the fallback score+list layout so toggling the env var on a cached engine
  // never under-allocates workspace.
  for (int topk : {64, 512}) {
    LiteRtNvidiaQsaIndexerParams p = {};
    p.rows = 1;
    p.index_heads = 8;
    p.index_dim = 128;
    p.rotary_dim = 64;
    p.max_blocks = 65536;
    p.block_topk = topk;
    p.mask_len = 4 * p.max_blocks;
    p.q_type = kLiteRtNvidiaQsaBFloat16;
    p.state_type = kLiteRtNvidiaQsaFloat16;
    p.mask_type = kLiteRtNvidiaQsaMaskBool;
    const size_t ws = LiteRtNvidiaQsaIndexerWorkspaceBytes(&p);
    constexpr size_t kGroup2048Bytes =
        size_t{2048} * 32 * sizeof(uint32_t) + size_t{2048} * 32;
    const size_t score_bytes =
        static_cast<size_t>(p.max_blocks) * sizeof(float);
    EXPECT_GE(ws, kGroup2048Bytes) << "topk=" << topk;
    EXPECT_GT(ws, score_bytes) << "topk=" << topk;
  }
}

// ---------------------------------------------------------------------------
// The indexer's row model (LiteRtNvidiaLaunchQsaIndexerRows)
// ---------------------------------------------------------------------------

// One slot of a row-model indexer case: its state before the step and its
// committed tokens.
struct SlotState {
  int context = 0;
  std::vector<float> ring, pool;
};

// A decode step of row `row` against a slot's state (updated), as the
// single-sequence reference computes it: its scores and selection.
ref::IndexerResult DecodeRow(const ref::IndexerShape& rows_shape,
                             const IndexerCase& c, int row, int position,
                             std::vector<float>& ring,
                             std::vector<float>& pool) {
  ref::IndexerShape shape = rows_shape;
  shape.rows = 1;
  const int dim = shape.index_dim;
  const std::vector<float> q(
      c.q.begin() + static_cast<size_t>(row) * shape.index_heads * dim,
      c.q.begin() + static_cast<size_t>(row + 1) * shape.index_heads * dim);
  const std::vector<float> k(
      c.k_new.begin() + static_cast<size_t>(row) * dim,
      c.k_new.begin() + static_cast<size_t>(row + 1) * dim);
  HostMask mask(1, shape.mask_len);
  mask.Causal(position, 1);
  return ref::IndexerUpdate(shape, q, k, ring, pool, c.norm, c.cos, c.sin,
                            position, mask.View(true));
}

struct RowsRun {
  std::vector<float> ring, pool;
  std::vector<int32_t> topk;
};

RowsRun RunIndexerRows(const IndexerCase& c,
                       const std::vector<SlotState>& slots,
                       const std::vector<int32_t>& slot_of,
                       const std::vector<int32_t>& context_len,
                       const std::vector<uint64_t>& ancestors, bool score) {
  const auto& s = c.shape;
  const int32_t state_type =
      s.fp16_state ? kLiteRtNvidiaQsaFloat16 : kLiteRtNvidiaQsaFloat32;
  LiteRtNvidiaQsaIndexerParams params = {};
  params.rows = s.rows;
  params.index_heads = s.index_heads;
  params.index_dim = s.index_dim;
  params.rotary_dim = s.rotary_dim;
  params.max_blocks = s.max_blocks;
  params.block_topk = s.block_topk;
  params.q_type = c.q_type;
  params.state_type = state_type;
  params.rms_norm_eps = s.eps;
  params.scale = s.scale;
  std::vector<float> ring, pool;
  for (const auto& slot : slots) {
    ring.insert(ring.end(), slot.ring.begin(), slot.ring.end());
    pool.insert(pool.end(), slot.pool.begin(), slot.pool.end());
  }
  const Typed q = AsType(c.q, c.q_type);
  const Typed k_new = AsType(c.k_new, c.q_type);
  const Typed ring_t = AsType(ring, state_type);
  const Typed pool_t = AsType(pool, state_type);
  Device q_d = Upload(q.bytes), k_d = Upload(k_new.bytes);
  Device ring_d = Upload(ring_t.bytes), pool_d = Upload(pool_t.bytes);
  Device norm_d = Upload(c.norm), cos_d = Upload(c.cos), sin_d = Upload(c.sin);
  Device slot_d = Upload(slot_of), context_d = Upload(context_len);
  Device ancestors_d = Allocate(8);
  LiteRtNvidiaQsaRows rows = {};
  rows.context_len = static_cast<const int32_t*>(context_d.get());
  rows.slot = static_cast<const int32_t*>(slot_d.get());
  if (!ancestors.empty()) {
    ancestors_d = Upload(ancestors);
    rows.ancestors = static_cast<const uint64_t*>(ancestors_d.get());
  }
  EXPECT_TRUE(LiteRtNvidiaQsaIndexerRowsSupports(&params, &rows));
  Device topk_d = Allocate(static_cast<size_t>(s.rows) * s.block_topk * 4);
  Device work_d = Allocate(LiteRtNvidiaQsaIndexerRowsWorkspaceBytes(&params));
  EXPECT_EQ(LiteRtNvidiaLaunchQsaIndexerRows(
                &params, &rows, 4 * s.index_dim,
                static_cast<int64_t>(s.max_blocks) * s.index_dim,
                score ? q_d.get() : nullptr, k_d.get(), ring_d.get(),
                pool_d.get(), static_cast<const float*>(norm_d.get()),
                static_cast<const float*>(cos_d.get()),
                static_cast<const float*>(sin_d.get()),
                score ? static_cast<int32_t*>(topk_d.get()) : nullptr,
                work_d.get(), nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  RowsRun run;
  run.ring =
      FromType(Download<uint8_t>(ring_d, ring_t.bytes.size()), state_type);
  run.pool =
      FromType(Download<uint8_t>(pool_d, pool_t.bytes.size()), state_type);
  if (score) {
    run.topk =
        Download<int32_t>(topk_d, static_cast<size_t>(s.rows) * s.block_topk);
  }
  return run;
}

// A case of `rows` rows with random queries and keys, and `slots` random
// states with the given contexts (the ring holding the incomplete block's
// keys, the pool the complete blocks).
IndexerCase MakeRowsCase(const ref::IndexerShape& shape,
                         std::vector<SlotState>* slots,
                         const std::vector<int>& contexts, uint32_t seed) {
  IndexerCase c = MakeIndexerCase(shape, 0, seed);
  Random random(seed + 1);
  const int dim = shape.index_dim;
  slots->clear();
  for (int context : contexts) {
    SlotState slot;
    slot.context = context;
    slot.ring.assign(4 * dim, 0.0f);
    for (int t = 0; t < context % 4; ++t) {
      for (int d = 0; d < dim; ++d)
        slot.ring[t * dim + d] = random.Uniform(-1, 1);
    }
    slot.pool.assign(static_cast<size_t>(shape.max_blocks) * dim, 0.0f);
    for (int b = 0; b < context / 4; ++b) {
      for (int d = 0; d < dim; ++d) {
        slot.pool[static_cast<size_t>(b) * dim + d] = random.Uniform(-1, 1);
      }
    }
    if (shape.fp16_state) {
      slot.ring = AsType(slot.ring, kLiteRtNvidiaQsaFloat16).held;
      slot.pool = AsType(slot.pool, kLiteRtNvidiaQsaFloat16).held;
    }
    slots->push_back(std::move(slot));
  }
  HoldInTypes(c);
  return c;
}

void ExpectTopk(const ref::IndexerResult& want, const int32_t* got, int k,
                const std::string& what) {
  std::string why;
  EXPECT_TRUE(ref::IsTopk(want.scores.data(), want.bound, got, k, 2e-5, &why))
      << what << ": " << why;
}

void CheckLinearRows(bool fp16_state, int32_t q_type) {
  ref::IndexerShape shape;
  shape.index_heads = 4;
  shape.index_dim = 32;
  shape.rotary_dim = 16;
  shape.max_blocks = 64;
  shape.block_topk = 8;
  shape.mask_len = 256;
  shape.scale = 0.2f;
  shape.fp16_state = fp16_state;
  // Three slots: 3 rows from 41 (completing a block), one row from 99
  // (completing one), 4 rows from 62; and a slot of one row in its dense
  // start.
  const std::vector<int> contexts = {41, 99, 62, 9};
  const std::vector<int32_t> slot_of = {0, 0, 0, 1, 2, 2, 2, 2, 3};
  shape.rows = static_cast<int>(slot_of.size());
  std::vector<SlotState> slots;
  IndexerCase c = MakeRowsCase(shape, &slots, contexts, 77);
  c.q_type = q_type;
  HoldInTypes(c);
  std::vector<int32_t> context_len;
  for (int32_t s : slot_of) context_len.push_back(contexts[s]);
  const RowsRun run = RunIndexerRows(c, slots, slot_of, context_len, {}, true);
  const int dim = shape.index_dim;
  for (int s = 0; s < static_cast<int>(slots.size()); ++s) {
    std::vector<float> ring = slots[s].ring, pool = slots[s].pool;
    int rank = 0;
    for (int r = 0; r < shape.rows; ++r) {
      if (slot_of[r] != s) continue;
      const auto want =
          DecodeRow(shape, c, r, contexts[s] + rank++, ring, pool);
      ExpectTopk(want,
                 run.topk.data() + static_cast<size_t>(r) * shape.block_topk,
                 shape.block_topk, "row " + std::to_string(r));
    }
    const float tolerance = fp16_state ? 2e-3f : 2e-5f;
    ExpectClose(std::vector<float>(run.ring.begin() + s * 4 * dim,
                                   run.ring.begin() + (s + 1) * 4 * dim),
                ring, tolerance, "ring of slot " + std::to_string(s));
    ExpectClose(
        std::vector<float>(
            run.pool.begin() + static_cast<size_t>(s) * shape.max_blocks * dim,
            run.pool.begin() +
                static_cast<size_t>(s + 1) * shape.max_blocks * dim),
        pool, tolerance, "pool of slot " + std::to_string(s));
  }
}

TEST(QsaIndexerTest, RowModelSlotsMatchDecodeStepByStep) {
  CheckLinearRows(/*fp16_state=*/false, kLiteRtNvidiaQsaFloat32);
  CheckLinearRows(/*fp16_state=*/true, kLiteRtNvidiaQsaBFloat16);
}

TEST(QsaIndexerTest, RowModelTreeScoresEachPathThenCommitsOne) {
  ref::IndexerShape shape;
  shape.index_heads = 4;
  shape.index_dim = 32;
  shape.rotary_dim = 16;
  shape.max_blocks = 64;
  shape.block_topk = 8;
  shape.mask_len = 256;
  shape.scale = 0.2f;
  shape.rows = 7;
  // From context 58: 0 is the root (58), 1 and 2 its children (59), 3 under
  // 1 and 4 under 2 (60, completing block 14 along either path), 5 under 4
  // (61), 6 under 3 (61).
  const int parent[7] = {-1, 0, 0, 1, 2, 4, 3};
  const int context = 58;
  std::vector<SlotState> slots;
  IndexerCase c = MakeRowsCase(shape, &slots, {context}, 91);
  std::vector<uint64_t> ancestors(7, 0);
  for (int j = 0; j < 7; ++j) {
    for (int a = j; a >= 0; a = parent[a]) ancestors[j] |= uint64_t{1} << a;
  }
  const std::vector<int32_t> slot_of(7, 0), context_len(7, context);
  const RowsRun run =
      RunIndexerRows(c, slots, slot_of, context_len, ancestors, true);
  // The state stays.
  EXPECT_EQ(run.ring, slots[0].ring);
  EXPECT_EQ(run.pool, slots[0].pool);
  for (int r = 0; r < 7; ++r) {
    std::vector<float> ring = slots[0].ring, pool = slots[0].pool;
    std::vector<int> path;
    for (int a = r; a >= 0; a = parent[a]) path.insert(path.begin(), a);
    ref::IndexerResult want;
    for (size_t i = 0; i < path.size(); ++i) {
      want = DecodeRow(shape, c, path[i], context + static_cast<int>(i), ring,
                       pool);
    }
    ExpectTopk(want,
               run.topk.data() + static_cast<size_t>(r) * shape.block_topk,
               shape.block_topk, "tree row " + std::to_string(r));
  }
  // The path 0, 2, 4, 5 taken: a linear launch over its rows writes them.
  const std::vector<int> taken = {0, 2, 4, 5};
  IndexerCase commit = c;
  commit.shape.rows = static_cast<int>(taken.size());
  commit.k_new.clear();
  const int dim = shape.index_dim;
  for (int r : taken) {
    commit.k_new.insert(commit.k_new.end(), c.k_new.begin() + r * dim,
                        c.k_new.begin() + (r + 1) * dim);
  }
  const RowsRun committed =
      RunIndexerRows(commit, slots, std::vector<int32_t>(taken.size(), 0),
                     std::vector<int32_t>(taken.size(), context), {}, false);
  std::vector<float> ring = slots[0].ring, pool = slots[0].pool;
  for (size_t i = 0; i < taken.size(); ++i) {
    DecodeRow(shape, c, taken[i], context + static_cast<int>(i), ring, pool);
  }
  ExpectClose(committed.ring, ring, 2e-5f, "committed ring");
  ExpectClose(committed.pool, pool, 2e-5f, "committed pool");
}

// Defined in qsa_indexer.cu; declared here rather than qsa_indexer.h so
// modifying the test hook does not recompile sibling CUDA translation units.
extern "C" void LiteRtNvidiaSetQsaIndexerDecodeFast(int32_t enabled);
extern "C" void LiteRtNvidiaSetQsaIndexerSelectStream(int32_t enabled);
extern "C" void LiteRtNvidiaSetQsaIndexerScoreResident(int32_t enabled);

struct ScopedQsaIndexerDecodeFast {
  explicit ScopedQsaIndexerDecodeFast(int32_t enabled) {
    LiteRtNvidiaSetQsaIndexerDecodeFast(enabled);
  }
  ~ScopedQsaIndexerDecodeFast() { LiteRtNvidiaSetQsaIndexerDecodeFast(-1); }
};

struct ScopedQsaIndexerSelectStream {
  explicit ScopedQsaIndexerSelectStream(int32_t enabled) {
    LiteRtNvidiaSetQsaIndexerSelectStream(enabled);
  }
  ~ScopedQsaIndexerSelectStream() { LiteRtNvidiaSetQsaIndexerSelectStream(-1); }
};

struct ScopedQsaIndexerScoreResident {
  explicit ScopedQsaIndexerScoreResident(int32_t enabled) {
    LiteRtNvidiaSetQsaIndexerScoreResident(enabled);
  }
  ~ScopedQsaIndexerScoreResident() {
    LiteRtNvidiaSetQsaIndexerScoreResident(-1);
  }
};

struct ScopedQsaScoreHeadResident {
  explicit ScopedQsaScoreHeadResident(int32_t enabled) {
    LiteRtNvidiaSetQsaScoreHeadResidentForTest(enabled);
  }
  ~ScopedQsaScoreHeadResident() {
    LiteRtNvidiaSetQsaScoreHeadResidentForTest(1);
  }
};

struct ScopedQsaSelectPrefetch {
  explicit ScopedQsaSelectPrefetch(int32_t enabled) {
    LiteRtNvidiaSetQsaSelectPrefetchForTest(enabled);
  }
  ~ScopedQsaSelectPrefetch() { LiteRtNvidiaSetQsaSelectPrefetchForTest(1); }
};

TEST(QsaIndexerTest, SelectInRegistersFastMatchesLegacyBitForBit) {
  ScopedQsaIndexerSelectStream disable_stream(0);
  const auto compare_update = [&](const IndexerCase& c,
                                  const std::string& label, bool check_ref) {
    SCOPED_TRACE(label);
    IndexerRun off_run, on_run;
    {
      ScopedQsaIndexerDecodeFast guard(0);
      off_run = RunIndexer(c);
    }
    {
      ScopedQsaIndexerDecodeFast guard(1);
      on_run = RunIndexer(c);
    }
    ASSERT_EQ(on_run.topk.size(), off_run.topk.size());
    EXPECT_EQ(std::memcmp(on_run.topk.data(), off_run.topk.data(),
                          on_run.topk.size() * sizeof(int32_t)),
              0)
        << label;
    if (check_ref) {
      ScopedQsaIndexerDecodeFast guard(1);
      CheckIndexer(c, label);
    }
  };

  // Single-row 65536-block two-stage selection paths (index_dim > 128 and
  // index_heads > 8 bypass group selection so QsaSelectInRegistersKernel runs).
  for (int topk : {256, 512, 1024}) {
    ref::IndexerShape shape;
    shape.rows = 1;
    shape.index_heads = 12;
    shape.index_dim = 16;
    shape.rotary_dim = 8;
    shape.max_blocks = 65536;
    shape.block_topk = topk;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 1.0f / std::sqrt(16.0f);
    shape.fp16_state = (topk == 512);
    IndexerCase c =
        MakeIndexerCase(shape, 4 * shape.max_blocks - 3, 211 + topk);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    c.bool_mask = (topk != 256);
    compare_update(c, "rows=1 65536 topk=" + std::to_string(topk), true);
  }

  // Non-multiple-of-4 Stage-2 list_len (30 chunks * 257 = 7710 candidates) and
  // 1024-thread Stage-2 selection (512k / 131072 blocks -> 32768 candidates).
  {
    ref::IndexerShape shape;
    shape.rows = 1;
    shape.index_heads = 12;
    shape.index_dim = 16;
    shape.rotary_dim = 8;
    shape.max_blocks = 60000;
    shape.block_topk = 257;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 0.25f;
    IndexerCase c = MakeIndexerCase(shape, 4 * shape.max_blocks - 2, 305);
    compare_update(c, "unaligned list_len=7710", true);
  }
  {
    ref::IndexerShape shape;
    shape.rows = 2;
    shape.index_heads = 1;
    shape.index_dim = 16;
    shape.rotary_dim = 8;
    shape.max_blocks = 32768;
    shape.block_topk = 1024;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 0.25f;
    IndexerCase c = MakeIndexerCase(shape, 4 * shape.max_blocks - 5, 307);
    compare_update(c, "single-stage 32768 topk=1024", true);
  }
  {
    ref::IndexerShape shape;
    shape.rows = 2;
    shape.index_heads = 1;
    shape.index_dim = 16;
    shape.rotary_dim = 8;
    shape.max_blocks = 131072;
    shape.block_topk = 512;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 0.25f;
    IndexerCase c = MakeIndexerCase(shape, 4 * shape.max_blocks - 5, 309);
    compare_update(c, "two-stage 1024-thread 131072 topk=512", true);
  }

  // Edge cases at 65536 blocks (rows=2 -> Stage-1 kKeys=8 + Stage-2 kKeys=32):
  // all tied zeros, short active context (< block_topk), all hidden (valid=0),
  // few above loose bound (0 radix passes), and dense threshold ties.
  {
    const auto value = [](int m) { return static_cast<float>(m) / 4096.0f; };
    constexpr int kBlocks = 65536;
    constexpr int kTopk = 512;
    const auto check_edge = [&](const IndexerCase& c,
                                const std::vector<int32_t>& want,
                                const std::string& what) {
      compare_update(c, what, false);
      ScopedQsaIndexerDecodeFast on(1);
      const IndexerRun run = RunIndexer(c);
      for (int r = 0; r < 2; ++r) {
        const std::vector<int32_t> got(run.topk.begin() + r * kTopk,
                                       run.topk.begin() + (r + 1) * kTopk);
        EXPECT_EQ(got, want) << what << " row=" << r;
      }
    };

    // Short context (< block_topk): empty chunks count == 0 and threshold == 0.
    check_edge(
        ScoredBlocks(std::vector<float>(100, value(7)), kTopk, 2, kBlocks),
        BestBlocks(std::vector<float>(100, value(7)), kTopk), "short 65536");

    // Zero valid candidates (every block hidden).
    {
      IndexerCase c =
          ScoredBlocks(std::vector<float>(100, value(7)), kTopk, 2, kBlocks);
      c.mask.Causal(0, /*valid=*/0);
      check_edge(c, std::vector<int32_t>(kTopk, -1), "zero valid 65536");
    }

    // All 65535 complete blocks tied at 0.0f.
    {
      IndexerCase c = ScoredBlocks(std::vector<float>(kBlocks - 1, 0.0f), kTopk,
                                   2, kBlocks);
      std::fill(c.q.begin(), c.q.end(), 0.0f);
      std::vector<int32_t> want(kTopk);
      for (int i = 0; i < kTopk; ++i) want[i] = i;
      check_edge(c, want, "all zero ties 65536");
    }

    // Few above bound (above <= target -> 0 radix passes) and threshold ties.
    std::vector<float> values(kBlocks - 1, value(100));
    for (int i = 0; i < 120; ++i) {
      values[(i * 7919 + 13) % values.size()] = value(250 + i);
    }
    check_edge(ScoredBlocks(values, kTopk, 2, kBlocks),
               BestBlocks(values, kTopk), "few above bound 65536");
    for (int i = 0; i < 800; ++i) {
      values[(i * 61 + 5) % values.size()] = value(180);
    }
    for (int i = 0; i < 120; ++i) {
      values[(i * 7919 + 13) % values.size()] = value(250 + i);
    }
    check_edge(ScoredBlocks(values, kTopk, 2, kBlocks),
               BestBlocks(values, kTopk), "threshold ties 65536");
  }

  // Row-model single-row 65536-block path always uses two-stage selection.
  for (int topk : {256, 512}) {
    ref::IndexerShape shape;
    shape.rows = 1;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = 65536;
    shape.block_topk = topk;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    std::vector<SlotState> slots;
    IndexerCase c = MakeRowsCase(shape, &slots, {4 * 65535 - 1}, 410 + topk);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    RowsRun off_run, on_run;
    {
      ScopedQsaIndexerDecodeFast guard(0);
      off_run = RunIndexerRows(c, slots, {0}, {slots[0].context}, {}, true);
    }
    {
      ScopedQsaIndexerDecodeFast guard(1);
      on_run = RunIndexerRows(c, slots, {0}, {slots[0].context}, {}, true);
    }
    EXPECT_EQ(std::memcmp(on_run.topk.data(), off_run.topk.data(),
                          on_run.topk.size() * sizeof(int32_t)),
              0)
        << "row_model topk=" << topk;
    std::vector<float> ring = slots[0].ring, pool = slots[0].pool;
    const auto want = DecodeRow(shape, c, 0, slots[0].context, ring, pool);
    ExpectTopk(want, on_run.topk.data(), topk,
               "row_model topk=" + std::to_string(topk));
  }
}

TEST(QsaIndexerTest, SelectStreamMatchesLegacyBitForBit) {
  const auto compare_update = [&](const IndexerCase& c,
                                  const std::string& label, bool check_ref) {
    SCOPED_TRACE(label);
    IndexerRun off_run, on_run;
    {
      ScopedQsaIndexerSelectStream guard(0);
      off_run = RunIndexer(c);
    }
    {
      ScopedQsaIndexerSelectStream guard(1);
      on_run = RunIndexer(c);
    }
    ASSERT_EQ(on_run.topk.size(), off_run.topk.size());
    EXPECT_EQ(std::memcmp(on_run.topk.data(), off_run.topk.data(),
                          on_run.topk.size() * sizeof(int32_t)),
              0)
        << label;
    if (check_ref) {
      ScopedQsaIndexerSelectStream guard(1);
      CheckIndexer(c, label);
    }
  };

  // Workspace size must remain unchanged across toggle for cached engines.
  for (int blocks : {4100, 16384, 32768, 65536}) {
    for (int topk : {1, 256, 257, 512, 1024}) {
      LiteRtNvidiaQsaIndexerParams p = {};
      p.rows = 64;
      p.index_heads = 8;
      p.index_dim = 128;
      p.rotary_dim = 64;
      p.max_blocks = blocks;
      p.block_topk = topk;
      p.mask_len = 4 * blocks;
      p.q_type = kLiteRtNvidiaQsaBFloat16;
      p.state_type = kLiteRtNvidiaQsaFloat16;
      p.mask_type = kLiteRtNvidiaQsaMaskBool;
      p.rms_norm_eps = 1e-6f;
      p.scale = 0.25f;
      size_t ws_off = 0, ws_on = 0;
      size_t rws_off = 0, rws_on = 0;
      {
        ScopedQsaIndexerSelectStream guard(0);
        ws_off = LiteRtNvidiaQsaIndexerWorkspaceBytes(&p);
        rws_off = LiteRtNvidiaQsaIndexerRowsWorkspaceBytes(&p);
      }
      {
        ScopedQsaIndexerSelectStream guard(1);
        ws_on = LiteRtNvidiaQsaIndexerWorkspaceBytes(&p);
        rws_on = LiteRtNvidiaQsaIndexerRowsWorkspaceBytes(&p);
      }
      EXPECT_EQ(ws_on, ws_off);
      EXPECT_EQ(rws_on, rws_off);
    }
  }

  // Broad (max_blocks, block_topk) matrix across 4100..65536 including
  // non-multiples of 4 (4101, 32767) and topk up to 1024.
  const struct ShapeEntry {
    int blocks;
    int topk;
    int rows;
    bool fp16_state;
    bool bool_mask;
  } cases[] = {
      {4100, 1, 2, false, true},     {4101, 256, 2, true, false},
      {8192, 257, 2, false, true},   {16384, 512, 2, true, true},
      {16448, 256, 2, false, false}, {32767, 512, 2, false, true},
      {32768, 512, 2, true, true},   {32768, 1024, 2, false, true},
      {40000, 257, 2, true, true},   {65536, 1, 2, false, true},
      {65536, 256, 2, false, false}, {65536, 257, 2, true, true},
      {65536, 512, 2, true, true},   {65536, 1024, 2, false, true},
  };
  for (size_t idx = 0; idx < sizeof(cases) / sizeof(cases[0]); ++idx) {
    const auto& e = cases[idx];
    ref::IndexerShape shape;
    shape.rows = e.rows;
    shape.index_heads = 2;
    shape.index_dim = 16;
    shape.rotary_dim = 8;
    shape.max_blocks = e.blocks;
    shape.block_topk = e.topk;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 0.25f;
    shape.fp16_state = e.fp16_state;
    IndexerCase c = MakeIndexerCase(shape, 4 * shape.max_blocks - 3,
                                    500 + static_cast<uint32_t>(idx) * 13);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    c.bool_mask = e.bool_mask;
    compare_update(
        c, "B=" + std::to_string(e.blocks) + " K=" + std::to_string(e.topk),
        e.blocks <= 16448 || e.topk == 512);
  }

  // Multi-row prefill chunk (64 rows) at 65,536 blocks.
  {
    ref::IndexerShape shape;
    shape.rows = 64;
    shape.index_heads = 2;
    shape.index_dim = 16;
    shape.rotary_dim = 8;
    shape.max_blocks = 65536;
    shape.block_topk = 512;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 0.25f;
    shape.fp16_state = true;
    IndexerCase c = MakeIndexerCase(shape, 4 * 65500 - 1, 701);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    compare_update(c, "prefill rows=64 B=65536 K=512", false);
  }

  // Edge cases at B=65536: all-tied, all-hidden, shorter-than-K, sparse
  // visible < K, few-above-L, exact-K-above-L, dense ties at L (both Case A
  // and Case B1), negative scores, all-NaN, mixed NaN+zero, and deterministic
  // adversarial overflow rows exercising Case B2.
  {
    const auto value = [](int m) { return static_cast<float>(m) / 4096.0f; };
    constexpr int kBlocks = 65536;
    constexpr int kTopk = 512;
    const auto check_edge = [&](const IndexerCase& c,
                                const std::vector<int32_t>& want,
                                const std::string& what) {
      compare_update(c, what, false);
      ScopedQsaIndexerSelectStream on(1);
      const IndexerRun run = RunIndexer(c);
      for (int r = 0; r < c.shape.rows; ++r) {
        const std::vector<int32_t> got(
            run.topk.begin() + r * c.shape.block_topk,
            run.topk.begin() + (r + 1) * c.shape.block_topk);
        EXPECT_EQ(got, want) << what << " row=" << r;
      }
    };

    // Shorter than K (bound = 100 < 512).
    check_edge(
        ScoredBlocks(std::vector<float>(100, value(7)), kTopk, 2, kBlocks),
        BestBlocks(std::vector<float>(100, value(7)), kTopk),
        "stream short bound<K");

    // Sparse visible blocks < K across full 65,535-block range (Path 1).
    {
      IndexerCase c = ScoredBlocks(std::vector<float>(kBlocks - 1, value(10)),
                                   kTopk, 2, kBlocks);
      std::vector<int32_t> want;
      for (int b = 0; b < kBlocks - 1; ++b) {
        if (b % 700 == 17) {
          want.push_back(b);
        } else {
          for (int r = 0; r < 2; ++r) c.mask.Set(r, 4 * b + 2, false);
        }
      }
      want.resize(kTopk, -1);
      check_edge(c, want, "stream sparse valid<K");
    }

    // All hidden (valid = 0).
    {
      IndexerCase c =
          ScoredBlocks(std::vector<float>(100, value(7)), kTopk, 2, kBlocks);
      c.mask.Causal(0, /*valid=*/0);
      check_edge(c, std::vector<int32_t>(kTopk, -1), "stream all hidden");
    }

    // All 65,535 complete blocks tied at 0.0f.
    {
      IndexerCase c = ScoredBlocks(std::vector<float>(kBlocks - 1, 0.0f), kTopk,
                                   2, kBlocks);
      std::fill(c.q.begin(), c.q.end(), 0.0f);
      std::vector<int32_t> want(kTopk);
      for (int i = 0; i < kTopk; ++i) want[i] = i;
      check_edge(c, want, "stream all zero ties");
    }

    // Dense ties AT L (Case A): 100 strictly above L (including late indices),
    // 20,000 scattered blocks tied at L, rest strictly below L. Lowest block
    // ids among the 20,000 ties at L must win.
    {
      std::vector<float> values(kBlocks - 1, value(50));
      for (int i = 0; i < 20000; ++i) {
        values[(i * 3 + 1) % values.size()] = value(150);
      }
      for (int i = 0; i < 100; ++i) {
        values[values.size() - 1 - i * 17] = value(300 + i);
      }
      check_edge(ScoredBlocks(values, kTopk, 2, kBlocks),
                 BestBlocks(values, kTopk), "stream dense tie at L (Case A)");
    }

    // Exact K (= 512) blocks strictly above L plus 20,000 tied at L (Case A
    // boundary: count_above == target, remaining == 0).
    {
      std::vector<float> values(kBlocks - 1, value(50));
      for (int i = 0; i < 20000; ++i) {
        values[(i * 3 + 2) % values.size()] = value(150);
      }
      // Put all 512 high blocks inside 64 groups (< 512) so L stays value(150).
      int placed = 0;
      for (int b = 0; b < static_cast<int>(values.size()) && placed < kTopk;
           ++b) {
        if ((b % 2048) < 64) {
          values[b] = value(300 + (placed % 100));
          ++placed;
        }
      }
      ASSERT_EQ(placed, kTopk);
      check_edge(ScoredBlocks(values, kTopk, 2, kBlocks),
                 BestBlocks(values, kTopk),
                 "stream exact K above L with ties at L");
    }

    // Dense ties AT L where count_above = 600 > K in 100 groups (Case B1):
    // must discard all 20,000 ties at L and pick lowest 512 of the 600.
    {
      std::vector<float> values(kBlocks - 1, value(50));
      for (int i = 0; i < 20000; ++i) {
        values[(i * 3 + 1) % values.size()] = value(150);
      }
      int placed = 0;
      for (int b = 0; b < static_cast<int>(values.size()) && placed < 600;
           ++b) {
        if ((b % 2048) < 100) {
          values[b] = value(300);
          ++placed;
        }
      }
      ASSERT_EQ(placed, 600);
      check_edge(ScoredBlocks(values, kTopk, 2, kBlocks),
                 BestBlocks(values, kTopk), "stream dense tie at L (Case B1)");
    }

    // Negative scores (scale = -0.25f -> scores in (-1000, 0] > -9999.0f).
    {
      std::vector<float> values(kBlocks - 1);
      for (size_t b = 0; b < values.size(); ++b) {
        values[b] = value(10 + static_cast<int>((b * 40503u) % 2000u));
      }
      IndexerCase c = ScoredBlocks(values, kTopk, 2, kBlocks);
      c.shape.scale = -0.25f;
      std::vector<float> neg_scores(values.size());
      for (size_t b = 0; b < values.size(); ++b) {
        neg_scores[b] = -4.0f * values[b];
      }
      check_edge(c, BestBlocks(neg_scores, kTopk), "stream negative scores");
    }

    // All-NaN scores (scale = quiet_NaN) -> all -1.
    {
      IndexerCase c = ScoredBlocks(std::vector<float>(kBlocks - 1, value(10)),
                                   kTopk, 2, kBlocks);
      c.shape.scale = std::numeric_limits<float>::quiet_NaN();
      check_edge(c, std::vector<int32_t>(kTopk, -1), "stream all NaN");
    }

    // Mixed NaN and 0.0f scores (scale = 0.0f, pool[even] = +Inf -> +Inf*0=NaN,
    // pool[odd] = 1.0f -> 0.0f): skips NaN blocks, takes lowest 512 odd blocks.
    {
      std::vector<float> values(kBlocks - 1, 1.0f);
      const float inf = std::numeric_limits<float>::infinity();
      for (size_t b = 0; b < values.size(); b += 2) values[b] = inf;
      IndexerCase c = ScoredBlocks(values, kTopk, 2, kBlocks);
      c.shape.scale = 0.0f;
      std::vector<int32_t> want(kTopk);
      for (int i = 0; i < kTopk; ++i) want[i] = 2 * i + 1;
      check_edge(c, want, "stream mixed NaN and zero");
    }

    // Deterministic adversarial overflow #1 (Case B2): 128 strided groups hold
    // 4,096 blocks strictly above L = value(100), exceeding the 2,048-entry
    // survivor buffer, with 300 distinct high + 1,200 tied at threshold.
    {
      std::vector<float> values(kBlocks - 1, value(100));
      int high_idx = 0;
      for (int b = 0; b < static_cast<int>(values.size()); ++b) {
        if ((b % 2048) < 128) {
          if (high_idx < 300) {
            values[b] = value(500 + high_idx);
          } else if (high_idx < 1500) {
            values[b] = value(400);
          } else {
            values[b] = value(200 + (high_idx % 150));
          }
          ++high_idx;
        }
      }
      ASSERT_GT(high_idx, 2048);
      check_edge(ScoredBlocks(values, kTopk, 2, kBlocks),
                 BestBlocks(values, kTopk), "stream overflow 4096 with ties");
    }

    // Deterministic adversarial overflow #2 (Case B2 with L == 0): only 200
    // strided groups have valid blocks (6,400 valid blocks total, rest masked
    // hidden) so nonempty_groups = 200 < K = 512 -> L = 0 -> count_above =
    // 6,400 > 2,048.
    {
      std::vector<float> values(kBlocks - 1, value(10));
      int valid_idx = 0;
      for (int b = 0; b < static_cast<int>(values.size()); ++b) {
        if ((b % 2048) < 200) {
          values[b] = value(100 + ((valid_idx * 73) % 400));
          ++valid_idx;
        }
      }
      ASSERT_GT(valid_idx, 2048);
      IndexerCase c = ScoredBlocks(values, kTopk, 2, kBlocks);
      std::vector<float> masked_scores(values.size(), -1e9f);
      for (int b = 0; b < static_cast<int>(values.size()); ++b) {
        if ((b % 2048) < 200) {
          masked_scores[b] = values[b];
        } else {
          for (int r = 0; r < 2; ++r) c.mask.Set(r, 4 * b, false);
        }
      }
      check_edge(c, BestBlocks(masked_scores, kTopk),
                 "stream overflow L=0 few nonempty groups");
    }

    // Deterministic adversarial overflow #3 (Case B2 at K=1024 near 32K
    // survivors): 1,023 groups hold ~32,736 blocks > L, testing 32-bit counts.
    {
      constexpr int kBigTopk = 1024;
      std::vector<float> values(kBlocks - 1, value(50));
      int high_idx = 0;
      for (int b = 0; b < static_cast<int>(values.size()); ++b) {
        if ((b % 2048) < 1023) {
          values[b] = value(100 + ((high_idx * 97) % 800));
          ++high_idx;
        }
      }
      ASSERT_GT(high_idx, 32000);
      check_edge(ScoredBlocks(values, kBigTopk, 2, kBlocks),
                 BestBlocks(values, kBigTopk),
                 "stream overflow K=1024 32k survivors");
    }
  }

  // Row-model batched decode / verify (rows = 1 and 4 at 65,536 blocks).
  for (int rows : {1, 4}) {
    ref::IndexerShape shape;
    shape.rows = rows;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = 65536;
    shape.block_topk = 512;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    std::vector<SlotState> slots;
    const int ctx = 4 * 65534 + 1;
    IndexerCase c = MakeRowsCase(shape, &slots, {ctx}, 810 + rows);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    const std::vector<int32_t> slot_of(rows, 0);
    const std::vector<int32_t> ctx_len(rows, ctx);
    RowsRun off_run, on_run;
    {
      ScopedQsaIndexerSelectStream guard(0);
      off_run = RunIndexerRows(c, slots, slot_of, ctx_len, {}, true);
    }
    {
      ScopedQsaIndexerSelectStream guard(1);
      on_run = RunIndexerRows(c, slots, slot_of, ctx_len, {}, true);
    }
    EXPECT_EQ(std::memcmp(on_run.topk.data(), off_run.topk.data(),
                          on_run.topk.size() * sizeof(int32_t)),
              0)
        << "stream row_model rows=" << rows;
  }
}

TEST(QsaIndexerTest, SelectStreamPrefetchMatchesLegacyBitForBit) {
  const auto compare_prefetch = [&](const IndexerCase& c,
                                    const std::string& label,
                                    const std::vector<int32_t>* exact_want) {
    SCOPED_TRACE(label);
    IndexerRun legacy_run, no_prefetch_run, prefetch_run;
    {
      ScopedQsaIndexerSelectStream stream_off(0);
      legacy_run = RunIndexer(c);
    }
    {
      ScopedQsaIndexerSelectStream stream_on(1);
      ScopedQsaSelectPrefetch pref_off(0);
      no_prefetch_run = RunIndexer(c);
    }
    {
      ScopedQsaIndexerSelectStream stream_on(1);
      ScopedQsaSelectPrefetch pref_on(1);
      prefetch_run = RunIndexer(c);
    }
    ASSERT_EQ(prefetch_run.topk.size(), no_prefetch_run.topk.size());
    ASSERT_EQ(prefetch_run.topk.size(), legacy_run.topk.size());
    const size_t bytes = prefetch_run.topk.size() * sizeof(int32_t);
    EXPECT_EQ(std::memcmp(prefetch_run.topk.data(), no_prefetch_run.topk.data(),
                          bytes),
              0)
        << label << " vs no-prefetch stream";
    EXPECT_EQ(
        std::memcmp(prefetch_run.topk.data(), legacy_run.topk.data(), bytes), 0)
        << label << " vs legacy select";
    if (exact_want != nullptr) {
      for (int r = 0; r < c.shape.rows; ++r) {
        const std::vector<int32_t> got(
            prefetch_run.topk.begin() + r * c.shape.block_topk,
            prefetch_run.topk.begin() + (r + 1) * c.shape.block_topk);
        EXPECT_EQ(got, *exact_want) << label << " row=" << r;
      }
    }
  };

  // Exact stride boundaries: bound in {1, 2047, 2048, 2049, 4095, 4096, 4097,
  // 6145, 65536} with max_blocks = 65536 (aligned4 == true), plus unaligned
  // max_blocks = 4097 (odd rows aligned4 == false).
  for (const int bound : {1, 2047, 2048, 2049, 4095, 4096, 4097, 6145, 65536}) {
    for (const int topk :
         (bound == 1 ? std::vector<int>{1, 512} : std::vector<int>{512})) {
      ref::IndexerShape shape;
      shape.rows = 2;
      shape.index_heads = 2;
      shape.index_dim = 16;
      shape.rotary_dim = 8;
      shape.max_blocks = 65536;
      shape.block_topk = topk;
      shape.mask_len = 4 * shape.max_blocks;
      shape.scale = 0.25f;
      shape.fp16_state = (bound % 2 == 1);
      // (start_pos + rows) / 4 == bound; when bound == max_blocks, clamp hits.
      const int start_pos =
          bound == shape.max_blocks ? (4 * bound - 1) : (4 * bound - 2);
      IndexerCase c = MakeIndexerCase(shape, start_pos, 900 + bound + topk);
      c.q_type = kLiteRtNvidiaQsaFloat16;
      c.bool_mask = true;
      compare_prefetch(c,
                       "aligned bound=" + std::to_string(bound) +
                           " topk=" + std::to_string(topk),
                       nullptr);
    }
  }
  for (const int bound : {1, 2047, 2048, 2049, 4097}) {
    ref::IndexerShape shape;
    shape.rows = 3;
    shape.index_heads = 2;
    shape.index_dim = 16;
    shape.rotary_dim = 8;
    shape.max_blocks = 4097;
    shape.block_topk = 256;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 0.25f;
    shape.fp16_state = true;
    const int start_pos =
        bound == shape.max_blocks ? (4 * bound - 1) : (4 * bound - 3);
    IndexerCase c = MakeIndexerCase(shape, start_pos, 950 + bound);
    c.q_type = kLiteRtNvidiaQsaFloat16;
    c.bool_mask = true;
    compare_prefetch(c, "unaligned4097 bound=" + std::to_string(bound),
                     nullptr);
  }

  // Ties, fewer valid blocks than block_topk, all hidden, and survivor-buffer
  // overflow (Case B2) exercising every pipelined loop inside
  // QsaSelectStreamKernel.
  {
    const auto value = [](int m) { return static_cast<float>(m) / 4096.0f; };
    constexpr int kBlocks = 65536;
    constexpr int kTopk = 512;

    // Fewer valid blocks than block_topk across full 65,536-block span.
    {
      IndexerCase c = ScoredBlocks(std::vector<float>(kBlocks - 1, value(10)),
                                   kTopk, 2, kBlocks);
      std::vector<int32_t> want;
      for (int b = 0; b < kBlocks - 1; ++b) {
        if (b % 500 == 11) {
          want.push_back(b);
        } else {
          for (int r = 0; r < 2; ++r) c.mask.Set(r, 4 * b + 1, false);
        }
      }
      ASSERT_LT(static_cast<int>(want.size()), kTopk);
      ASSERT_GT(want.size(), 100u);
      want.resize(kTopk, -1);
      compare_prefetch(c, "prefetch sparse valid<K", &want);
    }
    // All hidden (valid == 0).
    {
      IndexerCase c =
          ScoredBlocks(std::vector<float>(3000, value(7)), kTopk, 2, kBlocks);
      c.mask.Causal(0, /*valid=*/0);
      const std::vector<int32_t> want(kTopk, -1);
      compare_prefetch(c, "prefetch all hidden", &want);
    }
    // All tied at 0.0f across 65,535 blocks.
    {
      IndexerCase c = ScoredBlocks(std::vector<float>(kBlocks - 1, 0.0f), kTopk,
                                   2, kBlocks);
      std::fill(c.q.begin(), c.q.end(), 0.0f);
      std::vector<int32_t> want(kTopk);
      for (int i = 0; i < kTopk; ++i) want[i] = i;
      compare_prefetch(c, "prefetch all zero ties", &want);
    }
    // Dense ties at L (Case A) and above L (Case B1).
    {
      std::vector<float> values(kBlocks - 1, value(50));
      for (int i = 0; i < 20000; ++i) {
        values[(i * 3 + 1) % values.size()] = value(150);
      }
      for (int i = 0; i < 100; ++i) {
        values[values.size() - 1 - i * 19] = value(300 + i);
      }
      const auto want = BestBlocks(values, kTopk);
      compare_prefetch(ScoredBlocks(values, kTopk, 2, kBlocks),
                       "prefetch ties Case A", &want);
    }
    // Survivor-buffer overflow (Case B2): >2048 blocks strictly above L with
    // ties at the true threshold.
    {
      std::vector<float> values(kBlocks - 1, value(100));
      int high_idx = 0;
      for (int b = 0; b < static_cast<int>(values.size()); ++b) {
        if ((b % 2048) < 128) {
          if (high_idx < 300) {
            values[b] = value(500 + high_idx);
          } else if (high_idx < 1500) {
            values[b] = value(400);
          } else {
            values[b] = value(200 + (high_idx % 150));
          }
          ++high_idx;
        }
      }
      ASSERT_GT(high_idx, 2048);
      const auto want = BestBlocks(values, kTopk);
      compare_prefetch(ScoredBlocks(values, kTopk, 2, kBlocks),
                       "prefetch overflow Case B2", &want);
    }
    // Survivor-buffer overflow with L == 0 (few nonempty groups).
    {
      std::vector<float> values(kBlocks - 1, value(10));
      int valid_idx = 0;
      for (int b = 0; b < static_cast<int>(values.size()); ++b) {
        if ((b % 2048) < 200) {
          values[b] = value(100 + ((valid_idx * 73) % 400));
          ++valid_idx;
        }
      }
      ASSERT_GT(valid_idx, 2048);
      IndexerCase c = ScoredBlocks(values, kTopk, 2, kBlocks);
      std::vector<float> masked_scores(values.size(), -1e9f);
      for (int b = 0; b < static_cast<int>(values.size()); ++b) {
        if ((b % 2048) < 200) {
          masked_scores[b] = values[b];
        } else {
          for (int r = 0; r < 2; ++r) c.mask.Set(r, 4 * b, false);
        }
      }
      const auto want = BestBlocks(masked_scores, kTopk);
      compare_prefetch(c, "prefetch overflow L=0 Case B2", &want);
    }
  }

  // CUDA graph capture (Global + ThreadLocal) + mutated in-place replay.
  {
    ref::IndexerShape s;
    s.rows = 64;
    s.index_heads = 4;
    s.index_dim = 64;
    s.rotary_dim = 32;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 0.125f;
    s.fp16_state = true;
    IndexerCase c1 = MakeIndexerCase(s, 4 * 16001 + 2, 971);
    c1.q_type = kLiteRtNvidiaQsaFloat16;
    c1.bool_mask = true;
    HoldInTypes(c1);
    IndexerCase c2 = MakeIndexerCase(s, 4 * 14003 + 1, 973);
    c2.q_type = kLiteRtNvidiaQsaFloat16;
    c2.bool_mask = true;
    HoldInTypes(c2);

    const Typed q1 = AsType(c1.q, kLiteRtNvidiaQsaFloat16);
    const Typed q2 = AsType(c2.q, kLiteRtNvidiaQsaFloat16);
    const Typed k1 = AsType(c1.k_new, kLiteRtNvidiaQsaFloat16);
    const Typed ring1 = AsType(c1.ring, kLiteRtNvidiaQsaFloat16);
    const Typed pool1 = AsType(c1.pool, kLiteRtNvidiaQsaFloat16);

    LiteRtNvidiaQsaIndexerParams params = {};
    params.rows = s.rows;
    params.index_heads = s.index_heads;
    params.index_dim = s.index_dim;
    params.rotary_dim = s.rotary_dim;
    params.max_blocks = s.max_blocks;
    params.block_topk = s.block_topk;
    params.mask_len = s.mask_len;
    params.q_type = kLiteRtNvidiaQsaFloat16;
    params.state_type = kLiteRtNvidiaQsaFloat16;
    params.mask_type = kLiteRtNvidiaQsaMaskBool;
    params.rms_norm_eps = s.eps;
    params.scale = s.scale;
    const size_t ws_bytes = LiteRtNvidiaQsaIndexerWorkspaceBytes(&params);
    const size_t topk_elems =
        static_cast<size_t>(params.rows) * params.block_topk;

    Device q_d = Upload(q1.bytes), k_d = Upload(k1.bytes);
    Device norm_d = Upload(c1.norm), cos_d = Upload(c1.cos),
           sin_d = Upload(c1.sin);
    Device pos_d = Upload(std::vector<int32_t>{c1.start_pos});
    Device mask_d = Upload(c1.mask.bools);
    Device ring_d = Upload(ring1.bytes), pool_d = Upload(pool1.bytes);
    Device topk_d = Allocate(topk_elems * sizeof(int32_t));
    Device work_d = Allocate(ws_bytes);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    const auto capture_and_replay = [&](cudaStreamCaptureMode cap_mode,
                                        int32_t prefetch, size_t* num_nodes_out,
                                        std::vector<int32_t>* replay1_out,
                                        std::vector<int32_t>* replay2_out) {
      ScopedQsaIndexerSelectStream stream_on(1);
      ScopedQsaSelectPrefetch pref_guard(prefetch);
      ASSERT_EQ(cudaMemcpy(q_d.get(), q1.bytes.data(), q1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pos_d.get(), &c1.start_pos, sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(mask_d.get(), c1.mask.bools.data(),
                           c1.mask.bools.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(ring_d.get(), ring1.bytes.data(), ring1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pool_d.get(), pool1.bytes.data(), pool1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(stream, cap_mode), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchQsaIndexerUpdate(
                    &params, q_d.get(), k_d.get(), ring_d.get(), pool_d.get(),
                    static_cast<const float*>(norm_d.get()),
                    static_cast<const float*>(cos_d.get()),
                    static_cast<const float*>(sin_d.get()),
                    static_cast<const int32_t*>(pos_d.get()), mask_d.get(),
                    static_cast<int32_t*>(topk_d.get()), work_d.get(), stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_NE(graph, nullptr);
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, num_nodes_out), cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      *replay1_out = Download<int32_t>(topk_d, topk_elems);

      ASSERT_EQ(cudaMemcpy(q_d.get(), q2.bytes.data(), q2.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pos_d.get(), &c2.start_pos, sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(mask_d.get(), c2.mask.bools.data(),
                           c2.mask.bools.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(ring_d.get(), ring1.bytes.data(), ring1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pool_d.get(), pool1.bytes.data(), pool1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      *replay2_out = Download<int32_t>(topk_d, topk_elems);

      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
    };

    for (const cudaStreamCaptureMode cap_mode :
         {cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal}) {
      size_t nodes_off = 0, nodes_on = 0;
      std::vector<int32_t> off1, off2, on1, on2;
      capture_and_replay(cap_mode, 0, &nodes_off, &off1, &off2);
      capture_and_replay(cap_mode, 1, &nodes_on, &on1, &on2);
      ASSERT_EQ(on1.size(), topk_elems);
      ASSERT_EQ(on2.size(), topk_elems);
      EXPECT_LE(nodes_on, nodes_off);
      EXPECT_EQ(
          std::memcmp(on1.data(), off1.data(), topk_elems * sizeof(int32_t)),
          0);
      EXPECT_EQ(
          std::memcmp(on2.data(), off2.data(), topk_elems * sizeof(int32_t)),
          0);
      EXPECT_NE(
          std::memcmp(on1.data(), on2.data(), topk_elems * sizeof(int32_t)), 0);
    }
    cudaStreamDestroy(stream);
  }
}

TEST(QsaIndexerTest, ScoreResidentMatchesLegacyScoreWorkspaceBitForBit) {
  constexpr size_t kScoreBytesLimit = size_t{32} << 20;
  const auto compare_scores = [&](IndexerCase c, const std::string& label) {
    SCOPED_TRACE(label);
    HoldInTypes(c);
    const int32_t state_type =
        c.shape.fp16_state ? kLiteRtNvidiaQsaFloat16 : kLiteRtNvidiaQsaFloat32;
    const Typed q = AsType(c.q, c.q_type);
    const Typed k_new = AsType(c.k_new, c.q_type);
    const Typed ring = AsType(c.ring, state_type);
    const Typed pool = AsType(c.pool, state_type);
    Device q_d = Upload(q.bytes), k_d = Upload(k_new.bytes);
    Device norm_d = Upload(c.norm), cos_d = Upload(c.cos),
           sin_d = Upload(c.sin);
    Device pos_d = Upload(std::vector<int32_t>{c.start_pos});
    Device mask_d = c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);

    LiteRtNvidiaQsaIndexerParams params = {};
    params.rows = c.shape.rows;
    params.index_heads = c.shape.index_heads;
    params.index_dim = c.shape.index_dim;
    params.rotary_dim = c.shape.rotary_dim;
    params.max_blocks = c.shape.max_blocks;
    params.block_topk = c.shape.block_topk;
    params.mask_len = c.shape.mask_len;
    params.q_type = c.q_type;
    params.state_type = state_type;
    params.mask_type =
        c.bool_mask ? kLiteRtNvidiaQsaMaskBool : kLiteRtNvidiaQsaMaskFloat;
    params.rms_norm_eps = c.shape.eps;
    params.scale = c.shape.scale;
    ASSERT_TRUE(LiteRtNvidiaQsaIndexerSupports(&params)) << label;

    const size_t ws_bytes = LiteRtNvidiaQsaIndexerWorkspaceBytes(&params);
    ASSERT_GT(ws_bytes, 0u);
    const size_t row_bytes =
        static_cast<size_t>(params.max_blocks) * sizeof(float);
    const size_t chunk_rows =
        std::min<size_t>(std::max<size_t>(1, kScoreBytesLimit / row_bytes),
                         static_cast<size_t>(params.rows));
    const size_t score_bytes = (chunk_rows * row_bytes + 255) / 256 * 256;
    ASSERT_LE(score_bytes, ws_bytes);

    struct Capture {
      std::vector<uint8_t> scores;
      std::vector<int32_t> topk;
    };
    const auto run_mode = [&](int32_t resident) {
      ScopedQsaIndexerScoreResident guard(resident);
      Device ring_d = Upload(ring.bytes), pool_d = Upload(pool.bytes);
      Device topk_d = Allocate(static_cast<size_t>(params.rows) *
                               params.block_topk * sizeof(int32_t));
      Device work_d = Allocate(ws_bytes);
      EXPECT_EQ(cudaMemset(work_d.get(), 0xA5, ws_bytes), cudaSuccess);
      EXPECT_EQ(LiteRtNvidiaLaunchQsaIndexerUpdate(
                    &params, q_d.get(), k_d.get(), ring_d.get(), pool_d.get(),
                    static_cast<const float*>(norm_d.get()),
                    static_cast<const float*>(cos_d.get()),
                    static_cast<const float*>(sin_d.get()),
                    static_cast<const int32_t*>(pos_d.get()), mask_d.get(),
                    static_cast<int32_t*>(topk_d.get()), work_d.get(), nullptr),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Capture out;
      out.scores.resize(score_bytes);
      EXPECT_EQ(cudaMemcpy(out.scores.data(), work_d.get(), score_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      out.topk = Download<int32_t>(
          topk_d, static_cast<size_t>(params.rows) * params.block_topk);
      return out;
    };

    const Capture off = run_mode(0);
    const Capture on = run_mode(1);
    ASSERT_EQ(on.scores.size(), off.scores.size());
    if (std::memcmp(on.scores.data(), off.scores.data(), score_bytes) != 0) {
      const float* a = reinterpret_cast<const float*>(on.scores.data());
      const float* b = reinterpret_cast<const float*>(off.scores.data());
      const size_t n = score_bytes / sizeof(float);
      for (size_t i = 0; i < n; ++i) {
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, a + i, sizeof(uint32_t));
        std::memcpy(&bb, b + i, sizeof(uint32_t));
        if (ba != bb) {
          ADD_FAILURE() << label << " first score diff at row="
                        << (i / params.max_blocks)
                        << " block=" << (i % params.max_blocks)
                        << " on=" << a[i] << " (0x" << std::hex << ba
                        << ") off=" << b[i] << " (0x" << bb << ")" << std::dec;
          break;
        }
      }
    }
    EXPECT_EQ(std::memcmp(on.topk.data(), off.topk.data(),
                          on.topk.size() * sizeof(int32_t)),
              0)
        << label << " topk";
  };

  // All 6 combinations of {FP16, FP32} state x {BF16, FP16, FP32} queries
  // across rows {64, 65, 127, 1024} and {dense, partial last tile, start_pos
  // inside block, non-32-multiple index_dim, float mask, right-padded}.
  const int32_t q_types[] = {kLiteRtNvidiaQsaBFloat16, kLiteRtNvidiaQsaFloat16,
                             kLiteRtNvidiaQsaFloat32};
  for (const bool fp16_state : {true, false}) {
    for (const int32_t q_type : q_types) {
      const std::string tag =
          std::string(fp16_state ? "fp16state" : "fp32state") + "_q" +
          std::to_string(q_type);
      // 1) rows=64, partial last pool tile (205 blocks), start_pos inside block
      //    (pos % 4 == 3), non-32-multiple dim (112).
      {
        ref::IndexerShape s;
        s.rows = 64;
        s.index_heads = 8;
        s.index_dim = 112;
        s.rotary_dim = 64;
        s.max_blocks = 205;
        s.block_topk = 64;
        s.mask_len = 4 * s.max_blocks;
        s.scale = 1.0f / std::sqrt(112.0f);
        s.fp16_state = fp16_state;
        IndexerCase c = MakeIndexerCase(s, 4 * 180 + 3, 101 + q_type);
        c.q_type = q_type;
        c.bool_mask = true;
        compare_scores(c, tag + "_rows64_partial_dim112");
      }
      // 2) rows=65, dense (bound <= block_topk), float additive mask.
      {
        ref::IndexerShape s;
        s.rows = 65;
        s.index_heads = 4;
        s.index_dim = 64;
        s.rotary_dim = 32;
        s.max_blocks = 300;
        s.block_topk = 256;
        s.mask_len = 4 * s.max_blocks;
        s.scale = 0.125f;
        s.fp16_state = fp16_state;
        IndexerCase c = MakeIndexerCase(s, 4 * 120 + 1, 131 + q_type);
        c.q_type = q_type;
        c.bool_mask = false;
        compare_scores(c, tag + "_rows65_dense_floatmask");
      }
      // 3) rows=127, sparse, dim=128, start_pos inside block, right-padded.
      {
        ref::IndexerShape s;
        s.rows = 127;
        s.index_heads = 8;
        s.index_dim = 128;
        s.rotary_dim = 64;
        s.max_blocks = 700;
        s.block_topk = 128;
        s.mask_len = 4 * s.max_blocks;
        s.scale = 1.0f / std::sqrt(128.0f);
        s.fp16_state = fp16_state;
        IndexerCase c = MakeIndexerCase(s, 4 * 513 + 2, 161 + q_type);
        c.q_type = q_type;
        c.mask.Causal(c.start_pos, /*valid=*/91);
        compare_scores(c, tag + "_rows127_dim128_padded");
      }
      // 4) rows=1024, dim=128 (or dim=48 for non-32-multiple check), single
      //    chunk (all 1024 rows in score workspace).
      {
        ref::IndexerShape s;
        s.rows = 1024;
        s.index_heads = 8;
        s.index_dim = (q_type == kLiteRtNvidiaQsaFloat16) ? 48 : 128;
        s.rotary_dim = 32;
        s.max_blocks = 1030;
        s.block_topk = 256;
        s.mask_len = 4 * s.max_blocks;
        s.scale = 1.0f / std::sqrt(static_cast<float>(s.index_dim));
        s.fp16_state = fp16_state;
        IndexerCase c = MakeIndexerCase(s, 4 * 700 + 1, 191 + q_type);
        c.q_type = q_type;
        compare_scores(c, tag + "_rows1024_singlechunk");
      }
    }
  }

  // Non-multiple-of-64 ChunkRows (max_blocks=50000 -> ChunkRows=167, rows=200)
  // verifying CTA row bounds never overrun chunk_rows into the candidate list.
  {
    ref::IndexerShape s;
    s.rows = 200;
    s.index_heads = 4;
    s.index_dim = 64;
    s.rotary_dim = 32;
    s.max_blocks = 50000;
    s.block_topk = 256;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 0.125f;
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 49000 + 2, 223);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    compare_scores(c, "non_multiple_64_chunk_rows_167");
  }

  // Multi-chunk 1024-row prefill at 16,384 blocks (ChunkRows=512, 2 chunks)
  // for both FP16 and FP32 state with BF16 queries.
  for (const bool fp16_state : {true, false}) {
    ref::IndexerShape s;
    s.rows = 1024;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = fp16_state;
    IndexerCase c = MakeIndexerCase(s, 4 * 16100 + 3, 251 + fp16_state);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    compare_scores(c, std::string("rows1024_16384_") +
                          (fp16_state ? "fp16state" : "fp32state"));
  }
}

TEST(QsaIndexerTest, HeadResidentScoresMatchResidentScoresBitForBit) {
  constexpr size_t kScoreBytesLimit = size_t{32} << 20;
  const auto compare_head_resident = [&](IndexerCase c, bool use_mask_rows,
                                         bool poison_mask,
                                         const std::string& label) {
    SCOPED_TRACE(label);
    c.shape.fp16_state = true;
    c.q_type = kLiteRtNvidiaQsaFloat16;
    HoldInTypes(c);
    const Typed q = AsType(c.q, kLiteRtNvidiaQsaFloat16);
    const Typed k_new = AsType(c.k_new, kLiteRtNvidiaQsaFloat16);
    const Typed ring = AsType(c.ring, kLiteRtNvidiaQsaFloat16);
    const Typed pool = AsType(c.pool, kLiteRtNvidiaQsaFloat16);
    Device q_d = Upload(q.bytes), k_d = Upload(k_new.bytes);
    Device norm_d = Upload(c.norm), cos_d = Upload(c.cos),
           sin_d = Upload(c.sin);
    Device pos_d = Upload(std::vector<int32_t>{c.start_pos});
    Device mask_d = c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);

    LiteRtNvidiaQsaIndexerParams params = {};
    params.rows = c.shape.rows;
    params.index_heads = c.shape.index_heads;
    params.index_dim = c.shape.index_dim;
    params.rotary_dim = c.shape.rotary_dim;
    params.max_blocks = c.shape.max_blocks;
    params.block_topk = c.shape.block_topk;
    params.mask_len = c.shape.mask_len;
    params.q_type = kLiteRtNvidiaQsaFloat16;
    params.state_type = kLiteRtNvidiaQsaFloat16;
    params.mask_type =
        c.bool_mask ? kLiteRtNvidiaQsaMaskBool : kLiteRtNvidiaQsaMaskFloat;
    params.rms_norm_eps = c.shape.eps;
    params.scale = c.shape.scale;
    ASSERT_TRUE(LiteRtNvidiaQsaIndexerSupports(&params)) << label;

    Device mr_d;
    Device launch_mask_d =
        c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);
    if (use_mask_rows) {
      mr_d = Allocate(static_cast<size_t>(params.rows) * 4 * sizeof(int32_t));
      ASSERT_EQ(LiteRtNvidiaLaunchQsaMaskRows(
                    params.rows, params.mask_len, params.mask_type,
                    mask_d.get(), static_cast<int32_t*>(mr_d.get()), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      if (poison_mask) {
        const size_t mask_bytes =
            static_cast<size_t>(params.rows) * params.mask_len *
            (c.bool_mask ? sizeof(uint8_t) : sizeof(float));
        ASSERT_EQ(cudaMemset(launch_mask_d.get(), 0xFF, mask_bytes),
                  cudaSuccess);
      }
    }

    const size_t ws_bytes = LiteRtNvidiaQsaIndexerWorkspaceBytes(&params);
    ASSERT_GT(ws_bytes, 0u);
    const size_t row_bytes =
        static_cast<size_t>(params.max_blocks) * sizeof(float);
    const size_t chunk_rows =
        std::min<size_t>(std::max<size_t>(1, kScoreBytesLimit / row_bytes),
                         static_cast<size_t>(params.rows));
    const size_t score_bytes = (chunk_rows * row_bytes + 255) / 256 * 256;
    ASSERT_LE(score_bytes, ws_bytes);

    struct Capture {
      std::vector<uint8_t> scores;
      std::vector<int32_t> topk;
    };
    const auto run_mode = [&](int32_t head_resident) {
      ScopedQsaIndexerScoreResident res_guard(1);
      ScopedQsaScoreHeadResident hr_guard(head_resident);
      Device ring_d = Upload(ring.bytes), pool_d = Upload(pool.bytes);
      Device topk_d = Allocate(static_cast<size_t>(params.rows) *
                               params.block_topk * sizeof(int32_t));
      Device work_d = Allocate(ws_bytes);
      EXPECT_EQ(cudaMemset(work_d.get(), 0xA5, ws_bytes), cudaSuccess);
      EXPECT_EQ(
          LiteRtNvidiaLaunchQsaIndexerUpdateWithMaskRows(
              &params, q_d.get(), k_d.get(), ring_d.get(), pool_d.get(),
              static_cast<const float*>(norm_d.get()),
              static_cast<const float*>(cos_d.get()),
              static_cast<const float*>(sin_d.get()),
              static_cast<const int32_t*>(pos_d.get()), launch_mask_d.get(),
              use_mask_rows ? static_cast<const int32_t*>(mr_d.get()) : nullptr,
              static_cast<int32_t*>(topk_d.get()), work_d.get(), nullptr),
          cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      Capture out;
      out.scores.resize(score_bytes);
      EXPECT_EQ(cudaMemcpy(out.scores.data(), work_d.get(), score_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      out.topk = Download<int32_t>(
          topk_d, static_cast<size_t>(params.rows) * params.block_topk);
      return out;
    };

    const Capture off = run_mode(0);
    const Capture on = run_mode(1);
    ASSERT_EQ(on.scores.size(), off.scores.size());
    if (std::memcmp(on.scores.data(), off.scores.data(), score_bytes) != 0) {
      const float* a = reinterpret_cast<const float*>(on.scores.data());
      const float* b = reinterpret_cast<const float*>(off.scores.data());
      const size_t n = score_bytes / sizeof(float);
      for (size_t i = 0; i < n; ++i) {
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, a + i, sizeof(uint32_t));
        std::memcpy(&bb, b + i, sizeof(uint32_t));
        if (ba != bb) {
          ADD_FAILURE() << label << " first score diff at row="
                        << (i / params.max_blocks)
                        << " block=" << (i % params.max_blocks)
                        << " head_res=" << a[i] << " (0x" << std::hex << ba
                        << ") res=" << b[i] << " (0x" << bb << ")" << std::dec;
          break;
        }
      }
    }
    EXPECT_EQ(std::memcmp(on.topk.data(), off.topk.data(),
                          on.topk.size() * sizeof(int32_t)),
              0)
        << label << " topk";
    // Non-vacuity: verify at least one block was selected.
    bool any_selected = false;
    for (int32_t v : on.topk) {
      if (v >= 0) {
        any_selected = true;
        break;
      }
    }
    EXPECT_TRUE(any_selected) << label << " produced all -1 topk";
  };

  // 1) rows=64, max_blocks=4160, heads=1, dim=32, partial last pool tile
  //    (bound = 4021, 4021 % 64 = 53), bool mask without mask_rows.
  {
    ref::IndexerShape s;
    s.rows = 64;
    s.index_heads = 1;
    s.index_dim = 32;
    s.rotary_dim = 16;
    s.max_blocks = 4160;
    s.block_topk = 256;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(32.0f);
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 4005 + 3, 501);
    c.bool_mask = true;
    compare_head_resident(c, /*use_mask_rows=*/false, /*poison_mask=*/false,
                          "rows64_b4160_h1_d32_bool");
  }
  // 2) rows=65, max_blocks=4160, heads=4, dim=96, partial last row tile
  //    (cta_rows=1) and partial last pool tile (bound=4027, 4027%64=59),
  //    float mask without mask_rows.
  {
    ref::IndexerShape s;
    s.rows = 65;
    s.index_heads = 4;
    s.index_dim = 96;
    s.rotary_dim = 64;
    s.max_blocks = 4160;
    s.block_topk = 256;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(96.0f);
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 4011 + 1, 503);
    c.bool_mask = false;
    compare_head_resident(c, /*use_mask_rows=*/false, /*poison_mask=*/false,
                          "rows65_b4160_h4_d96_float");
  }
  // 3) rows=128, max_blocks=16384, heads=8, dim=128, row_splits=1 (CTA loops
  //    over 2 row tiles reusing pool tile), partial last pool tile
  //    (bound=16132, 16132%64=4), poisoned mask_rows.
  {
    ref::IndexerShape s;
    s.rows = 128;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 16100 + 2, 505);
    c.bool_mask = true;
    compare_head_resident(c, /*use_mask_rows=*/true, /*poison_mask=*/true,
                          "rows128_b16384_h8_d128_mr_poisoned");
  }
  // 4) rows=128, max_blocks=65536, heads=8, dim=128, ChunkRows=128,
  //    row_splits=1, partial last pool tile (bound=65132, 65132%64=44), mixed
  //    interval + non-interval holes with mask_rows.
  {
    ref::IndexerShape s;
    s.rows = 128;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 65536;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 65100 + 3, 507);
    c.bool_mask = true;
    c.mask.Set(3, 4 * 1200 + 1, false);
    c.mask.Set(71, 4 * 65000 + 2, false);
    compare_head_resident(c, /*use_mask_rows=*/true, /*poison_mask=*/false,
                          "rows128_b65536_h8_d128_mr_mixed");
  }
  // 5) rows=1024, max_blocks=4160, heads=4, dim=96, single chunk (all 16 row
  //    tiles in workspace, row_splits=4 -> 4 tiles/CTA), float mask with
  //    poisoned mask_rows.
  {
    ref::IndexerShape s;
    s.rows = 1024;
    s.index_heads = 4;
    s.index_dim = 96;
    s.rotary_dim = 32;
    s.max_blocks = 4160;
    s.block_topk = 256;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(96.0f);
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 3100 + 1, 509);
    c.bool_mask = false;
    compare_head_resident(c, /*use_mask_rows=*/true, /*poison_mask=*/true,
                          "rows1024_b4160_h4_d96_float_mr");
  }
  // 6) rows=1024, max_blocks=16384, heads=8, dim=128, 2 chunks of 512 rows,
  //    row_splits=1 (8 tiles/CTA), partial last pool tile (bound=15256).
  {
    ref::IndexerShape s;
    s.rows = 1024;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 15000 + 3, 511);
    c.bool_mask = true;
    compare_head_resident(c, /*use_mask_rows=*/true, /*poison_mask=*/true,
                          "rows1024_b16384_h8_d128_2chunks");
  }
  // 7) rows=1024, max_blocks=65536, heads=8, dim=128, 8 chunks of 128 rows,
  //    row_splits=1, partial last pool tile (bound=64356).
  {
    ref::IndexerShape s;
    s.rows = 1024;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 65536;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 64100 + 1, 513);
    c.bool_mask = true;
    compare_head_resident(c, /*use_mask_rows=*/true, /*poison_mask=*/true,
                          "rows1024_b65536_h8_d128_8chunks");
  }
  // 8) Dense path (bound <= block_topk) with right-padded rows and float mask,
  //    plus short-context multi-split (max_blocks=1024, row_splits=16) and
  //    non-multiple-of-64 ChunkRows (max_blocks=50000 -> ChunkRows=167).
  {
    ref::IndexerShape s;
    s.rows = 128;
    s.index_heads = 4;
    s.index_dim = 64;
    s.rotary_dim = 32;
    s.max_blocks = 4160;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 0.125f;
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 200 + 3, 515);
    c.bool_mask = false;
    c.mask.Causal(c.start_pos, /*valid=*/90);
    compare_head_resident(c, /*use_mask_rows=*/false, /*poison_mask=*/false,
                          "rows128_dense_padded_float");
  }
  {
    ref::IndexerShape s;
    s.rows = 1024;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 1024;
    s.block_topk = 256;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 600 + 2, 517);
    c.bool_mask = true;
    compare_head_resident(c, /*use_mask_rows=*/true, /*poison_mask=*/true,
                          "rows1024_b1024_short_splits16");
  }
  {
    ref::IndexerShape s;
    s.rows = 200;
    s.index_heads = 4;
    s.index_dim = 64;
    s.rotary_dim = 32;
    s.max_blocks = 50000;
    s.block_topk = 256;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 0.125f;
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 49005 + 2, 519);
    c.bool_mask = true;
    compare_head_resident(c, /*use_mask_rows=*/false, /*poison_mask=*/false,
                          "rows200_b50000_chunkrows167");
  }

  // 9) CUDA graph capture (Global + ThreadLocal) in both modes: node count <=
  //    legacy, replay matches stream bit-for-bit, and mutated in-place replay
  //    matches fresh stream launch.
  {
    ref::IndexerShape s;
    s.rows = 128;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = true;
    IndexerCase c1 = MakeIndexerCase(s, 4 * 16000 + 1, 521);
    c1.q_type = kLiteRtNvidiaQsaFloat16;
    c1.bool_mask = true;
    HoldInTypes(c1);
    IndexerCase c2 = MakeIndexerCase(s, 4 * 15500 + 3, 523);
    c2.q_type = kLiteRtNvidiaQsaFloat16;
    c2.bool_mask = true;
    HoldInTypes(c2);

    const Typed q1 = AsType(c1.q, kLiteRtNvidiaQsaFloat16);
    const Typed q2 = AsType(c2.q, kLiteRtNvidiaQsaFloat16);
    const Typed k1 = AsType(c1.k_new, kLiteRtNvidiaQsaFloat16);
    const Typed ring1 = AsType(c1.ring, kLiteRtNvidiaQsaFloat16);
    const Typed pool1 = AsType(c1.pool, kLiteRtNvidiaQsaFloat16);

    LiteRtNvidiaQsaIndexerParams params = {};
    params.rows = s.rows;
    params.index_heads = s.index_heads;
    params.index_dim = s.index_dim;
    params.rotary_dim = s.rotary_dim;
    params.max_blocks = s.max_blocks;
    params.block_topk = s.block_topk;
    params.mask_len = s.mask_len;
    params.q_type = kLiteRtNvidiaQsaFloat16;
    params.state_type = kLiteRtNvidiaQsaFloat16;
    params.mask_type = kLiteRtNvidiaQsaMaskBool;
    params.rms_norm_eps = s.eps;
    params.scale = s.scale;
    const size_t ws_bytes = LiteRtNvidiaQsaIndexerWorkspaceBytes(&params);
    const size_t topk_elems =
        static_cast<size_t>(params.rows) * params.block_topk;

    Device q_d = Upload(q1.bytes), k_d = Upload(k1.bytes);
    Device norm_d = Upload(c1.norm), cos_d = Upload(c1.cos),
           sin_d = Upload(c1.sin);
    Device pos_d = Upload(std::vector<int32_t>{c1.start_pos});
    Device mask_d = Upload(c1.mask.bools);
    Device mr_d =
        Allocate(static_cast<size_t>(params.rows) * 4 * sizeof(int32_t));
    Device ring_d = Upload(ring1.bytes), pool_d = Upload(pool1.bytes);
    Device topk_d = Allocate(topk_elems * sizeof(int32_t));
    Device work_d = Allocate(ws_bytes);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    const auto capture_and_replay = [&](cudaStreamCaptureMode cap_mode,
                                        int32_t head_resident,
                                        size_t* num_nodes_out,
                                        std::vector<int32_t>* replay1_out,
                                        std::vector<int32_t>* replay2_out) {
      ScopedQsaIndexerScoreResident res_guard(1);
      ScopedQsaScoreHeadResident hr_guard(head_resident);
      ASSERT_EQ(cudaMemcpy(q_d.get(), q1.bytes.data(), q1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pos_d.get(), &c1.start_pos, sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(mask_d.get(), c1.mask.bools.data(),
                           c1.mask.bools.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(ring_d.get(), ring1.bytes.data(), ring1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pool_d.get(), pool1.bytes.data(), pool1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(stream, cap_mode), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchQsaMaskRows(
                    params.rows, params.mask_len, params.mask_type,
                    mask_d.get(), static_cast<int32_t*>(mr_d.get()), stream),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchQsaIndexerUpdateWithMaskRows(
                    &params, q_d.get(), k_d.get(), ring_d.get(), pool_d.get(),
                    static_cast<const float*>(norm_d.get()),
                    static_cast<const float*>(cos_d.get()),
                    static_cast<const float*>(sin_d.get()),
                    static_cast<const int32_t*>(pos_d.get()), mask_d.get(),
                    static_cast<const int32_t*>(mr_d.get()),
                    static_cast<int32_t*>(topk_d.get()), work_d.get(), stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_NE(graph, nullptr);
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, num_nodes_out), cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      *replay1_out = Download<int32_t>(topk_d, topk_elems);

      // Mutate inputs in-place and replay the same graph exec.
      ASSERT_EQ(cudaMemcpy(q_d.get(), q2.bytes.data(), q2.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pos_d.get(), &c2.start_pos, sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(mask_d.get(), c2.mask.bools.data(),
                           c2.mask.bools.size(), cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(ring_d.get(), ring1.bytes.data(), ring1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(pool_d.get(), pool1.bytes.data(), pool1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      *replay2_out = Download<int32_t>(topk_d, topk_elems);

      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
    };

    for (const cudaStreamCaptureMode cap_mode :
         {cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal}) {
      size_t nodes_off = 0, nodes_on = 0;
      std::vector<int32_t> off1, off2, on1, on2;
      capture_and_replay(cap_mode, 0, &nodes_off, &off1, &off2);
      capture_and_replay(cap_mode, 1, &nodes_on, &on1, &on2);
      ASSERT_EQ(on1.size(), topk_elems);
      ASSERT_EQ(off1.size(), topk_elems);
      ASSERT_EQ(on2.size(), topk_elems);
      ASSERT_EQ(off2.size(), topk_elems);
      EXPECT_LE(nodes_on, nodes_off);
      EXPECT_EQ(
          std::memcmp(on1.data(), off1.data(), topk_elems * sizeof(int32_t)),
          0);
      EXPECT_EQ(
          std::memcmp(on2.data(), off2.data(), topk_elems * sizeof(int32_t)),
          0);
      EXPECT_NE(
          std::memcmp(on1.data(), on2.data(), topk_elems * sizeof(int32_t)), 0);
    }
    cudaStreamDestroy(stream);
  }
}

TEST(QsaIndexerTest, HeadResidentMaskPreloadMatchesLegacyBitForBit) {
  constexpr size_t kScoreBytesLimit = size_t{32} << 20;
  const auto compare_case = [&](IndexerCase c, bool use_mask_rows,
                                bool poison_mask, const std::string& label) {
    SCOPED_TRACE(label);
    c.shape.fp16_state = true;
    c.q_type = kLiteRtNvidiaQsaFloat16;
    HoldInTypes(c);
    const Typed q = AsType(c.q, kLiteRtNvidiaQsaFloat16);
    const Typed k_new = AsType(c.k_new, kLiteRtNvidiaQsaFloat16);
    const Typed ring = AsType(c.ring, kLiteRtNvidiaQsaFloat16);
    const Typed pool = AsType(c.pool, kLiteRtNvidiaQsaFloat16);
    Device q_d = Upload(q.bytes), k_d = Upload(k_new.bytes);
    Device norm_d = Upload(c.norm), cos_d = Upload(c.cos),
           sin_d = Upload(c.sin);
    Device pos_d = Upload(std::vector<int32_t>{c.start_pos});
    Device mask_d = c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);

    LiteRtNvidiaQsaIndexerParams params = {};
    params.rows = c.shape.rows;
    params.index_heads = c.shape.index_heads;
    params.index_dim = c.shape.index_dim;
    params.rotary_dim = c.shape.rotary_dim;
    params.max_blocks = c.shape.max_blocks;
    params.block_topk = c.shape.block_topk;
    params.mask_len = c.shape.mask_len;
    params.q_type = kLiteRtNvidiaQsaFloat16;
    params.state_type = kLiteRtNvidiaQsaFloat16;
    params.mask_type =
        c.bool_mask ? kLiteRtNvidiaQsaMaskBool : kLiteRtNvidiaQsaMaskFloat;
    params.rms_norm_eps = c.shape.eps;
    params.scale = c.shape.scale;
    ASSERT_TRUE(LiteRtNvidiaQsaIndexerSupports(&params)) << label;

    Device mr_d;
    Device launch_mask_d =
        c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);
    if (use_mask_rows) {
      mr_d = Allocate(static_cast<size_t>(params.rows) * 4 * sizeof(int32_t));
      ASSERT_EQ(LiteRtNvidiaLaunchQsaMaskRows(
                    params.rows, params.mask_len, params.mask_type,
                    mask_d.get(), static_cast<int32_t*>(mr_d.get()), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      if (poison_mask) {
        const size_t mask_bytes =
            static_cast<size_t>(params.rows) * params.mask_len *
            (c.bool_mask ? sizeof(uint8_t) : sizeof(float));
        ASSERT_EQ(cudaMemset(launch_mask_d.get(), 0xFF, mask_bytes),
                  cudaSuccess);
      }
    }

    const size_t ws_bytes = LiteRtNvidiaQsaIndexerWorkspaceBytes(&params);
    const size_t row_bytes =
        static_cast<size_t>(params.max_blocks) * sizeof(float);
    const size_t chunk_rows =
        std::min<size_t>(std::max<size_t>(1, kScoreBytesLimit / row_bytes),
                         static_cast<size_t>(params.rows));
    const size_t score_bytes = (chunk_rows * row_bytes + 255) / 256 * 256;

    struct RunOut {
      std::vector<uint8_t> scores;
      std::vector<int32_t> topk;
    };
    const auto run_mode = [&](int32_t head_resident, bool pass_mr,
                              const Device& use_mask) {
      ScopedQsaIndexerScoreResident res_guard(1);
      ScopedQsaScoreHeadResident hr_guard(head_resident);
      Device ring_d = Upload(ring.bytes), pool_d = Upload(pool.bytes);
      Device topk_d = Allocate(static_cast<size_t>(params.rows) *
                               params.block_topk * sizeof(int32_t));
      Device work_d = Allocate(ws_bytes);
      EXPECT_EQ(cudaMemset(work_d.get(), 0xA5, ws_bytes), cudaSuccess);
      EXPECT_EQ(LiteRtNvidiaLaunchQsaIndexerUpdateWithMaskRows(
                    &params, q_d.get(), k_d.get(), ring_d.get(), pool_d.get(),
                    static_cast<const float*>(norm_d.get()),
                    static_cast<const float*>(cos_d.get()),
                    static_cast<const float*>(sin_d.get()),
                    static_cast<const int32_t*>(pos_d.get()), use_mask.get(),
                    pass_mr ? static_cast<const int32_t*>(mr_d.get()) : nullptr,
                    static_cast<int32_t*>(topk_d.get()), work_d.get(), nullptr),
                cudaSuccess);
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      RunOut out;
      out.scores.resize(score_bytes);
      EXPECT_EQ(cudaMemcpy(out.scores.data(), work_d.get(), score_bytes,
                           cudaMemcpyDeviceToHost),
                cudaSuccess);
      out.topk = Download<int32_t>(
          topk_d, static_cast<size_t>(params.rows) * params.block_topk);
      return out;
    };

    // Baseline: legacy QsaScoreResidentHalfKernel reading the unpoisoned mask.
    const RunOut ref_out = run_mode(0, /*pass_mr=*/false, mask_d);
    const RunOut got_out = run_mode(1, use_mask_rows, launch_mask_d);
    ASSERT_EQ(got_out.scores.size(), ref_out.scores.size());
    if (std::memcmp(got_out.scores.data(), ref_out.scores.data(),
                    score_bytes) != 0) {
      const float* a = reinterpret_cast<const float*>(got_out.scores.data());
      const float* b = reinterpret_cast<const float*>(ref_out.scores.data());
      const size_t n = score_bytes / sizeof(float);
      for (size_t i = 0; i < n; ++i) {
        uint32_t ba = 0, bb = 0;
        std::memcpy(&ba, a + i, sizeof(uint32_t));
        std::memcpy(&bb, b + i, sizeof(uint32_t));
        if (ba != bb) {
          ADD_FAILURE() << label << " first score diff at row="
                        << (i / params.max_blocks)
                        << " block=" << (i % params.max_blocks)
                        << " got=" << a[i] << " (0x" << std::hex << ba
                        << ") ref=" << b[i] << " (0x" << bb << ")" << std::dec;
          break;
        }
      }
    }
    EXPECT_EQ(std::memcmp(got_out.topk.data(), ref_out.topk.data(),
                          got_out.topk.size() * sizeof(int32_t)),
              0)
        << label << " topk";

    // Non-vacuity: verify both visible scores and hidden sentinels exist.
    const float* sc = reinterpret_cast<const float*>(got_out.scores.data());
    bool any_visible = false, any_hidden = false;
    for (size_t i = 0; i < chunk_rows * params.max_blocks; ++i) {
      if (sc[i] == -1.0e4f) {
        any_hidden = true;
      } else if (sc[i] > -9999.0f) {
        any_visible = true;
      }
    }
    EXPECT_TRUE(any_visible) << label;
    EXPECT_TRUE(any_hidden) << label;
  };

  // 1) Bool mask with arbitrary nonzero bytes (0x01, 0x02, 0x7F, 0x80, 0xFF)
  //    and single-key holes across all 4 positions and all 64 block bit slots,
  //    for both 16-byte aligned and unaligned (+3) mask_len.
  for (const int extra_len : {0, 3}) {
    ref::IndexerShape s;
    s.rows = 129;
    s.index_heads = 4;
    s.index_dim = 64;
    s.rotary_dim = 32;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks + extra_len;
    s.scale = 0.125f;
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 16005 + 2, 601 + extra_len);
    c.bool_mask = true;
    const uint8_t nonzero_vals[] = {0x01u, 0x02u, 0x7Fu, 0x80u, 0xFFu};
    for (int r = 0; r < s.rows; ++r) {
      for (int col = 0; col < s.mask_len; ++col) {
        const size_t idx = static_cast<size_t>(r) * s.mask_len + col;
        if (c.mask.bools[idx] != 0) {
          c.mask.bools[idx] = nonzero_vals[(r + col) % 5];
        }
      }
      // Punch single-key holes in every block bit position (0, 31, 32, 63,
      // etc.) on odd rows and keep even rows as varied intervals (windowed,
      // empty).
      if (r % 2 == 1) {
        for (int tile = 0; tile < 5; ++tile) {
          const int b_base = tile * 64;
          c.mask.Set(r, 4 * (b_base + 0) + (r & 3), false);
          c.mask.Set(r, 4 * (b_base + 31) + ((r + 1) & 3), false);
          c.mask.Set(r, 4 * (b_base + 32) + ((r + 2) & 3), false);
          c.mask.Set(r, 4 * (b_base + 63) + ((r + 3) & 3), false);
          c.mask.Set(r, 4 * (b_base + (r % 64)) + (tile & 3), false);
        }
        // Partial last pool tile holes.
        c.mask.Set(r, 4 * 16000 + (r & 3), false);
        c.mask.Set(r, 4 * 16035 + ((r + 1) & 3), false);
      } else if (r % 6 == 0) {
        // Empty row.
        for (int col = 0; col < s.mask_len; ++col) {
          c.mask.bools[static_cast<size_t>(r) * s.mask_len + col] = 0;
        }
      } else if (r % 6 == 2) {
        // Sliding window with non-4-aligned edges.
        for (int col = 0; col < 257; ++col) {
          c.mask.bools[static_cast<size_t>(r) * s.mask_len + col] = 0;
        }
      }
    }
    compare_case(c, /*use_mask_rows=*/false, /*poison_mask=*/false,
                 "bool_holes_no_mr_extra=" + std::to_string(extra_len));
    compare_case(c, /*use_mask_rows=*/true, /*poison_mask=*/false,
                 "bool_mixed_mr_extra=" + std::to_string(extra_len));
  }

  // 2) Float mask with holes, -0.0f (visible), -0.5f (hidden + non-interval),
  //    NaN (hidden), for both aligned and unaligned (+3) mask_len.
  for (const int extra_len : {0, 3}) {
    ref::IndexerShape s;
    s.rows = 129;
    s.index_heads = 4;
    s.index_dim = 64;
    s.rotary_dim = 32;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks + extra_len;
    s.scale = 0.125f;
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 16005 + 1, 611 + extra_len);
    c.bool_mask = false;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (int r = 0; r < s.rows; ++r) {
      if (r % 2 == 1) {
        // -0.0f must still count as visible (== 0.0f).
        c.mask.floats[static_cast<size_t>(r) * s.mask_len + 4 * 10 + 1] = -0.0f;
        // Single-key holes via -1e9f, -0.5f, and NaN across block bit slots.
        c.mask.floats[static_cast<size_t>(r) * s.mask_len + 4 * 0 + (r & 3)] =
            -1e9f;
        c.mask.floats[static_cast<size_t>(r) * s.mask_len + 4 * 15 +
                      ((r + 1) & 3)] = -0.5f;
        c.mask.floats[static_cast<size_t>(r) * s.mask_len + 4 * 16 +
                      ((r + 2) & 3)] = qnan;
        c.mask.floats[static_cast<size_t>(r) * s.mask_len + 4 * 31 + 3] = -1e9f;
        c.mask.floats[static_cast<size_t>(r) * s.mask_len + 4 * 32 + 0] = -0.5f;
        c.mask.floats[static_cast<size_t>(r) * s.mask_len + 4 * 63 + 2] = qnan;
        c.mask.floats[static_cast<size_t>(r) * s.mask_len + 4 * 16035 + 1] =
            -1e9f;
      } else if (r % 4 == 0) {
        // Non-4-aligned sliding window interval [19, 1003).
        for (int col = 0; col < s.mask_len; ++col) {
          c.mask.floats[static_cast<size_t>(r) * s.mask_len + col] =
              (col >= 19 && col < 1003) ? 0.0f : -1e9f;
        }
      }
    }
    compare_case(c, /*use_mask_rows=*/false, /*poison_mask=*/false,
                 "float_holes_no_mr_extra=" + std::to_string(extra_len));
    compare_case(c, /*use_mask_rows=*/true, /*poison_mask=*/false,
                 "float_mixed_mr_extra=" + std::to_string(extra_len));
  }

  // 3) All-interval poisoned mask (bool & float) with non-4-aligned sliding
  //    window boundaries proving interval rows never read `mask`.
  for (const bool bool_mask : {true, false}) {
    ref::IndexerShape s;
    s.rows = 128;
    s.index_heads = 4;
    s.index_dim = 64;
    s.rotary_dim = 32;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 0.125f;
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 16000 + 3, 621 + bool_mask);
    c.bool_mask = bool_mask;
    c.mask.Causal(c.start_pos, /*valid=*/97, /*window=*/7777);
    compare_case(
        c, /*use_mask_rows=*/true, /*poison_mask=*/true,
        std::string("all_interval_poisoned_bool=") + std::to_string(bool_mask));
  }

  // 4) Dense path (bound <= block_topk) with multi-tile CTAs (rows=130 -> 3
  //    row tiles per CTA with row_splits=1) and holes for both bool and float.
  for (const bool bool_mask : {true, false}) {
    ref::IndexerShape s;
    s.rows = 130;
    s.index_heads = 4;
    s.index_dim = 64;
    s.rotary_dim = 32;
    s.max_blocks = 16384;
    s.block_topk = 512;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 0.125f;
    s.fp16_state = true;
    IndexerCase c = MakeIndexerCase(s, 4 * 150 + 3, 631 + bool_mask);
    c.bool_mask = bool_mask;
    for (int r = 0; r < s.rows; r += 2) {
      c.mask.Set(r, 4 * (r % 140) + (r & 3), false);
    }
    compare_case(
        c, /*use_mask_rows=*/false, /*poison_mask=*/false,
        std::string("dense_multitile_holes_bool=") + std::to_string(bool_mask));
    compare_case(
        c, /*use_mask_rows=*/true, /*poison_mask=*/false,
        std::string("dense_multitile_mr_bool=") + std::to_string(bool_mask));
  }
}

TEST(QsaIndexerTest, MaskRowsIntervalSummaryMatchesDirectMaskBitForBit) {
  // 1) Direct QsaMaskRowsKernel summary verification across BOOL (aligned,
  //    unaligned rows, non-16-multiple length, arbitrary nonzero bytes, empty,
  //    full, causal, windowed, holes, disjoint) and FLOAT (standard, hole,
  //    ambiguous -0.5f disagreeing with DiagonalVisible > -1.0f).
  {
    constexpr int kRows = 8;
    constexpr int kLen = 103;  // non-multiple of 16 -> unaligned odd rows
    std::vector<uint8_t> bools(kRows * kLen, 0);
    // Row 0: empty [0, 0)
    // Row 1: full [0, 103) with arbitrary nonzero byte 0x7F
    for (int c = 0; c < kLen; ++c) bools[1 * kLen + c] = 0x7Fu;
    // Row 2: causal [0, 53)
    for (int c = 0; c < 53; ++c) bools[2 * kLen + c] = 1;
    // Row 3: sliding window [19, 86) (unaligned row + non-4-multiple edges)
    for (int c = 19; c < 86; ++c) bools[3 * kLen + c] = (c & 1) ? 1 : 0x42u;
    // Row 4: single column [102, 103)
    bools[4 * kLen + 102] = 1;
    // Row 5: non-interval with 1 hole inside [10, 70)
    for (int c = 10; c < 70; ++c) bools[5 * kLen + c] = 1;
    bools[5 * kLen + 41] = 0;
    // Row 6: non-interval two disjoint spans [0, 16) U [32, 48)
    for (int c = 0; c < 16; ++c) bools[6 * kLen + c] = 1;
    for (int c = 32; c < 48; ++c) bools[6 * kLen + c] = 1;
    // Row 7: interval spanning across 16-byte tail [80, 103)
    for (int c = 80; c < 103; ++c) bools[7 * kLen + c] = 1;

    Device mask_d = Upload(bools);
    Device out_d = Allocate(kRows * 4 * sizeof(int32_t));
    ASSERT_EQ(LiteRtNvidiaLaunchQsaMaskRows(
                  kRows, kLen, kLiteRtNvidiaQsaMaskBool, mask_d.get(),
                  static_cast<int32_t*>(out_d.get()), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = Download<int32_t>(out_d, kRows * 4);
    const int32_t want[kRows][4] = {
        {0, 0, 1, 0},     {0, 103, 1, 0}, {0, 53, 1, 0}, {19, 86, 1, 0},
        {102, 103, 1, 0}, {10, 70, 0, 0}, {0, 48, 0, 0}, {80, 103, 1, 0},
    };
    for (int r = 0; r < kRows; ++r) {
      for (int j = 0; j < 4; ++j) {
        EXPECT_EQ(got[r * 4 + j], want[r][j]) << "bool row=" << r << " j=" << j;
      }
    }
  }
  {
    constexpr int kRows = 4;
    constexpr int kLen = 65;
    std::vector<float> floats(kRows * kLen, -1e9f);
    // Row 0: interval [5, 42)
    for (int c = 5; c < 42; ++c) floats[0 * kLen + c] = 0.0f;
    // Row 1: empty
    // Row 2: hole at col 20 -> non-interval
    for (int c = 0; c < 40; ++c) floats[2 * kLen + c] = 0.0f;
    floats[2 * kLen + 20] = -1e9f;
    // Row 3: ambiguous entry -0.5f (> -1.0f, != 0.0f) -> must NOT be interval
    for (int c = 0; c < 30; ++c) floats[3 * kLen + c] = 0.0f;
    floats[3 * kLen + 35] = -0.5f;

    Device mask_d = Upload(floats);
    Device out_d = Allocate(kRows * 4 * sizeof(int32_t));
    ASSERT_EQ(LiteRtNvidiaLaunchQsaMaskRows(
                  kRows, kLen, kLiteRtNvidiaQsaMaskFloat, mask_d.get(),
                  static_cast<int32_t*>(out_d.get()), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto got = Download<int32_t>(out_d, kRows * 4);
    EXPECT_EQ(got[0], 5);
    EXPECT_EQ(got[1], 42);
    EXPECT_EQ(got[2], 1);
    EXPECT_EQ(got[4], 0);
    EXPECT_EQ(got[5], 0);
    EXPECT_EQ(got[6], 1);
    EXPECT_EQ(got[10], 0);
    EXPECT_EQ(got[14], 0);
  }

  // 2) Full indexer A/B bit-exact parity (topk, ring, pool, and scores)
  //    comparing direct mask vs QsaMaskRows + WithMaskRows, including a
  //    poisoned-mask non-vacuity check on all-interval batches.
  const auto compare_indexer = [&](IndexerCase c, bool poison_mask,
                                   const std::string& label) {
    SCOPED_TRACE(label);
    HoldInTypes(c);
    const int32_t state_type =
        c.shape.fp16_state ? kLiteRtNvidiaQsaFloat16 : kLiteRtNvidiaQsaFloat32;
    const Typed q = AsType(c.q, c.q_type);
    const Typed k_new = AsType(c.k_new, c.q_type);
    const Typed ring = AsType(c.ring, state_type);
    const Typed pool = AsType(c.pool, state_type);
    Device q_d = Upload(q.bytes), k_d = Upload(k_new.bytes);
    Device norm_d = Upload(c.norm), cos_d = Upload(c.cos),
           sin_d = Upload(c.sin);
    Device pos_d = Upload(std::vector<int32_t>{c.start_pos});
    Device mask_d = c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);

    LiteRtNvidiaQsaIndexerParams params = {};
    params.rows = c.shape.rows;
    params.index_heads = c.shape.index_heads;
    params.index_dim = c.shape.index_dim;
    params.rotary_dim = c.shape.rotary_dim;
    params.max_blocks = c.shape.max_blocks;
    params.block_topk = c.shape.block_topk;
    params.mask_len = c.shape.mask_len;
    params.q_type = c.q_type;
    params.state_type = state_type;
    params.mask_type =
        c.bool_mask ? kLiteRtNvidiaQsaMaskBool : kLiteRtNvidiaQsaMaskFloat;
    params.rms_norm_eps = c.shape.eps;
    params.scale = c.shape.scale;
    ASSERT_TRUE(LiteRtNvidiaQsaIndexerSupports(&params)) << label;

    const size_t ws_bytes = LiteRtNvidiaQsaIndexerWorkspaceBytes(&params);
    const size_t topk_bytes =
        static_cast<size_t>(params.rows) * params.block_topk * sizeof(int32_t);
    Device mr_d =
        Allocate(static_cast<size_t>(params.rows) * 4 * sizeof(int32_t));
    ASSERT_EQ(LiteRtNvidiaLaunchQsaMaskRows(
                  params.rows, params.mask_len, params.mask_type, mask_d.get(),
                  static_cast<int32_t*>(mr_d.get()), nullptr),
              cudaSuccess);

    // Direct mask baseline.
    Device ring0 = Upload(ring.bytes), pool0 = Upload(pool.bytes);
    Device topk0 = Allocate(topk_bytes), ws0 = Allocate(ws_bytes);
    ASSERT_EQ(cudaMemset(ws0.get(), 0xA5, ws_bytes), cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchQsaIndexerUpdate(
                  &params, q_d.get(), k_d.get(), ring0.get(), pool0.get(),
                  static_cast<const float*>(norm_d.get()),
                  static_cast<const float*>(cos_d.get()),
                  static_cast<const float*>(sin_d.get()),
                  static_cast<const int32_t*>(pos_d.get()), mask_d.get(),
                  static_cast<int32_t*>(topk0.get()), ws0.get(), nullptr),
              cudaSuccess);

    // Optionally overwrite the dense mask buffer with inverted/garbage bytes
    // AFTER QsaMaskRowsKernel ran, proving interval rows never read `mask`.
    Device mask_for_mr =
        c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);
    if (poison_mask) {
      const size_t mask_bytes = static_cast<size_t>(params.rows) *
                                params.mask_len *
                                (c.bool_mask ? sizeof(uint8_t) : sizeof(float));
      ASSERT_EQ(cudaMemset(mask_for_mr.get(), 0xFF, mask_bytes), cudaSuccess);
    }

    Device ring1 = Upload(ring.bytes), pool1 = Upload(pool.bytes);
    Device topk1 = Allocate(topk_bytes), ws1 = Allocate(ws_bytes);
    ASSERT_EQ(cudaMemset(ws1.get(), 0xA5, ws_bytes), cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchQsaIndexerUpdateWithMaskRows(
                  &params, q_d.get(), k_d.get(), ring1.get(), pool1.get(),
                  static_cast<const float*>(norm_d.get()),
                  static_cast<const float*>(cos_d.get()),
                  static_cast<const float*>(sin_d.get()),
                  static_cast<const int32_t*>(pos_d.get()), mask_for_mr.get(),
                  static_cast<const int32_t*>(mr_d.get()),
                  static_cast<int32_t*>(topk1.get()), ws1.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_topk0 = Download<uint8_t>(topk0, topk_bytes);
    const auto got_topk1 = Download<uint8_t>(topk1, topk_bytes);
    EXPECT_EQ(std::memcmp(got_topk0.data(), got_topk1.data(), topk_bytes), 0)
        << label << " topk";
    const auto got_ring0 = Download<uint8_t>(ring0, ring.bytes.size());
    const auto got_ring1 = Download<uint8_t>(ring1, ring.bytes.size());
    EXPECT_EQ(
        std::memcmp(got_ring0.data(), got_ring1.data(), ring.bytes.size()), 0)
        << label << " ring";
    const auto got_pool0 = Download<uint8_t>(pool0, pool.bytes.size());
    const auto got_pool1 = Download<uint8_t>(pool1, pool.bytes.size());
    EXPECT_EQ(
        std::memcmp(got_pool0.data(), got_pool1.data(), pool.bytes.size()), 0)
        << label << " pool";
  };

  // Single-row decode (QsaRowScoreKernel + QsaSelectGroupsKernel): causal
  // (poisoned), windowed (poisoned), empty (poisoned), and non-interval.
  for (const int mode : {0, 1, 2, 3}) {
    ref::IndexerShape s;
    s.rows = 1;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 2048;
    s.block_topk = 256;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = (mode % 2 == 0);
    IndexerCase c = MakeIndexerCase(s, 4 * 1500 + 2, 310 + mode);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    if (mode == 1) {
      c.mask.Causal(c.start_pos, 1, /*window=*/1234);
    } else if (mode == 2) {
      c.mask.Causal(c.start_pos, /*valid=*/0);
    } else if (mode == 3) {
      c.mask.Set(0, 500, false);
      c.mask.Set(0, 1235, false);
    }
    compare_indexer(c, /*poison_mask=*/mode != 3,
                    "decode_mode=" + std::to_string(mode));
  }

  // Prefill (rows = 64): all-interval (causal + right-padded + windowed,
  // poisoned mask!) and mixed interval + deliberately non-interval rows.
  for (const bool bool_mask : {true, false}) {
    ref::IndexerShape s;
    s.rows = 64;
    s.index_heads = 8;
    s.index_dim = 128;
    s.rotary_dim = 64;
    s.max_blocks = 1200;
    s.block_topk = 256;
    s.mask_len = 4 * s.max_blocks;
    s.scale = 1.0f / std::sqrt(128.0f);
    s.fp16_state = bool_mask;

    // All-interval with causal + windowed + right-padded trailing empty rows.
    IndexerCase c_int = MakeIndexerCase(s, 4 * 900 + 1, 330 + bool_mask);
    c_int.q_type = kLiteRtNvidiaQsaBFloat16;
    c_int.bool_mask = bool_mask;
    c_int.mask.Causal(c_int.start_pos, /*valid=*/48, /*window=*/1777);
    compare_indexer(c_int, /*poison_mask=*/true,
                    std::string("prefill_all_interval_poisoned_bool=") +
                        std::to_string(bool_mask));

    // Mixed batch: most rows interval, rows 3/17/45 have holes/disjoint spans,
    // and for float mask row 50 has an ambiguous -0.5f diagonal entry.
    IndexerCase c_mix = c_int;
    c_mix.mask.Set(3, 4 * 600 + 2, false);
    c_mix.mask.Set(17, 4 * 700 + 0, false);
    c_mix.mask.Set(45, 4 * 800 + 3, false);
    if (!bool_mask) {
      c_mix.mask.floats[50 * s.mask_len + c_mix.start_pos + 50] = -0.5f;
    }
    compare_indexer(c_mix, /*poison_mask=*/false,
                    std::string("prefill_mixed_fallback_bool=") +
                        std::to_string(bool_mask));
  }
}

TEST(QsaIndexerTest, TimesTwoStageSelectShapes) {
  if (std::getenv("QSA_INDEXER_TIMING") == nullptr) {
    GTEST_SKIP() << "Set QSA_INDEXER_TIMING=1 on a GPU.";
  }
  for (int rows : {1, 4}) {
    ref::IndexerShape shape;
    shape.rows = rows;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = 65536;
    shape.block_topk = 512;
    shape.mask_len = 4 * shape.max_blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    std::vector<SlotState> slots;
    std::vector<int32_t> slot_of(rows, 0);
    std::vector<int32_t> ctx_len(rows, 4 * 65534 + 1);
    IndexerCase c = MakeRowsCase(shape, &slots, {ctx_len[0]}, 991 + rows);
    HoldInTypes(c);
    const Typed q = AsType(c.q, kLiteRtNvidiaQsaBFloat16);
    const Typed k_new = AsType(c.k_new, kLiteRtNvidiaQsaBFloat16);
    Device q_d = Upload(q.bytes), k_d = Upload(k_new.bytes);
    Device ring_d = Upload(slots[0].ring), pool_d = Upload(slots[0].pool);
    Device norm_d = Upload(c.norm), cos_d = Upload(c.cos),
           sin_d = Upload(c.sin);
    Device slot_d = Upload(slot_of), ctx_d = Upload(ctx_len);
    LiteRtNvidiaQsaIndexerParams params = {};
    params.rows = rows;
    params.index_heads = shape.index_heads;
    params.index_dim = shape.index_dim;
    params.rotary_dim = shape.rotary_dim;
    params.max_blocks = shape.max_blocks;
    params.block_topk = shape.block_topk;
    params.q_type = kLiteRtNvidiaQsaBFloat16;
    params.state_type = kLiteRtNvidiaQsaFloat32;
    params.rms_norm_eps = shape.eps;
    params.scale = shape.scale;
    LiteRtNvidiaQsaRows row_model = {};
    row_model.context_len = static_cast<const int32_t*>(ctx_d.get());
    row_model.slot = static_cast<const int32_t*>(slot_d.get());
    Device topk_d = Allocate(static_cast<size_t>(rows) * 512 * sizeof(int32_t));
    Device work_d = Allocate(LiteRtNvidiaQsaIndexerRowsWorkspaceBytes(&params));
    for (const int32_t stream_mode : {0, 1}) {
      ScopedQsaIndexerSelectStream stream_guard(stream_mode);
      for (const int32_t mode : {0, 1}) {
        if (stream_mode == 1 && mode == 0) continue;
        ScopedQsaIndexerDecodeFast guard(mode);
        const auto launch = [&]() {
          return LiteRtNvidiaLaunchQsaIndexerRows(
              &params, &row_model, 4 * shape.index_dim,
              static_cast<int64_t>(shape.max_blocks) * shape.index_dim,
              q_d.get(), k_d.get(), ring_d.get(), pool_d.get(),
              static_cast<const float*>(norm_d.get()),
              static_cast<const float*>(cos_d.get()),
              static_cast<const float*>(sin_d.get()),
              static_cast<int32_t*>(topk_d.get()), work_d.get(), nullptr);
        };
        ASSERT_EQ(launch(), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        constexpr int kIters = 50;
        cudaEventRecord(start);
        for (int i = 0; i < kIters; ++i) ASSERT_EQ(launch(), cudaSuccess);
        cudaEventRecord(stop);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        std::printf("QsaRows 65536 rows=%d stream=%d fast=%d  %7.2f us\n", rows,
                    stream_mode, mode, ms * 1000.0f / kIters);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
      }
    }
  }

  // Prefill indexer timing across 64k / 128k / 256k context capacities.
  for (const int blocks : {16384, 32768, 65536}) {
    ref::IndexerShape shape;
    shape.rows = 1024;
    shape.index_heads = 8;
    shape.index_dim = 128;
    shape.rotary_dim = 64;
    shape.max_blocks = blocks;
    shape.block_topk = 512;
    shape.mask_len = 4 * blocks;
    shape.scale = 1.0f / std::sqrt(128.0f);
    shape.fp16_state = true;
    IndexerCase c = MakeIndexerCase(shape, 4 * blocks - 1028, 999 + blocks);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    HoldInTypes(c);
    const Typed q = AsType(c.q, kLiteRtNvidiaQsaBFloat16);
    const Typed k_new = AsType(c.k_new, kLiteRtNvidiaQsaBFloat16);
    const Typed ring = AsType(c.ring, kLiteRtNvidiaQsaFloat16);
    const Typed pool = AsType(c.pool, kLiteRtNvidiaQsaFloat16);
    Device q_d = Upload(q.bytes), k_d = Upload(k_new.bytes);
    Device ring_d = Upload(ring.bytes), pool_d = Upload(pool.bytes);
    Device norm_d = Upload(c.norm), cos_d = Upload(c.cos),
           sin_d = Upload(c.sin);
    Device pos_d = Upload(std::vector<int32_t>{c.start_pos});
    Device mask_d = Upload(c.mask.bools);
    LiteRtNvidiaQsaIndexerParams params = {};
    params.rows = shape.rows;
    params.index_heads = shape.index_heads;
    params.index_dim = shape.index_dim;
    params.rotary_dim = shape.rotary_dim;
    params.max_blocks = shape.max_blocks;
    params.block_topk = shape.block_topk;
    params.mask_len = shape.mask_len;
    params.q_type = kLiteRtNvidiaQsaBFloat16;
    params.state_type = kLiteRtNvidiaQsaFloat16;
    params.mask_type = kLiteRtNvidiaQsaMaskBool;
    params.rms_norm_eps = shape.eps;
    params.scale = shape.scale;
    Device topk_d =
        Allocate(static_cast<size_t>(shape.rows) * 512 * sizeof(int32_t));
    Device work_d = Allocate(LiteRtNvidiaQsaIndexerWorkspaceBytes(&params));
    for (const int32_t resident_mode : {0, 1}) {
      ScopedQsaIndexerScoreResident res_guard(resident_mode);
      for (const int32_t stream_mode : {0, 1}) {
        if (resident_mode == 1 && stream_mode == 0) continue;
        ScopedQsaIndexerSelectStream guard(stream_mode);
        const auto launch = [&]() {
          return LiteRtNvidiaLaunchQsaIndexerUpdate(
              &params, q_d.get(), k_d.get(), ring_d.get(), pool_d.get(),
              static_cast<const float*>(norm_d.get()),
              static_cast<const float*>(cos_d.get()),
              static_cast<const float*>(sin_d.get()),
              static_cast<const int32_t*>(pos_d.get()), mask_d.get(),
              static_cast<int32_t*>(topk_d.get()), work_d.get(), nullptr);
        };
        ASSERT_EQ(launch(), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        constexpr int kIters = 10;
        cudaEventRecord(start);
        for (int i = 0; i < kIters; ++i) ASSERT_EQ(launch(), cudaSuccess);
        cudaEventRecord(stop);
        ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        std::printf(
            "QsaPrefill B=%d rows=1024 resident=%d stream=%d  "
            "%7.2f us\n",
            blocks, resident_mode, stream_mode, ms * 1000.0f / kIters);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// odml.sparse_sdpa_transposed
// ---------------------------------------------------------------------------

struct AttentionCase {
  ref::AttentionShape shape;
  int32_t q_type = kLiteRtNvidiaQsaFloat32;
  int32_t cache_type = kLiteRtNvidiaQsaFloat32;
  // Of INT8 caches.
  float k_scale = 0.0f;
  float v_scale = 0.0f;
  int32_t int8_tiled = 0;
  bool bool_mask = true;
  std::vector<float> q, k, v;
  std::vector<int32_t> topk;
  HostMask mask{1, 4};
};

// A cache's floats in its element type: AsType, or for INT8 caches the
// nearest int8 values of `scale` (saturated), which the kernel then sees as
// the FP32 products of the two.
Typed AsCache(const std::vector<float>& values, int32_t type, float scale) {
  if (type != kLiteRtNvidiaQsaCacheInt8) return AsType(values, type);
  Typed typed;
  typed.bytes.resize(values.size());
  typed.held.resize(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const float rounded = std::nearbyint(values[i] / scale);
    const int8_t value =
        static_cast<int8_t>(std::min(127.0f, std::max(-128.0f, rounded)));
    typed.bytes[i] = static_cast<uint8_t>(value);
    typed.held[i] = static_cast<float>(value) * scale;
  }
  return typed;
}

std::vector<float> RunAttention(const AttentionCase& c,
                                const LiteRtNvidiaQsaRows* rows = nullptr,
                                int64_t cache_elements = 0) {
  const auto& s = c.shape;
  LiteRtNvidiaQsaAttentionParams params = {};
  params.rows = s.rows;
  params.q_heads = s.q_heads;
  params.kv_heads = s.kv_heads;
  params.head_dim = s.head_dim;
  params.cache_len = s.cache_len;
  params.block_topk = s.block_topk;
  params.q_type = c.q_type;
  params.cache_type = c.cache_type;
  params.value_columns = s.value_columns ? 1 : 0;
  params.mask_type = rows != nullptr ? kLiteRtNvidiaQsaMaskRows
                     : c.bool_mask   ? kLiteRtNvidiaQsaMaskBool
                                     : kLiteRtNvidiaQsaMaskFloat;
  params.scale = s.scale;
  params.k_scale = c.k_scale;
  params.v_scale = c.v_scale;
  params.int8_tiled = c.int8_tiled;
  EXPECT_TRUE(LiteRtNvidiaQsaAttentionSupports(&params));
  const Typed q = AsType(c.q, c.q_type);
  const Typed k = AsCache(c.k, c.cache_type, c.k_scale);
  const Typed v = AsCache(c.v, c.cache_type, c.v_scale);
  Device q_d = Upload(q.bytes), k_d = Upload(k.bytes), v_d = Upload(v.bytes);
  Device topk_d = Upload(c.topk);
  Device mask_d = rows != nullptr ? Allocate(4) : c.mask.Upload(c.bool_mask);
  const size_t out_count = static_cast<size_t>(s.rows) * s.q_heads * s.head_dim;
  const size_t width = c.q_type == kLiteRtNvidiaQsaFloat32 ? 4 : 2;
  Device out_d = Allocate(out_count * width);
  // No workspace when the launch needs none (as TensorRT passes it).
  const size_t work_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&params);
  Device work_d = work_bytes != 0 ? Allocate(work_bytes) : nullptr;
  EXPECT_EQ(LiteRtNvidiaLaunchQsaAttention(
                &params, q_d.get(), k_d.get(), v_d.get(),
                static_cast<const int32_t*>(topk_d.get()), mask_d.get(), rows,
                out_d.get(), work_d.get(), nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  return FromType(Download<uint8_t>(out_d, out_count * width), c.q_type);
}

void CheckAttention(AttentionCase c, const std::string& what) {
  c.q = AsType(c.q, c.q_type).held;
  c.k = AsCache(c.k, c.cache_type, c.k_scale).held;
  c.v = AsCache(c.v, c.cache_type, c.v_scale).held;
  const std::vector<float> got = RunAttention(c);
  const auto mask = c.mask.View(c.bool_mask);
  const std::vector<float> want = ref::SparseAttention(
      c.shape, c.q, c.k, c.v, c.topk,
      [&](int row, int token) { return mask.Visible(row, token); });
  // Several rows over FP16 caches (or INT8 caches with int8_tiled != 0) run on
  // tensor cores.
  const bool tensor_cores =
      c.shape.rows > 1 && !c.shape.value_columns &&
      (c.cache_type == kLiteRtNvidiaQsaFloat16 ||
       (c.cache_type == kLiteRtNvidiaQsaCacheInt8 && c.int8_tiled != 0));
  const float tolerance = c.q_type == kLiteRtNvidiaQsaBFloat16 ? 1e-2f
                          : c.q_type == kLiteRtNvidiaQsaFloat16 || tensor_cores
                              ? 2e-3f
                              : 2e-5f;
  ExpectClose(got, want, tolerance, what);
}

AttentionCase MakeAttentionCase(const ref::AttentionShape& shape,
                                uint32_t seed) {
  AttentionCase c;
  c.shape = shape;
  Random random(seed);
  c.q = random.Values(
      static_cast<size_t>(shape.q_heads) * shape.rows * shape.head_dim, -1.0f,
      1.0f);
  const size_t cache =
      static_cast<size_t>(shape.kv_heads) * shape.cache_len * shape.head_dim;
  c.k = random.Values(cache, -1.0f, 1.0f);
  c.v = random.Values(cache, -1.0f, 1.0f);
  c.mask = HostMask(shape.rows, shape.cache_len);
  return c;
}

// Each row's selection: distinct complete blocks below its position, in
// random order, then -1 (or fewer when not enough exist).
void SelectRandomBlocks(AttentionCase& c, int pos0, uint32_t seed) {
  Random random(seed);
  const auto& s = c.shape;
  c.topk.assign(static_cast<size_t>(s.rows) * s.block_topk, -1);
  for (int r = 0; r < s.rows; ++r) {
    const int complete = (pos0 + r + 1) / 4;
    std::vector<int> blocks(complete);
    for (int b = 0; b < complete; ++b) blocks[b] = b;
    for (int i = complete - 1; i > 0; --i) {
      std::swap(blocks[i], blocks[random.Int(0, i)]);
    }
    for (int i = 0; i < std::min(complete, s.block_topk); ++i) {
      c.topk[static_cast<size_t>(r) * s.block_topk + i] = blocks[i];
    }
  }
}

// Runs first in QsaAttentionTest so a fresh process captures under
// cudaStreamCaptureModeGlobal / ThreadLocal before any uncaptured launch caches
// dynamic shared-memory attributes (FP16 >48 KB tiled path, CUDA-core path, and
// INT8 async-staged 83,968 B tiled paths).
TEST(QsaAttentionTest, WorksUnderCudaGraphCapture) {
  struct CaptureSpec {
    int32_t cache_type;
    int32_t q_type;
    int32_t int8_tiled;
    cudaStreamCaptureMode mode;
  };
  const CaptureSpec specs[] = {
      {kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaBFloat16, 0,
       cudaStreamCaptureModeGlobal},
      {kLiteRtNvidiaQsaFloat32, kLiteRtNvidiaQsaBFloat16, 0,
       cudaStreamCaptureModeGlobal},
      // Fresh >80 KB (83,968 B at head_dim=256, m_pad=64) async INT8 tiled
      // kernel instances configured for the first time under active capture.
      {kLiteRtNvidiaQsaCacheInt8, kLiteRtNvidiaQsaFloat16, 2,
       cudaStreamCaptureModeGlobal},
      {kLiteRtNvidiaQsaCacheInt8, kLiteRtNvidiaQsaBFloat16, 2,
       cudaStreamCaptureModeGlobal},
      {kLiteRtNvidiaQsaCacheInt8, kLiteRtNvidiaQsaFloat16, 1,
       cudaStreamCaptureModeThreadLocal},
  };
  for (const CaptureSpec& spec : specs) {
    SCOPED_TRACE(::testing::Message() << "cache_type=" << spec.cache_type
                                      << " q_type=" << spec.q_type
                                      << " int8_tiled=" << spec.int8_tiled);
    ref::AttentionShape shape;
    shape.rows = 16;
    shape.q_heads = 24;
    shape.kv_heads = 4;
    shape.head_dim = 256;
    shape.cache_len = 256;
    shape.block_topk = 32;
    shape.scale = 1.0f / 16.0f;
    shape.value_columns = false;

    const bool int8_cache = spec.cache_type == kLiteRtNvidiaQsaCacheInt8;
    const float k_scale = int8_cache ? 0.008f : 0.0f;
    const float v_scale = int8_cache ? 0.015f : 0.0f;
    AttentionCase c = MakeAttentionCase(
        shape, 41 + spec.cache_type * 7 + spec.q_type * 3 + spec.int8_tiled);
    c.q_type = spec.q_type;
    c.cache_type = spec.cache_type;
    c.k_scale = k_scale;
    c.v_scale = v_scale;
    c.int8_tiled = spec.int8_tiled;
    c.bool_mask = true;
    const int pos0 = 200;
    c.mask.Causal(pos0, shape.rows);
    SelectRandomBlocks(c, pos0, 42 + spec.cache_type * 7 + spec.int8_tiled);

    LiteRtNvidiaQsaAttentionParams params = {};
    params.rows = shape.rows;
    params.q_heads = shape.q_heads;
    params.kv_heads = shape.kv_heads;
    params.head_dim = shape.head_dim;
    params.cache_len = shape.cache_len;
    params.block_topk = shape.block_topk;
    params.q_type = c.q_type;
    params.cache_type = c.cache_type;
    params.mask_type = kLiteRtNvidiaQsaMaskBool;
    params.scale = shape.scale;
    params.k_scale = k_scale;
    params.v_scale = v_scale;
    params.int8_tiled = spec.int8_tiled;
    ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&params));

    const Typed q = AsType(c.q, c.q_type);
    const Typed k = AsCache(c.k, c.cache_type, k_scale);
    const Typed v = AsCache(c.v, c.cache_type, v_scale);
    Device q_d = Upload(q.bytes), k_d = Upload(k.bytes), v_d = Upload(v.bytes);
    Device topk_d = Upload(c.topk);
    Device mask_d = c.mask.Upload(true);
    const size_t out_bytes =
        static_cast<size_t>(shape.rows) * shape.q_heads * shape.head_dim * 2;
    Device out_captured = Allocate(out_bytes);
    Device out_direct = Allocate(out_bytes);
    const size_t work_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&params);
    Device work_d = work_bytes != 0 ? Allocate(work_bytes) : nullptr;

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    ASSERT_EQ(cudaStreamBeginCapture(stream, spec.mode), cudaSuccess);
    const cudaError_t capture_launch = LiteRtNvidiaLaunchQsaAttention(
        &params, q_d.get(), k_d.get(), v_d.get(),
        static_cast<const int32_t*>(topk_d.get()), mask_d.get(), nullptr,
        out_captured.get(), work_d.get(), stream);
    cudaGraph_t graph = nullptr;
    const cudaError_t capture_end = cudaStreamEndCapture(stream, &graph);
    ASSERT_EQ(capture_launch, cudaSuccess);
    ASSERT_EQ(capture_end, cudaSuccess);
    ASSERT_NE(graph, nullptr);

    cudaGraphExec_t exec = nullptr;
    ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);

    ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                  &params, q_d.get(), k_d.get(), v_d.get(),
                  static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                  nullptr, out_direct.get(), work_d.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(Download<uint8_t>(out_captured, out_bytes),
              Download<uint8_t>(out_direct, out_bytes));
  }
}

// The GPU delegate's SparseSdpaSplitKvGqa4VerifyAndPrefillMatchesCpu: depth
// 256, 4 query heads per KV head, NaN in masked values, one selection past
// the visible keys.
TEST(QsaAttentionTest, GpuDelegateGqaCaseWithNanInHiddenValues) {
  for (int rows : {1, 5, 16}) {
    ref::AttentionShape shape;
    shape.rows = rows;
    shape.q_heads = 8;
    shape.kv_heads = 2;
    shape.head_dim = 256;
    shape.cache_len = 128;
    shape.block_topk = 16;
    shape.scale = 1.0f / 16.0f;
    AttentionCase c;
    c.shape = shape;
    c.q = Pattern(8 * rows * 256, 1 + rows);
    c.k = Pattern(2 * 128 * 256, 7);
    c.v = Pattern(2 * 128 * 256, 13);
    for (int kv = 0; kv < 2; ++kv) {
      for (int t = 115; t < 128; ++t) {
        for (int d = 0; d < 256; ++d) c.v[(kv * 128 + t) * 256 + d] = NAN;
      }
    }
    c.topk.assign(rows * 16, -1);
    for (int r = 0; r < rows; ++r) {
      for (int i = 0; i < 16; ++i) {
        c.topk[r * 16 + i] = (i == 15 && r == 0) ? 24 : i + (r % 6);
      }
    }
    c.mask = HostMask(rows, 128);
    for (int r = 0; r < rows; ++r) {
      for (int t = 0; t <= 98 + r; ++t) c.mask.Set(r, t, true);
    }
    for (bool use_bool : {true, false}) {
      c.bool_mask = use_bool;
      CheckAttention(c, "rows " + std::to_string(rows));
    }
  }
}

// Repeated entries count once, entries outside the cache are ignored, a row
// that sees no key outputs zero, and the trailing incomplete block is always
// attended.
TEST(QsaAttentionTest, RepeatedOutOfRangeAndEmptyRows) {
  ref::AttentionShape shape;
  shape.rows = 3;
  shape.q_heads = 4;
  shape.kv_heads = 2;
  shape.head_dim = 64;
  shape.cache_len = 64;
  shape.block_topk = 6;
  shape.scale = 0.125f;
  AttentionCase c = MakeAttentionCase(shape, 5);
  c.topk = {2, 2, 2, 9, -1, 400,  // row 0: block 2 three times
            0, 1, 3, 3, 5,  99,   // row 1
            0, 1, 2, 3, 4,  5};   // row 2 sees nothing
  c.mask.Causal(30, 2);
  CheckAttention(c, "edge selections");
  const auto got = RunAttention(c);
  for (int i = 2 * 4 * 64; i < 3 * 4 * 64; ++i) EXPECT_EQ(got[i], 0.0f);
}

// Random shapes, groups, selections, masks (causal, sliding window, none),
// value layouts and types.
TEST(QsaAttentionTest, RandomCasesMatchTheReference) {
  int seed = 100;
  for (int dim : {64, 128, 256}) {
    for (int group : {1, 2, 3, 4, 6, 8, 12}) {
      ++seed;
      Random random(seed);
      ref::AttentionShape shape;
      shape.rows = std::vector<int>{1, 2, 3, 4, 5, 8, 17}[seed % 7];
      shape.kv_heads = std::vector<int>{1, 2, 4}[seed % 3];
      shape.q_heads = shape.kv_heads * group;
      shape.head_dim = dim;
      shape.cache_len = std::vector<int>{64, 1027, 4096}[(seed / 3) % 3];
      shape.block_topk = std::vector<int>{1, 8, 64, 512}[seed % 4];
      shape.scale = 1.0f / std::sqrt(static_cast<float>(dim));
      shape.value_columns = seed % 2 == 1;
      AttentionCase c = MakeAttentionCase(shape, seed);
      c.q_type = (seed % 3 == 0)   ? kLiteRtNvidiaQsaFloat32
                 : (seed % 3 == 1) ? kLiteRtNvidiaQsaFloat16
                                   : kLiteRtNvidiaQsaBFloat16;
      c.cache_type =
          seed % 2 == 0 ? kLiteRtNvidiaQsaFloat16 : kLiteRtNvidiaQsaFloat32;
      c.bool_mask = seed % 4 < 2;
      const int pos0 = random.Int(0, shape.cache_len - shape.rows);
      const int window = seed % 5 == 0 ? 37 : 0;
      c.mask = HostMask(shape.rows, shape.cache_len,
                        seed % 3 == 0 ? -INFINITY : -10000.0f);
      c.mask.Causal(pos0, shape.rows, window);
      SelectRandomBlocks(c, pos0, seed);
      CheckAttention(
          c, "dim " + std::to_string(dim) + " group " + std::to_string(group));
    }
  }
}

// One row over FP16 caches (a decode step) takes its selection in chunks
// and finds the partly seen blocks itself. Selections in ascending order, as
// the indexer writes them (the others are checked entry against entry), of
// fewer and more blocks than a pass over a chunk holds; a mask that leaves
// many blocks partly seen (several passes folded together); a cache past a
// multiple of 4; more query heads per KV head than a CTA takes.
TEST(QsaAttentionTest, OneRowChunksPassesAndPartlySeenBlocks) {
  int seed = 300;
  for (int dim : {64, 128, 256}) {
    for (int topk : {1, 14, 15, 64, 512, 1000}) {
      for (int holes : {0, 5}) {
        ++seed;
        ref::AttentionShape shape;
        shape.rows = 1;
        shape.kv_heads = std::vector<int>{1, 2, 4}[seed % 3];
        shape.q_heads = shape.kv_heads * std::vector<int>{1, 6, 12}[seed % 3];
        shape.head_dim = dim;
        shape.cache_len = std::vector<int>{4096, 4099, 8192}[seed % 3];
        shape.block_topk = topk;
        shape.scale = 1.0f / std::sqrt(static_cast<float>(dim));
        AttentionCase c = MakeAttentionCase(shape, seed);
        c.q_type = (seed % 3 == 0)   ? kLiteRtNvidiaQsaFloat32
                   : (seed % 3 == 1) ? kLiteRtNvidiaQsaFloat16
                                     : kLiteRtNvidiaQsaBFloat16;
        c.cache_type = kLiteRtNvidiaQsaFloat16;
        c.bool_mask = seed % 4 < 2;
        const int pos0 = shape.cache_len - 1 - seed % 7;
        c.mask.Causal(pos0, 1, seed % 5 == 0 ? 2001 : 0);
        // A hidden key in every `holes`-th block: partly seen blocks all
        // over the row, selected or not.
        if (holes != 0) {
          for (int b = 3; 4 * b + 2 < pos0; b += holes) {
            c.mask.Set(0, 4 * b + 2, false);
          }
        }
        SelectRandomBlocks(c, pos0, seed);
        const auto end = std::find(c.topk.begin(), c.topk.end(), -1);
        std::sort(c.topk.begin(), end);
        if (seed % 4 == 3 && topk >= 14) {
          // Out of order after all, with a repeated entry in another chunk.
          std::swap(c.topk[1], c.topk[topk - 2]);
          c.topk[topk - 1] = c.topk[0];
        }
        CheckAttention(c, "dim " + std::to_string(dim) + " topk " +
                              std::to_string(topk) + " holes " +
                              std::to_string(holes));
      }
    }
  }
}

// The 27B's attention: 24 query heads on 4 KV heads of 256, FP16 caches,
// 512 selected blocks; decode, verify of 4 and 8 rows at 32k, decode at
// 128k.
TEST(QsaAttentionTest, ModelShapesMatchTheReference) {
  struct Case {
    int cache_len;
    int rows;
  };
  // 32,771 keys: the Qwen 3.8 export's cache, past a multiple of 4.
  for (const Case& shape_case :
       {Case{32768, 1}, Case{32768, 4}, Case{32768, 8}, Case{131072, 1},
        Case{32771, 1}, Case{32771, 8}}) {
    ref::AttentionShape shape;
    shape.rows = shape_case.rows;
    shape.q_heads = 24;
    shape.kv_heads = 4;
    shape.head_dim = 256;
    shape.cache_len = shape_case.cache_len;
    shape.block_topk = 512;
    shape.scale = 1.0f / 16.0f;
    AttentionCase c = MakeAttentionCase(shape, 77);
    c.q_type = kLiteRtNvidiaQsaBFloat16;
    c.cache_type = kLiteRtNvidiaQsaFloat16;
    const int pos0 = shape.cache_len - 40;
    c.mask.Causal(pos0, shape.rows);
    SelectRandomBlocks(c, pos0, 78);
    CheckAttention(c, "model " + std::to_string(shape_case.cache_len) + " x " +
                          std::to_string(shape_case.rows));
  }
}

// Several rows over FP16 caches (verify, prefill chunks) run in tiles of
// rows on tensor cores, in one pass over the union of their blocks: one
// tile and several with a short last one, 1 to 12 query heads per KV head,
// rows that select different blocks, caches of more than one slice of the
// rows' bitmaps (16,384 keys) and past a multiple of 4 and of 16, masks that
// leave blocks partly seen all over each row (other blocks for each row),
// and not-a-number in the keys and values no row sees.
TEST(QsaAttentionTest, SeveralRowsTilesSlicesAndPartlySeenBlocks) {
  int seed = 500;
  for (int dim : {64, 128, 256}) {
    for (int rows : {2, 9, 23, 40}) {
      for (int holes : {0, 3}) {
        ++seed;
        ref::AttentionShape shape;
        shape.rows = rows;
        shape.kv_heads = std::vector<int>{1, 2, 4}[seed % 3];
        shape.q_heads = shape.kv_heads * std::vector<int>{1, 6, 12}[seed % 3];
        shape.head_dim = dim;
        shape.cache_len = std::vector<int>{20480, 20483, 17000}[seed % 3];
        shape.block_topk = std::vector<int>{8, 64, 300}[seed % 3];
        shape.scale = 1.0f / std::sqrt(static_cast<float>(dim));
        AttentionCase c = MakeAttentionCase(shape, seed);
        c.q_type = (seed % 3 == 0)   ? kLiteRtNvidiaQsaFloat32
                   : (seed % 3 == 1) ? kLiteRtNvidiaQsaFloat16
                                     : kLiteRtNvidiaQsaBFloat16;
        c.cache_type = kLiteRtNvidiaQsaFloat16;
        c.bool_mask = seed % 4 < 2;
        const int pos0 = shape.cache_len - rows - seed % 7;
        c.mask.Causal(pos0, rows, seed % 5 == 0 ? 3001 : 0);
        if (holes != 0) {
          for (int r = 0; r < rows; ++r) {
            for (int b = 3 + r; 4 * b + 2 < pos0 + r; b += 97 * holes) {
              c.mask.Set(r, 4 * b + 2, false);
            }
          }
        }
        for (int kv = 0; kv < shape.kv_heads; ++kv) {
          for (int t = pos0 + rows; t < shape.cache_len; ++t) {
            for (int d = 0; d < dim; ++d) {
              const size_t at =
                  (static_cast<size_t>(kv) * shape.cache_len + t) * dim + d;
              c.k[at] = NAN;
              c.v[at] = NAN;
            }
          }
        }
        SelectRandomBlocks(c, pos0, seed);
        CheckAttention(c, "dim " + std::to_string(dim) + " rows " +
                              std::to_string(rows) + " holes " +
                              std::to_string(holes));
      }
    }
  }
}

// INT8 caches with a scale for the keys and one for the values: values as
// rows and as columns, one row and several, the three head sizes, values at
// both ends of the range, a cache past a multiple of 4. Against the reference
// over the reals the caches hold, and bit for bit against FP32 caches that
// hold those reals, which is what the kernel makes of the INT8 ones as it
// loads them.
TEST(QsaAttentionTest, Int8CachesMatchTheReferenceAndFloatCachesOfTheirReals) {
  int seed = 700;
  for (int dim : {64, 128, 256}) {
    for (int rows : {1, 3, 17}) {
      for (bool columns : {false, true}) {
        ++seed;
        ref::AttentionShape shape;
        shape.rows = rows;
        shape.kv_heads = std::vector<int>{1, 2, 4}[seed % 3];
        shape.q_heads = shape.kv_heads * std::vector<int>{1, 3, 6}[seed % 3];
        shape.head_dim = dim;
        shape.cache_len = std::vector<int>{4096, 1027, 8192}[seed % 3];
        shape.block_topk = std::vector<int>{8, 64, 512}[seed % 3];
        shape.scale = 1.0f / std::sqrt(static_cast<float>(dim));
        shape.value_columns = columns;
        AttentionCase c = MakeAttentionCase(shape, seed);
        c.q_type = (seed % 3 == 0)   ? kLiteRtNvidiaQsaFloat32
                   : (seed % 3 == 1) ? kLiteRtNvidiaQsaFloat16
                                     : kLiteRtNvidiaQsaBFloat16;
        c.cache_type = kLiteRtNvidiaQsaCacheInt8;
        // The keys beyond 0.85 either way saturate at -128 and 127.
        c.k_scale = 0.0067f;
        c.v_scale = 0.0113f;
        c.bool_mask = seed % 2 == 0;
        const int pos0 = shape.cache_len - rows - seed % 7;
        c.mask.Causal(pos0, rows, seed % 5 == 0 ? 2001 : 0);
        SelectRandomBlocks(c, pos0, seed);
        const std::string what = "dim " + std::to_string(dim) + " rows " +
                                 std::to_string(rows) +
                                 (columns ? " columns" : " rows of values");
        CheckAttention(c, what);
        AttentionCase reals = c;
        reals.cache_type = kLiteRtNvidiaQsaFloat32;
        reals.k = AsCache(c.k, c.cache_type, c.k_scale).held;
        reals.v = AsCache(c.v, c.cache_type, c.v_scale).held;
        const std::vector<float> got = RunAttention(c);
        const std::vector<float> of_reals = RunAttention(reals);
        ASSERT_EQ(got.size(), of_reals.size()) << what;
        size_t differing = 0;
        float widest = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
          if (got[i] == of_reals[i]) continue;
          ++differing;
          widest = std::max(widest, std::fabs(got[i] - of_reals[i]));
        }
        EXPECT_EQ(differing, 0u) << what << ": of " << got.size()
                                 << " values, the widest difference " << widest;
      }
    }
  }
}

// High-precision INT8 tiled attention (int8_tiled = 2, values as rows) unpacks
// INT8 cache elements to exact 16-bit integers and folds k_scale into scale
// and v_scale into the normalized output: bit-for-bit identical to FP16 tiled
// over caches holding the same integers for FP32/FP16 queries (and tightly
// matching for BF16 queries where INT8 tiled uses native BF16 tensor cores),
// while int8_tiled = 0 stays bit-for-bit identical to the FP32 CUDA-core path.
TEST(QsaAttentionTest, Int8TiledMatchesFp16TiledBitForBit) {
  int seed = 800;
  for (int dim : {64, 128, 256}) {
    for (int rows : {2, 16, 17}) {
      for (int32_t q_type : {kLiteRtNvidiaQsaFloat32, kLiteRtNvidiaQsaFloat16,
                             kLiteRtNvidiaQsaBFloat16}) {
        ++seed;
        ref::AttentionShape shape;
        shape.rows = rows;
        shape.kv_heads = std::vector<int>{1, 2, 4}[seed % 3];
        shape.q_heads = shape.kv_heads * std::vector<int>{1, 4, 8}[seed % 3];
        shape.head_dim = dim;
        shape.cache_len = std::vector<int>{2048, 4099, 8192}[seed % 3];
        shape.block_topk = std::vector<int>{8, 64, 256}[seed % 3];
        shape.scale = 1.0f / std::sqrt(static_cast<float>(dim));
        shape.value_columns = false;

        AttentionCase int8_case = MakeAttentionCase(shape, seed);
        int8_case.q_type = q_type;
        int8_case.cache_type = kLiteRtNvidiaQsaCacheInt8;
        int8_case.k_scale = 0.0067f;
        int8_case.v_scale = q_type == kLiteRtNvidiaQsaFloat32 ? 0.0113f : 1.0f;
        int8_case.int8_tiled = 2;
        int8_case.bool_mask = seed % 2 == 0;
        const int pos0 = shape.cache_len - rows - (seed % 7);
        int8_case.mask.Causal(pos0, rows, seed % 4 == 0 ? 1001 : 0);
        // Leave a hidden key in a few blocks to exercise partly-seen masks.
        for (int r = 0; r < rows; ++r) {
          if (pos0 + r > 20) int8_case.mask.Set(r, 13, false);
        }
        SelectRandomBlocks(int8_case, pos0, seed);
        // Keep exact quantized integer values in k and v so FP16 holds the
        // identical integers without rounding.
        const Typed k_q =
            AsCache(int8_case.k, kLiteRtNvidiaQsaCacheInt8, int8_case.k_scale);
        const Typed v_q =
            AsCache(int8_case.v, kLiteRtNvidiaQsaCacheInt8, int8_case.v_scale);
        std::vector<float> k_ints(k_q.bytes.size()), v_ints(v_q.bytes.size());
        for (size_t i = 0; i < k_q.bytes.size(); ++i) {
          k_ints[i] = static_cast<float>(static_cast<int8_t>(k_q.bytes[i]));
          v_ints[i] = static_cast<float>(static_cast<int8_t>(v_q.bytes[i]));
        }

        AttentionCase fp16_case = int8_case;
        fp16_case.cache_type = kLiteRtNvidiaQsaFloat16;
        fp16_case.shape.scale = shape.scale * int8_case.k_scale;
        fp16_case.k_scale = 0.0f;
        fp16_case.v_scale = 0.0f;
        fp16_case.int8_tiled = 0;
        fp16_case.k = k_ints;
        fp16_case.v = v_ints;

        const std::vector<float> got_int8 = RunAttention(int8_case);
        const std::vector<float> got_fp16 = RunAttention(fp16_case);
        ASSERT_EQ(got_int8.size(), got_fp16.size());
        const std::string what = "dim=" + std::to_string(dim) +
                                 " rows=" + std::to_string(rows) +
                                 " q_type=" + std::to_string(q_type);
        if (q_type == kLiteRtNvidiaQsaBFloat16) {
          ExpectClose(got_int8, got_fp16, 1e-2f, what);
        } else {
          size_t differing = 0;
          for (size_t i = 0; i < got_int8.size(); ++i) {
            const float want = q_type == kLiteRtNvidiaQsaFloat32
                                   ? got_fp16[i] * int8_case.v_scale
                                   : got_fp16[i];
            if (std::memcmp(&got_int8[i], &want, sizeof(float)) != 0) {
              ++differing;
            }
          }
          EXPECT_EQ(differing, 0u) << what;
        }

        // With int8_tiled = 0, the same case stays bit-for-bit identical to
        // FP32 caches holding the dequantized reals (the CUDA-core plan).
        AttentionCase base_int8 = int8_case;
        base_int8.int8_tiled = 0;
        AttentionCase fp32_reals = base_int8;
        fp32_reals.cache_type = kLiteRtNvidiaQsaFloat32;
        fp32_reals.k = k_q.held;
        fp32_reals.v = v_q.held;
        const std::vector<float> got_base = RunAttention(base_int8);
        const std::vector<float> got_fp32 = RunAttention(fp32_reals);
        ASSERT_EQ(got_base.size(), got_fp32.size());
        EXPECT_EQ(std::memcmp(got_base.data(), got_fp32.data(),
                              got_base.size() * sizeof(float)),
                  0)
            << what << " (int8_tiled=0)";
      }
    }
  }
}

// INT8 tiled attention (both fast mode 1 and high-precision mode 2) against
// qsa_reference across shapes (including 1024 rows at 256k context), bool and
// float masks, partly-seen trailing blocks, duplicate/out-of-range topk
// entries, empty masked rows, and the row model.
TEST(QsaAttentionTest, Int8TiledMatchesReferenceAcrossShapesAndEdgeCases) {
  int seed = 900;
  for (int32_t mode : {1, 2}) {
    for (int rows : {2, 16, 17}) {
      for (int cache_len : {2048, 32771}) {
        for (bool use_bool : {true, false}) {
          ++seed;
          ref::AttentionShape shape;
          shape.rows = rows;
          shape.kv_heads = 2;
          shape.q_heads = 16;
          shape.head_dim = std::vector<int>{64, 128, 256}[seed % 3];
          shape.cache_len = cache_len;
          shape.block_topk = std::min(512, cache_len / 4);
          shape.scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
          shape.value_columns = false;

          AttentionCase c = MakeAttentionCase(shape, seed);
          c.q_type = (seed % 3 == 0)   ? kLiteRtNvidiaQsaFloat32
                     : (seed % 3 == 1) ? kLiteRtNvidiaQsaFloat16
                                       : kLiteRtNvidiaQsaBFloat16;
          c.cache_type = kLiteRtNvidiaQsaCacheInt8;
          c.k_scale = 0.0073f;
          c.v_scale = 0.0131f;
          c.int8_tiled = mode;
          c.bool_mask = use_bool;
          const int pos0 = cache_len - rows - 1;
          // Leave the last row completely masked out to verify zero output.
          c.mask.Causal(pos0, rows - 1);
          SelectRandomBlocks(c, pos0, seed);
          // Inject duplicate and out-of-range topk entries on row 0.
          if (shape.block_topk >= 6) {
            c.topk[1] = c.topk[0];
            c.topk[2] = -1;
            c.topk[3] = cache_len;
            c.topk[4] = -7;
          }
          const std::string what = "mode=" + std::to_string(mode) +
                                   " rows=" + std::to_string(rows) +
                                   " cache_len=" + std::to_string(cache_len) +
                                   (use_bool ? " bool" : " float");
          CheckAttention(c, what);
          const std::vector<float> got = RunAttention(c);
          const size_t row_elems =
              static_cast<size_t>(shape.q_heads) * shape.head_dim;
          for (size_t i = (rows - 1) * row_elems; i < rows * row_elems; ++i) {
            EXPECT_EQ(got[i], 0.0f) << what << " empty row " << i;
          }
        }
      }
    }
  }

  // Long-context prefill chunk: 1024 rows (13 right-padded empty rows) at 256k
  // context with 16 query heads, 2 KV heads of 256, 512 selected blocks,
  // verified for both tiled modes (fast FP16 and high-precision split-weight).
  for (int32_t mode : {1, 2}) {
    constexpr int kLongRows = 1024;
    constexpr int kValidRows = 1011;
    constexpr int kLongCache = 262144;
    constexpr int kLongQ = 16;
    constexpr int kLongKv = 2;
    constexpr int kLongDim = 256;
    constexpr int kLongTopk = 512;
    ref::AttentionShape shape;
    shape.rows = kLongRows;
    shape.q_heads = kLongQ;
    shape.kv_heads = kLongKv;
    shape.head_dim = kLongDim;
    shape.cache_len = kLongCache;
    shape.block_topk = kLongTopk;
    shape.scale = 1.0f / 16.0f;
    shape.value_columns = false;

    AttentionCase c = MakeAttentionCase(shape, 950);
    c.q_type = mode == 2 ? kLiteRtNvidiaQsaFloat16 : kLiteRtNvidiaQsaBFloat16;
    c.cache_type = kLiteRtNvidiaQsaCacheInt8;
    c.k_scale = 0.0081f;
    c.v_scale = 0.0157f;
    c.int8_tiled = mode;
    c.bool_mask = true;
    const int pos0 = kLongCache - kLongRows - 3;
    c.mask.Causal(pos0, kValidRows);
    SelectRandomBlocks(c, pos0, 951);
    c.topk[1] = c.topk[0];
    c.topk[2] = -1;
    c.topk[3] = kLongCache;

    const std::vector<float> got = RunAttention(c);
    const std::vector<float> q_held = AsType(c.q, c.q_type).held;
    const std::vector<float> k_held =
        AsCache(c.k, c.cache_type, c.k_scale).held;
    const std::vector<float> v_held =
        AsCache(c.v, c.cache_type, c.v_scale).held;
    const size_t row_elems = static_cast<size_t>(kLongQ) * kLongDim;
    ASSERT_EQ(got.size(), static_cast<size_t>(kLongRows) * row_elems);
    for (float value : got) {
      ASSERT_TRUE(std::isfinite(value));
    }
    for (int r = kValidRows; r < kLongRows; ++r) {
      for (size_t i = 0; i < row_elems; ++i) {
        ASSERT_EQ(got[static_cast<size_t>(r) * row_elems + i], 0.0f)
            << "mode " << mode << " padded row " << r << " elem " << i;
      }
    }
    const auto mask_view = c.mask.View(true);
    const float tol = mode == 2 ? 2e-3f : 1e-2f;
    for (int r : {0, 1, 7, 8, 15, 16, 511, 1010, 1011, 1023}) {
      ref::AttentionShape one = shape;
      one.rows = 1;
      std::vector<float> q_row(row_elems);
      for (int h = 0; h < kLongQ; ++h) {
        const float* src =
            q_held.data() + (static_cast<size_t>(h) * kLongRows + r) * kLongDim;
        std::copy(src, src + kLongDim, q_row.data() + h * kLongDim);
      }
      const std::vector<int32_t> topk_row(
          c.topk.begin() + static_cast<size_t>(r) * kLongTopk,
          c.topk.begin() + static_cast<size_t>(r + 1) * kLongTopk);
      const std::vector<float> want = ref::SparseAttention(
          one, q_row, k_held, v_held, topk_row,
          [&](int, int token) { return mask_view.Visible(r, token); });
      const std::vector<float> slice(
          got.begin() + static_cast<size_t>(r) * row_elems,
          got.begin() + static_cast<size_t>(r + 1) * row_elems);
      ExpectClose(
          slice, want, tol,
          "mode " + std::to_string(mode) + " 256k row " + std::to_string(r));
    }
  }

  // Row-model visibility (linear chain) with INT8 tiled caches in both modes.
  for (int32_t mode : {1, 2}) {
    ref::AttentionShape shape;
    shape.rows = 6;
    shape.q_heads = 8;
    shape.kv_heads = 2;
    shape.head_dim = 128;
    shape.cache_len = 256;
    shape.block_topk = 8;
    shape.scale = 0.1f;
    shape.value_columns = false;
    const int context = 101;
    AttentionCase c = MakeAttentionCase(shape, 960);
    c.cache_type = kLiteRtNvidiaQsaCacheInt8;
    c.k_scale = 0.008f;
    c.v_scale = 0.012f;
    c.int8_tiled = mode;
    c.mask.Causal(context, 6);
    SelectRandomBlocks(c, context, 961);
    std::vector<int32_t> context_len(6, context);
    std::vector<int32_t> write_index(6);
    for (int j = 0; j < 6; ++j) write_index[j] = context + j;
    Device context_d = Upload(context_len), write_d = Upload(write_index);
    LiteRtNvidiaQsaRows rows = {};
    rows.context_len = static_cast<const int32_t*>(context_d.get());
    rows.write_index = static_cast<const int32_t*>(write_d.get());
    const std::vector<float> got_rows = RunAttention(c, &rows);
    const std::vector<float> got_mask = RunAttention(c);
    ExpectClose(got_rows, got_mask, mode == 2 ? 2e-4f : 1e-3f,
                "int8 tiled row model mode " + std::to_string(mode));
  }
}

// High-precision INT8 tiled attention (int8_tiled = 2) closes the dynamic-range
// and softmax-weight precision gaps of single-pass FP16 tiled (int8_tiled = 1)
// relative to the CUDA-core FP32 baseline (int8_tiled = 0):
//   A) Late competing peaks within the +11 log2 deferred-rescaling headroom;
//   B) Extreme BF16 query outliers (> 65504) paired with zero keys and tiny
//      coordinates (where BF16->FP16 conversion overflows to NaN);
//   C) Multi-split combine (splits > 1) exporting natural-log reference scores;
//   D) All-masked leading chunks and completely empty rows.
TEST(QsaAttentionTest, Int8TiledHighPrecisionClosesDynamicRangeAndSoftmaxGaps) {
  const auto max_abs_diff = [](const std::vector<float>& a,
                               const std::vector<float>& b) {
    float best = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
      best = std::max(best, std::fabs(a[i] - b[i]));
    }
    return best;
  };
  const auto relative_rms = [](const std::vector<float>& a,
                               const std::vector<float>& b) {
    double err = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
      err += d * d;
      ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return ref_sq > 0.0 ? std::sqrt(err / ref_sq) : std::sqrt(err);
  };

  // Case A: Early sink + competing late peaks within +10.5 log2 headroom at
  // dim = 256 over 512 keys (128 blocks).
  {
    ref::AttentionShape shape;
    shape.rows = 2;
    shape.q_heads = 2;
    shape.kv_heads = 1;
    shape.head_dim = 256;
    shape.cache_len = 512;
    shape.block_topk = 128;
    shape.scale = 1.0f / 16.0f;
    shape.value_columns = false;

    AttentionCase base;
    base.shape = shape;
    base.cache_type = kLiteRtNvidiaQsaCacheInt8;
    base.k_scale = 0.02f;
    base.v_scale = 0.03f;
    base.bool_mask = true;
    Random rng(314);
    // Keep Q exact in FP16 so Float32 and Float16 runs exercise the exact same
    // FP16 Q*K^T path while Float32 exposes raw unrounded attention error.
    const std::vector<float> q_base =
        AsType(rng.Values(shape.head_dim, -2.5f, 2.5f), kLiteRtNvidiaQsaFloat16)
            .held;
    base.q.reserve(static_cast<size_t>(shape.q_heads) * shape.rows *
                   shape.head_dim);
    for (int i = 0; i < shape.q_heads * shape.rows; ++i) {
      base.q.insert(base.q.end(), q_base.begin(), q_base.end());
    }
    base.k = rng.Values(static_cast<size_t>(shape.cache_len) * shape.head_dim,
                        -0.4f, 0.4f);
    base.v = rng.Values(static_cast<size_t>(shape.cache_len) * shape.head_dim,
                        -2.0f, 2.0f);
    // Construct early key 0 and competing late keys 300 & 301 so the late keys
    // exceed key 0 by ~7.33 natural-log units (~10.57 log2 < 11.0 headroom),
    // placing 2^(s - ref) near 1518 (FP16 ULP = 1.0) with opposing values.
    double sum_abs_q = 0.0;
    for (int d = 0; d < shape.head_dim; ++d) sum_abs_q += std::fabs(q_base[d]);
    const float unit =
        shape.scale * base.k_scale * static_cast<float>(sum_abs_q);
    const int c0 =
        std::clamp(static_cast<int>(std::lround(5.0f / unit)), 1, 127);
    const int c1 =
        std::clamp(static_cast<int>(std::lround(12.35f / unit)), 2, 127);
    for (int d = 0; d < shape.head_dim; ++d) {
      const float sign = q_base[d] >= 0.0f ? 1.0f : -1.0f;
      base.k[0 * shape.head_dim + d] = sign * c0 * base.k_scale;
      base.k[300 * shape.head_dim + d] = sign * c1 * base.k_scale;
      base.k[301 * shape.head_dim + d] = sign * c1 * base.k_scale;
      // Strongly opposing values at keys 300 & 301 amplify weight rounding.
      const float alt = (d % 2 == 0) ? 120.0f : -120.0f;
      base.v[0 * shape.head_dim + d] = 100.0f * base.v_scale;
      base.v[300 * shape.head_dim + d] = alt * base.v_scale;
      base.v[301 * shape.head_dim + d] = -alt * base.v_scale;
    }
    base.k[300 * shape.head_dim + 0] -=
        (q_base[0] >= 0.0f ? 1.0f : -1.0f) * base.k_scale;
    base.k[301 * shape.head_dim + 1] -=
        (q_base[1] >= 0.0f ? 2.0f : -2.0f) * base.k_scale;
    base.topk.resize(static_cast<size_t>(shape.rows) * shape.block_topk);
    for (int r = 0; r < shape.rows; ++r) {
      for (int b = 0; b < shape.block_topk; ++b) {
        base.topk[r * shape.block_topk + b] = b;
      }
    }
    base.mask = HostMask(shape.rows, shape.cache_len);
    base.mask.Causal(shape.cache_len - 1, shape.rows);

    // Raw FP32 output (FP16-exact Q): directly observes softmax weight error.
    base.q_type = kLiteRtNvidiaQsaFloat32;
    base.int8_tiled = 0;
    const std::vector<float> ref_f32 = RunAttention(base);
    base.int8_tiled = 1;
    const std::vector<float> fast_f32 = RunAttention(base);
    base.int8_tiled = 2;
    const std::vector<float> high_f32 = RunAttention(base);
    const float max_fast_f32 = max_abs_diff(fast_f32, ref_f32);
    const float max_high_f32 = max_abs_diff(high_f32, ref_f32);
    EXPECT_GT(max_fast_f32, 2e-4f);
    ExpectClose(high_f32, ref_f32, 5e-5f, "case A FP32 out");
    EXPECT_LT(max_high_f32, max_fast_f32 * 0.05f);

    // FP16 output (the runtime activation type): stays tight and cuts both max
    // abs and relative RMS error by > 50x versus single-pass FP16 weights.
    base.q_type = kLiteRtNvidiaQsaFloat16;
    base.int8_tiled = 0;
    const std::vector<float> ref_f16 = RunAttention(base);
    base.int8_tiled = 1;
    const std::vector<float> fast_f16 = RunAttention(base);
    base.int8_tiled = 2;
    const std::vector<float> high_f16 = RunAttention(base);
    EXPECT_GT(max_abs_diff(fast_f16, ref_f16), 2e-4f);
    ExpectClose(high_f16, ref_f16, 2e-4f, "case A FP16 out");
    const double rrms_fast_f16 = relative_rms(fast_f16, ref_f16);
    const double rrms_high_f16 = relative_rms(high_f16, ref_f16);
    EXPECT_LT(rrms_high_f16, 2e-3);
    EXPECT_LT(rrms_high_f16, rrms_fast_f16 * 0.02);
  }

  // Case B: Extreme BF16 query outlier (80000.0 > FP16 max 65504) paired with
  // zero key coordinate and tiny (~1e-5) coordinates. Single-pass FP16 tiled
  // overflows Q to +Inf and produces NaN; high-precision native BF16 stays
  // finite and matches the CUDA-core baseline tightly.
  {
    ref::AttentionShape shape;
    shape.rows = 2;
    shape.q_heads = 2;
    shape.kv_heads = 1;
    shape.head_dim = 256;
    shape.cache_len = 64;
    shape.block_topk = 16;
    shape.scale = 1.0f / 16.0f;
    shape.value_columns = false;

    AttentionCase base;
    base.shape = shape;
    base.q_type = kLiteRtNvidiaQsaBFloat16;
    base.cache_type = kLiteRtNvidiaQsaCacheInt8;
    base.k_scale = 0.02f;
    base.v_scale = 0.03f;
    base.bool_mask = true;
    Random rng(415);
    base.q = rng.Values(
        static_cast<size_t>(shape.q_heads) * shape.rows * shape.head_dim,
        -2e-5f, 2e-5f);
    for (int h = 0; h < shape.q_heads; ++h) {
      for (int r = 0; r < shape.rows; ++r) {
        base.q[(static_cast<size_t>(h) * shape.rows + r) * shape.head_dim] =
            80000.0f;
      }
    }
    base.k = rng.Values(static_cast<size_t>(shape.cache_len) * shape.head_dim,
                        -1.5f, 1.5f);
    base.k[0] = 0.0f;  // triggers (+Inf) * 0 = NaN on BF16->FP16 conversion
    base.v = rng.Values(static_cast<size_t>(shape.cache_len) * shape.head_dim,
                        -3.5f, 3.5f);
    base.topk.resize(static_cast<size_t>(shape.rows) * shape.block_topk);
    for (int r = 0; r < shape.rows; ++r) {
      for (int b = 0; b < shape.block_topk; ++b) {
        base.topk[r * shape.block_topk + b] = b;
      }
    }
    base.mask = HostMask(shape.rows, shape.cache_len);
    base.mask.Causal(shape.cache_len - 1, shape.rows);

    base.int8_tiled = 0;
    const std::vector<float> ref_out = RunAttention(base);
    base.int8_tiled = 1;
    const std::vector<float> fast_out = RunAttention(base);
    base.int8_tiled = 2;
    const std::vector<float> high_out = RunAttention(base);
    bool fast_has_non_finite = false;
    for (float x : fast_out) {
      if (!std::isfinite(x)) {
        fast_has_non_finite = true;
        break;
      }
    }
    EXPECT_TRUE(fast_has_non_finite);
    for (float x : high_out) {
      ASSERT_TRUE(std::isfinite(x));
    }
    ExpectClose(high_out, ref_out, 2e-4f, "case B BF16 outlier");
  }

  // Case C: Multi-split combine (splits > 1, natural-log reference export).
  for (int32_t q_type : {kLiteRtNvidiaQsaFloat32, kLiteRtNvidiaQsaFloat16,
                         kLiteRtNvidiaQsaBFloat16}) {
    ref::AttentionShape shape;
    shape.rows = 4;
    shape.q_heads = 16;
    shape.kv_heads = 2;
    shape.head_dim = 256;
    shape.cache_len = 8192;
    shape.block_topk = 512;
    shape.scale = 1.0f / 16.0f;
    shape.value_columns = false;

    AttentionCase c = MakeAttentionCase(shape, 520 + q_type);
    c.q_type = q_type;
    if (q_type == kLiteRtNvidiaQsaFloat32) {
      c.q = AsType(c.q, kLiteRtNvidiaQsaFloat16).held;
    }
    c.cache_type = kLiteRtNvidiaQsaCacheInt8;
    c.k_scale = 0.008f;
    c.v_scale = 0.015f;
    c.bool_mask = true;
    const int pos0 = shape.cache_len - shape.rows - 3;
    c.mask.Causal(pos0, shape.rows);
    SelectRandomBlocks(c, pos0, 530 + q_type);

    c.int8_tiled = 0;
    const std::vector<float> ref_out = RunAttention(c);
    c.int8_tiled = 2;
    const std::vector<float> high_out = RunAttention(c);
    const std::string what = "case C splits>1 q_type=" + std::to_string(q_type);
    const float tol = q_type == kLiteRtNvidiaQsaFloat32   ? 2e-4f
                      : q_type == kLiteRtNvidiaQsaFloat16 ? 1.5e-3f
                                                          : 1e-2f;
    ExpectClose(high_out, ref_out, tol, what);
    EXPECT_LT(relative_rms(high_out, ref_out), 5e-4) << what;
  }

  // Case D: Leading all-masked chunks (reference stays -INFINITY across chunks
  // before the first visible key) and a completely masked row (exact zeros,
  // never NaN).
  for (int32_t q_type : {kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaBFloat16}) {
    ref::AttentionShape shape;
    shape.rows = 3;
    shape.q_heads = 4;
    shape.kv_heads = 1;
    shape.head_dim = 128;
    shape.cache_len = 128;
    shape.block_topk = 16;
    shape.scale = 1.0f / std::sqrt(128.0f);
    shape.value_columns = false;

    AttentionCase c = MakeAttentionCase(shape, 610 + q_type);
    c.q_type = q_type;
    c.cache_type = kLiteRtNvidiaQsaCacheInt8;
    c.k_scale = 0.01f;
    c.v_scale = 0.02f;
    c.bool_mask = true;
    c.topk.resize(static_cast<size_t>(shape.rows) * shape.block_topk);
    for (int r = 0; r < shape.rows; ++r) {
      for (int b = 0; b < shape.block_topk; ++b) {
        c.topk[r * shape.block_topk + b] = b;
      }
    }
    // Row 0 sees tokens [0, 32) (chunks 0..1), row 1 sees only [32, 64)
    // (chunks 0..1 are completely masked for row 1!), row 2 sees nothing.
    c.mask = HostMask(shape.rows, shape.cache_len);
    for (int t = 0; t < 32; ++t) c.mask.Set(0, t, true);
    for (int t = 32; t < 64; ++t) c.mask.Set(1, t, true);

    c.int8_tiled = 0;
    const std::vector<float> ref_out = RunAttention(c);
    c.int8_tiled = 2;
    const std::vector<float> high_out = RunAttention(c);
    for (float x : high_out) ASSERT_TRUE(std::isfinite(x));
    const size_t row_elems =
        static_cast<size_t>(shape.q_heads) * shape.head_dim;
    for (size_t i = 2 * row_elems; i < 3 * row_elems; ++i) {
      EXPECT_EQ(high_out[i], 0.0f) << "empty row elem " << i;
    }
    const float tol = q_type == kLiteRtNvidiaQsaFloat16 ? 1.5e-3f : 1e-2f;
    ExpectClose(high_out, ref_out, tol,
                "case D masked chunks q_type=" + std::to_string(q_type));
    EXPECT_LT(relative_rms(high_out, ref_out), 5e-4);
  }
}

// Reproduces [C6]: multi-row FP16-cache QSA prefill (rows >= 2) must match
// single-row decode (QsaAttendRowKernel) and the FP64 reference tightly,
// closing the lazy +11 log2 headroom / single-FP16 weight drift across both
// competing-peak layouts and long contexts (pos = 1024..65536).
TEST(QsaAttentionTest, Fp16CachePrefillMatchesDecodeAndReference) {
  const auto relative_rms = [](const std::vector<float>& a,
                               const std::vector<float>& b) {
    double err = 0.0;
    double ref_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
      const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
      err += d * d;
      ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return ref_sq > 0.0 ? std::sqrt(err / ref_sq) : std::sqrt(err);
  };

  // Case A: Early sink + competing late peaks within +10.5 log2 deferred
  // headroom over FP16 caches (dim = 256, cache_len = 512). Compare multi-row
  // prefill (rows = 4) against single-row decode (rows = 1) and FP64 ref.
  {
    ref::AttentionShape shape;
    shape.rows = 4;
    shape.q_heads = 2;
    shape.kv_heads = 1;
    shape.head_dim = 256;
    shape.cache_len = 512;
    shape.block_topk = 128;
    shape.scale = 1.0f / 16.0f;
    shape.value_columns = false;

    AttentionCase base;
    base.shape = shape;
    base.cache_type = kLiteRtNvidiaQsaFloat16;
    base.bool_mask = true;
    Random rng(1314);
    const std::vector<float> q_base =
        AsType(rng.Values(shape.head_dim, -2.5f, 2.5f), kLiteRtNvidiaQsaFloat16)
            .held;
    base.q.reserve(static_cast<size_t>(shape.q_heads) * shape.rows *
                   shape.head_dim);
    for (int i = 0; i < shape.q_heads * shape.rows; ++i) {
      base.q.insert(base.q.end(), q_base.begin(), q_base.end());
    }
    base.k =
        AsType(rng.Values(static_cast<size_t>(shape.cache_len) * shape.head_dim,
                          -0.4f, 0.4f),
               kLiteRtNvidiaQsaFloat16)
            .held;
    base.v =
        AsType(rng.Values(static_cast<size_t>(shape.cache_len) * shape.head_dim,
                          -2.0f, 2.0f),
               kLiteRtNvidiaQsaFloat16)
            .held;
    double sum_abs_q = 0.0;
    for (int d = 0; d < shape.head_dim; ++d) sum_abs_q += std::fabs(q_base[d]);
    const float k_unit = shape.scale * 0.02f * static_cast<float>(sum_abs_q);
    const int c0 =
        std::clamp(static_cast<int>(std::lround(5.0f / k_unit)), 1, 127);
    const int c1 =
        std::clamp(static_cast<int>(std::lround(12.35f / k_unit)), 2, 127);
    for (int d = 0; d < shape.head_dim; ++d) {
      const float sign = q_base[d] >= 0.0f ? 1.0f : -1.0f;
      base.k[0 * shape.head_dim + d] =
          ref::RoundToHalf(sign * static_cast<float>(c0) * 0.02f);
      base.k[300 * shape.head_dim + d] =
          ref::RoundToHalf(sign * static_cast<float>(c1) * 0.02f);
      base.k[301 * shape.head_dim + d] =
          ref::RoundToHalf(sign * static_cast<float>(c1) * 0.02f);
      const float alt = (d % 2 == 0) ? 3.6f : -3.6f;
      base.v[0 * shape.head_dim + d] = 3.0f;
      base.v[300 * shape.head_dim + d] = ref::RoundToHalf(alt);
      base.v[301 * shape.head_dim + d] = ref::RoundToHalf(-alt);
    }
    base.k[300 * shape.head_dim + 0] =
        ref::RoundToHalf(base.k[300 * shape.head_dim + 0] -
                         (q_base[0] >= 0.0f ? 0.02f : -0.02f));
    base.k[301 * shape.head_dim + 1] =
        ref::RoundToHalf(base.k[301 * shape.head_dim + 1] -
                         (q_base[1] >= 0.0f ? 0.04f : -0.04f));
    base.topk.resize(static_cast<size_t>(shape.rows) * shape.block_topk);
    for (int r = 0; r < shape.rows; ++r) {
      for (int b = 0; b < shape.block_topk; ++b) {
        base.topk[static_cast<size_t>(r) * shape.block_topk + b] = b;
      }
    }
    base.mask = HostMask(shape.rows, shape.cache_len);
    base.mask.Causal(shape.cache_len - 1, shape.rows);

    for (int32_t q_type : {kLiteRtNvidiaQsaFloat32, kLiteRtNvidiaQsaFloat16}) {
      AttentionCase prefill = base;
      prefill.q_type = q_type;
      const std::vector<float> prefill_out = RunAttention(prefill);

      // Extract row 0 and compare against single-row decode
      // (QsaAttendRowKernel) and FP64 reference.
      AttentionCase decode = prefill;
      decode.shape.rows = 1;
      decode.q.clear();
      for (int h = 0; h < shape.q_heads; ++h) {
        const float* row = prefill.q.data() +
                           static_cast<size_t>(h) * shape.rows * shape.head_dim;
        decode.q.insert(decode.q.end(), row, row + shape.head_dim);
      }
      decode.topk.assign(prefill.topk.begin(),
                         prefill.topk.begin() + shape.block_topk);
      decode.mask = HostMask(1, shape.cache_len);
      decode.mask.Causal(shape.cache_len - 1, 1);
      const std::vector<float> decode_out = RunAttention(decode);
      const auto decode_mask = decode.mask.View(true);
      const std::vector<float> ref_out = ref::SparseAttention(
          decode.shape, AsType(decode.q, q_type).held, decode.k, decode.v,
          decode.topk, [&](int r, int t) { return decode_mask.Visible(r, t); });

      const size_t row_elems =
          static_cast<size_t>(shape.q_heads) * shape.head_dim;
      const std::vector<float> prefill_row0(prefill_out.begin(),
                                            prefill_out.begin() + row_elems);
      const float tol = q_type == kLiteRtNvidiaQsaFloat32 ? 5e-5f : 2e-4f;
      const std::string label =
          "FP16 cache competing peaks q_type=" + std::to_string(q_type);
      ExpectClose(prefill_row0, decode_out, tol, label + " vs decode");
      ExpectClose(prefill_row0, ref_out, tol, label + " vs ref");
      EXPECT_LT(relative_rms(prefill_row0, decode_out),
                q_type == kLiteRtNvidiaQsaFloat32 ? 5e-4 : 2e-3)
          << label;
    }
  }

  // Case B: Long-context multi-split parity (pos = 1024..65536, cache_len =
  // 65536, block_topk = 512, rows = 8 prefill vs rows = 1 decode vs FP64 ref).
  for (int pos0 : {1024, 65500}) {
    ref::AttentionShape shape;
    shape.rows = 8;
    shape.q_heads = 16;
    shape.kv_heads = 2;
    shape.head_dim = 256;
    shape.cache_len = 65536;
    shape.block_topk = 512;
    shape.scale = 1.0f / 16.0f;
    shape.value_columns = false;

    AttentionCase prefill = MakeAttentionCase(shape, 1400 + pos0);
    prefill.q_type = kLiteRtNvidiaQsaFloat16;
    prefill.cache_type = kLiteRtNvidiaQsaFloat16;
    prefill.q = AsType(prefill.q, prefill.q_type).held;
    prefill.k = AsType(prefill.k, prefill.cache_type).held;
    prefill.v = AsType(prefill.v, prefill.cache_type).held;
    prefill.bool_mask = true;
    prefill.mask.Causal(pos0, shape.rows);
    SelectRandomBlocks(prefill, pos0, 1401 + pos0);

    const std::vector<float> prefill_out = RunAttention(prefill);
    const size_t row_elems =
        static_cast<size_t>(shape.q_heads) * shape.head_dim;
    for (int r : {0, 7}) {
      AttentionCase decode = prefill;
      decode.shape.rows = 1;
      decode.q.clear();
      for (int h = 0; h < shape.q_heads; ++h) {
        const float* row =
            prefill.q.data() +
            (static_cast<size_t>(h) * shape.rows + r) * shape.head_dim;
        decode.q.insert(decode.q.end(), row, row + shape.head_dim);
      }
      decode.topk.assign(
          prefill.topk.begin() + static_cast<size_t>(r) * shape.block_topk,
          prefill.topk.begin() + static_cast<size_t>(r + 1) * shape.block_topk);
      decode.mask = HostMask(1, shape.cache_len);
      decode.mask.Causal(pos0 + r, 1);
      const std::vector<float> decode_out = RunAttention(decode);
      const auto decode_mask = decode.mask.View(true);
      const std::vector<float> ref_out = ref::SparseAttention(
          decode.shape, decode.q, decode.k, decode.v, decode.topk,
          [&](int row, int t) { return decode_mask.Visible(row, t); });
      const std::vector<float> prefill_row(
          prefill_out.begin() + static_cast<size_t>(r) * row_elems,
          prefill_out.begin() + static_cast<size_t>(r + 1) * row_elems);
      const std::string label = "FP16 cache long pos=" + std::to_string(pos0) +
                                " row=" + std::to_string(r);
      ExpectClose(prefill_row, decode_out, 5e-4f, label + " vs decode");
      ExpectClose(prefill_row, ref_out, 5e-4f, label + " vs ref");
      EXPECT_LT(relative_rms(prefill_row, decode_out), 5e-4) << label;
    }
  }
}

// The row model: a linear chain gives what the mask gives; a tree's rows see
// their ancestors' keys at their scratch indices; two slots in one buffer.
// The row model on the CUDA-core path (FP32 caches) and on the tensor-core
// path (FP16 caches, values as rows).
void CheckRowModel(int32_t cache_type) {
  const bool tensor_cores = cache_type == kLiteRtNvidiaQsaFloat16;
  const float tolerance = tensor_cores ? 2e-3f : 2e-5f;
  ref::AttentionShape shape;
  shape.rows = 6;
  shape.q_heads = 8;
  shape.kv_heads = 2;
  shape.head_dim = 128;
  shape.cache_len = 256;
  shape.block_topk = 8;
  shape.scale = 0.1f;
  const int context = 101;  // committed keys [0, 101)

  // Linear chain: rows at 101..106 written at their positions.
  AttentionCase c = MakeAttentionCase(shape, 9);
  c.cache_type = cache_type;
  c.k = AsType(c.k, cache_type).held;
  c.v = AsType(c.v, cache_type).held;
  c.mask.Causal(context, 6);
  SelectRandomBlocks(c, context, 10);
  std::vector<int32_t> context_len(6, context);
  std::vector<int32_t> write_index(6);
  for (int j = 0; j < 6; ++j) write_index[j] = context + j;
  Device context_d = Upload(context_len), write_d = Upload(write_index);
  LiteRtNvidiaQsaRows rows = {};
  rows.context_len = static_cast<const int32_t*>(context_d.get());
  rows.write_index = static_cast<const int32_t*>(write_d.get());
  ExpectClose(RunAttention(c, &rows), RunAttention(c),
              tensor_cores ? 1e-3f : 1e-6f, "linear chain");

  // A tree: 0 is the root, 1 and 2 its children, 3 under 1, 4 and 5 under
  // 2; rows write to scratch indices 200 + j.
  const int parent[6] = {-1, 0, 0, 1, 2, 2};
  std::vector<uint64_t> ancestors(6, 0);
  for (int j = 0; j < 6; ++j) {
    for (int a = j; a >= 0; a = parent[a]) ancestors[j] |= uint64_t{1} << a;
    write_index[j] = 200 + j;
  }
  Device ancestors_d = Upload(ancestors);
  Device tree_write_d = Upload(write_index);
  rows.ancestors = static_cast<const uint64_t*>(ancestors_d.get());
  rows.write_index = static_cast<const int32_t*>(tree_write_d.get());
  const auto visible = [&](int row, int token) {
    if (token < context) return true;
    for (int j = 0; j < 6; ++j) {
      if (((ancestors[row] >> j) & 1u) != 0 && write_index[j] == token) {
        return true;
      }
    }
    return false;
  };
  const std::vector<float> tree_want =
      ref::SparseAttention(c.shape, c.q, c.k, c.v, c.topk, visible);
  ExpectClose(RunAttention(c, &rows), tree_want, tolerance, "tree");

  // Two slots: rows 0..2 in slot 0, 3..5 in slot 1, each a linear chain of
  // its own; slot 1's caches follow slot 0's in the same buffers.
  AttentionCase slots = c;
  const size_t per_slot =
      static_cast<size_t>(shape.kv_heads) * shape.cache_len * shape.head_dim;
  Random random(12);
  const std::vector<float> k1 =
      AsType(random.Values(per_slot, -1.0f, 1.0f), cache_type).held;
  const std::vector<float> v1 =
      AsType(random.Values(per_slot, -1.0f, 1.0f), cache_type).held;
  slots.k.insert(slots.k.end(), k1.begin(), k1.end());
  slots.v.insert(slots.v.end(), v1.begin(), v1.end());
  std::vector<int32_t> slot_of = {0, 0, 0, 1, 1, 1};
  std::vector<int32_t> slot_context = {context, context, context, 60, 60, 60};
  std::vector<int32_t> slot_write = {context, context + 1, context + 2,
                                     60,      61,          62};
  Device slot_d = Upload(slot_of), slot_context_d = Upload(slot_context);
  Device slot_write_d = Upload(slot_write);
  LiteRtNvidiaQsaRows slot_rows = {};
  slot_rows.context_len = static_cast<const int32_t*>(slot_context_d.get());
  slot_rows.write_index = static_cast<const int32_t*>(slot_write_d.get());
  slot_rows.slot = static_cast<const int32_t*>(slot_d.get());
  slot_rows.slot_stride = static_cast<int64_t>(per_slot);
  const std::vector<float> got = RunAttention(slots, &slot_rows);
  for (int slot = 0; slot < 2; ++slot) {
    AttentionCase one = c;
    one.shape.rows = 3;
    one.q.clear();
    for (int h = 0; h < shape.q_heads; ++h) {
      for (int r = 0; r < 3; ++r) {
        const float* row =
            c.q.data() + (static_cast<size_t>(h) * 6 + slot * 3 + r) * 128;
        one.q.insert(one.q.end(), row, row + 128);
      }
    }
    one.topk.assign(c.topk.begin() + slot * 3 * 8,
                    c.topk.begin() + (slot * 3 + 3) * 8);
    if (slot == 1) {
      one.k = k1;
      one.v = v1;
    }
    const int base = slot_context[slot * 3];
    const auto want = ref::SparseAttention(
        one.shape, one.q, one.k, one.v, one.topk,
        [&](int row, int token) { return token <= base + row; });
    const std::vector<float> slice(
        got.begin() + static_cast<size_t>(slot) * 3 * 8 * 128,
        got.begin() + static_cast<size_t>(slot + 1) * 3 * 8 * 128);
    ExpectClose(slice, want, tolerance, "slot " + std::to_string(slot));
  }
}

TEST(QsaAttentionTest, RowModelLinearChainTreeAndSlots) {
  CheckRowModel(kLiteRtNvidiaQsaFloat32);
  CheckRowModel(kLiteRtNvidiaQsaFloat16);
}

// Batched decode: a row per slot, each slot's caches its own.
TEST(QsaAttentionTest, RowModelBatchedDecode) {
  ref::AttentionShape shape;
  shape.rows = 5;
  shape.q_heads = 8;
  shape.kv_heads = 2;
  shape.head_dim = 128;
  shape.cache_len = 512;
  shape.block_topk = 16;
  shape.scale = 0.1f;
  for (int32_t cache_type :
       {kLiteRtNvidiaQsaFloat32, kLiteRtNvidiaQsaFloat16}) {
    const size_t per_slot =
        static_cast<size_t>(shape.kv_heads) * shape.cache_len * shape.head_dim;
    AttentionCase c = MakeAttentionCase(shape, 31);
    c.cache_type = cache_type;
    Random random(32);
    c.k = AsType(random.Values(per_slot * 5, -1.0f, 1.0f), cache_type).held;
    c.v = AsType(random.Values(per_slot * 5, -1.0f, 1.0f), cache_type).held;
    const std::vector<int32_t> slot_of = {3, 0, 4, 1, 2};
    const std::vector<int32_t> context_len = {300, 17, 511, 64, 129};
    std::vector<int32_t> write_index(5);
    for (int r = 0; r < 5; ++r) write_index[r] = context_len[r];
    c.mask.Causal(0, 0);
    SelectRandomBlocks(c, 0, 33);
    for (int r = 0; r < 5; ++r) {
      // Complete blocks below each row's own position.
      Random pick(40 + r);
      const int complete = (context_len[r] + 1) / 4;
      for (int i = 0; i < shape.block_topk; ++i) {
        c.topk[static_cast<size_t>(r) * shape.block_topk + i] =
            i < complete ? pick.Int(0, complete - 1) : -1;
      }
    }
    Device slot_d = Upload(slot_of), context_d = Upload(context_len);
    Device write_d = Upload(write_index);
    LiteRtNvidiaQsaRows rows = {};
    rows.context_len = static_cast<const int32_t*>(context_d.get());
    rows.write_index = static_cast<const int32_t*>(write_d.get());
    rows.slot = static_cast<const int32_t*>(slot_d.get());
    rows.slot_stride = static_cast<int64_t>(per_slot);
    const std::vector<float> got = RunAttention(c, &rows);
    for (int r = 0; r < 5; ++r) {
      AttentionCase one = c;
      one.shape.rows = 1;
      one.q.clear();
      for (int h = 0; h < shape.q_heads; ++h) {
        const float* row =
            c.q.data() + (static_cast<size_t>(h) * 5 + r) * shape.head_dim;
        one.q.insert(one.q.end(), row, row + shape.head_dim);
      }
      one.topk.assign(c.topk.begin() + r * shape.block_topk,
                      c.topk.begin() + (r + 1) * shape.block_topk);
      one.k.assign(c.k.begin() + slot_of[r] * per_slot,
                   c.k.begin() + (slot_of[r] + 1) * per_slot);
      one.v.assign(c.v.begin() + slot_of[r] * per_slot,
                   c.v.begin() + (slot_of[r] + 1) * per_slot);
      const int position = context_len[r];
      const auto want = ref::SparseAttention(
          one.shape, one.q, one.k, one.v, one.topk,
          [&](int, int token) { return token <= position; });
      const size_t width = static_cast<size_t>(shape.q_heads) * shape.head_dim;
      const std::vector<float> slice(got.begin() + r * width,
                                     got.begin() + (r + 1) * width);
      ExpectClose(slice, want,
                  cache_type == kLiteRtNvidiaQsaFloat16 ? 2e-3f : 2e-5f,
                  "batched row " + std::to_string(r));
    }
  }
}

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

TEST(QsaAttentionTest, QsaDecodeFastBitExact) {
  ScopedQsaInt8DecodeRow row_off(0);

  struct FastCase {
    int dim;
    int q_heads;
    int kv_heads;
    int cache_len;
    int block_topk;
    int32_t cache_type;
    bool value_columns;
    bool bool_mask;
    int32_t q_type;
  };
  const FastCase cases[] = {
      {64, 4, 1, 2048, 32, kLiteRtNvidiaQsaCacheInt8, false, true,
       kLiteRtNvidiaQsaFloat32},
      {128, 8, 2, 16403, 128, kLiteRtNvidiaQsaCacheInt8, false, false,
       kLiteRtNvidiaQsaFloat16},
      {256, 16, 2, 32771, 512, kLiteRtNvidiaQsaCacheInt8, false, true,
       kLiteRtNvidiaQsaBFloat16},
      {256, 16, 2, 20483, 512, kLiteRtNvidiaQsaCacheInt8, true, true,
       kLiteRtNvidiaQsaBFloat16},
      {128, 8, 2, 16384, 256, kLiteRtNvidiaQsaFloat16, false, true,
       kLiteRtNvidiaQsaFloat16},
      {256, 8, 2, 16384, 256, kLiteRtNvidiaQsaFloat32, false, true,
       kLiteRtNvidiaQsaFloat32},
  };

  int seed = 1100;
  for (const FastCase& fc : cases) {
    ++seed;
    ref::AttentionShape shape;
    shape.rows = 1;
    shape.q_heads = fc.q_heads;
    shape.kv_heads = fc.kv_heads;
    shape.head_dim = fc.dim;
    shape.cache_len = fc.cache_len;
    shape.block_topk = fc.block_topk;
    shape.scale = 1.0f / std::sqrt(static_cast<float>(fc.dim));
    shape.value_columns = fc.value_columns;

    AttentionCase c = MakeAttentionCase(shape, seed);
    c.q_type = fc.q_type;
    c.cache_type = fc.cache_type;
    if (fc.cache_type == kLiteRtNvidiaQsaCacheInt8) {
      c.k_scale = 0.0073f;
      c.v_scale = 0.0119f;
    }
    c.bool_mask = fc.bool_mask;
    const int pos0 = fc.cache_len - 7;
    c.mask.Causal(pos0, 1, seed % 2 == 0 ? 4099 : 0);
    SelectRandomBlocks(c, pos0, seed + 50);

    std::vector<float> base_out, fast_out;
    {
      ScopedQsaDecodeFast off(0);
      base_out = RunAttention(c);
    }
    {
      ScopedQsaDecodeFast on(1);
      fast_out = RunAttention(c);
    }
    ASSERT_EQ(fast_out.size(), base_out.size());
    EXPECT_EQ(std::memcmp(fast_out.data(), base_out.data(),
                          fast_out.size() * sizeof(float)),
              0)
        << "mask parity dim=" << fc.dim << " cache_len=" << fc.cache_len
        << " type=" << fc.cache_type << " cols=" << fc.value_columns;

    if (fc.cache_type == kLiteRtNvidiaQsaCacheInt8) {
      AttentionCase reals = c;
      reals.cache_type = kLiteRtNvidiaQsaFloat32;
      reals.k = AsCache(c.k, c.cache_type, c.k_scale).held;
      reals.v = AsCache(c.v, c.cache_type, c.v_scale).held;
      ScopedQsaDecodeFast on(1);
      const std::vector<float> fp32_reals = RunAttention(reals);
      EXPECT_EQ(std::memcmp(fast_out.data(), fp32_reals.data(),
                            fast_out.size() * sizeof(float)),
                0)
          << "fp32 reals parity dim=" << fc.dim;
    }
  }

  // Row-model single-row decode fast path bit-exactness across boundary cases:
  // non-multiple-of-4 context, write_index in the tail vs separate block,
  // ancestors bit 0 set vs cleared, and multi-slot offset.
  for (int32_t cache_type :
       std::vector<int32_t>{kLiteRtNvidiaQsaCacheInt8, kLiteRtNvidiaQsaFloat16,
                            kLiteRtNvidiaQsaFloat32}) {
    for (int test_case = 0; test_case < 4; ++test_case) {
      ref::AttentionShape shape;
      shape.rows = 1;
      shape.q_heads = 8;
      shape.kv_heads = 2;
      shape.head_dim = 128;
      shape.cache_len = 259;  // past a multiple of 4
      shape.block_topk = 32;
      shape.scale = 1.0f / std::sqrt(128.0f);
      AttentionCase c = MakeAttentionCase(shape, 1200 + test_case + cache_type);
      c.q_type = kLiteRtNvidiaQsaFloat32;
      c.cache_type = cache_type;
      if (cache_type == kLiteRtNvidiaQsaCacheInt8) {
        c.k_scale = 0.008f;
        c.v_scale = 0.013f;
      }
      const size_t per_slot = static_cast<size_t>(shape.kv_heads) *
                              shape.cache_len * shape.head_dim;
      c.k.resize(per_slot * 2);
      c.v.resize(per_slot * 2);
      std::copy(c.k.begin(), c.k.begin() + per_slot, c.k.begin() + per_slot);
      std::copy(c.v.begin(), c.v.begin() + per_slot, c.v.begin() + per_slot);

      const int32_t ctx = test_case == 0 ? 198 : (test_case == 1 ? 259 : 196);
      const int32_t write_idx =
          test_case == 0 ? 199 : (test_case == 2 ? 251 : 258);
      const uint64_t anc = test_case == 3 ? 0ull : 1ull;
      SelectRandomBlocks(c, std::min(ctx, shape.cache_len), 1250 + test_case);

      std::vector<int32_t> ctx_v = {ctx};
      std::vector<int32_t> write_v = {write_idx};
      std::vector<uint64_t> anc_v = {anc};
      std::vector<int32_t> slot_v = {test_case == 2 ? 1 : 0};
      Device ctx_d = Upload(ctx_v), write_d = Upload(write_v);
      Device anc_d = Upload(anc_v), slot_d = Upload(slot_v);
      LiteRtNvidiaQsaRows rows = {};
      rows.context_len = static_cast<const int32_t*>(ctx_d.get());
      rows.write_index = static_cast<const int32_t*>(write_d.get());
      rows.ancestors =
          test_case == 1 ? nullptr : static_cast<const uint64_t*>(anc_d.get());
      rows.slot = static_cast<const int32_t*>(slot_d.get());
      rows.slot_stride = static_cast<int64_t>(per_slot);

      std::vector<float> base_out, fast_out;
      {
        ScopedQsaDecodeFast off(0);
        base_out = RunAttention(c, &rows);
      }
      {
        ScopedQsaDecodeFast on(1);
        fast_out = RunAttention(c, &rows);
      }
      ASSERT_EQ(fast_out.size(), base_out.size());
      EXPECT_EQ(std::memcmp(fast_out.data(), base_out.data(),
                            fast_out.size() * sizeof(float)),
                0)
          << "row_model type=" << cache_type << " case=" << test_case;
    }
  }
}

TEST(QsaAttentionTest, Int8DecodeRowMatchesReferenceAndFitsLegacyWorkspace) {
  // Workspace invariance across single-row decode shapes (2k..256k): enabling
  // the single-row INT8 kernel never exceeds legacy CUDA-core workspace bytes.
  for (int cache_len : {2048, 8192, 32768, 131072, 262144}) {
    for (int kv_heads : {1, 2, 4, 8}) {
      for (int group : {1, 4, 6, 8, 12}) {
        for (int block_topk : {1, 14, 16, 64, 512, 1024}) {
          if (block_topk * 4 > cache_len) continue;
          for (int head_dim : {64, 128, 256}) {
            LiteRtNvidiaQsaAttentionParams p = {};
            p.rows = 1;
            p.q_heads = kv_heads * group;
            p.kv_heads = kv_heads;
            p.head_dim = head_dim;
            p.cache_len = cache_len;
            p.block_topk = block_topk;
            p.q_type = kLiteRtNvidiaQsaBFloat16;
            p.cache_type = kLiteRtNvidiaQsaCacheInt8;
            p.value_columns = 0;
            p.mask_type = kLiteRtNvidiaQsaMaskBool;
            p.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            p.k_scale = 0.01f;
            p.v_scale = 0.02f;
            p.int8_tiled = 2;

            size_t ws_off = 0, ws_on = 0;
            {
              ScopedQsaInt8DecodeRow guard(0);
              ws_off = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
            }
            {
              ScopedQsaInt8DecodeRow guard(1);
              ws_on = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
            }
            ASSERT_EQ(ws_on, ws_off)
                << "cache=" << cache_len << " kv=" << kv_heads
                << " group=" << group << " topk=" << block_topk
                << " dim=" << head_dim;
          }
        }
      }
    }
  }

  // Numerical parity against FP32 reference and legacy INT8 CUDA-core path.
  int seed = 1400;
  for (int dim : {64, 128, 256}) {
    for (int topk : {1, 14, 15, 64, 512, 1000}) {
      for (int32_t q_type : std::vector<int32_t>{kLiteRtNvidiaQsaFloat32,
                                                 kLiteRtNvidiaQsaFloat16,
                                                 kLiteRtNvidiaQsaBFloat16}) {
        ++seed;
        ref::AttentionShape shape;
        shape.rows = 1;
        shape.kv_heads = std::vector<int>{1, 2, 4}[seed % 3];
        shape.q_heads =
            shape.kv_heads * std::vector<int>{1, 6, 8, 12}[seed % 4];
        shape.head_dim = dim;
        shape.cache_len = std::vector<int>{4096, 4099, 32771}[seed % 3];
        shape.block_topk = topk;
        shape.scale = 1.0f / std::sqrt(static_cast<float>(dim));
        shape.value_columns = false;

        AttentionCase c = MakeAttentionCase(shape, seed);
        c.q_type = q_type;
        c.cache_type = kLiteRtNvidiaQsaCacheInt8;
        c.k_scale = 0.0067f;
        c.v_scale = 0.0113f;
        c.int8_tiled = 2;
        c.bool_mask = seed % 3 != 0;
        const int pos0 = shape.cache_len - 1 - (seed % 7);
        c.mask.Causal(pos0, 1, seed % 5 == 0 ? 2001 : 0);
        if (seed % 2 == 0) {
          for (int b = 3; 4 * b + 2 < pos0; b += 17) {
            c.mask.Set(0, 4 * b + 2, false);
          }
        }
        SelectRandomBlocks(c, pos0, seed + 10);
        auto end = std::find(c.topk.begin(), c.topk.end(), -1);
        std::sort(c.topk.begin(), end);
        if (topk >= 16 && seed % 2 == 1) {
          std::swap(c.topk[1], c.topk[topk - 2]);
          c.topk[topk - 1] = c.topk[0];
        }

        std::vector<float> got_row;
        {
          ScopedQsaDecodeFast fast_on(1);
          ScopedQsaInt8DecodeRow row_on(1);
          got_row = RunAttention(c);
        }
        const float tol = q_type == kLiteRtNvidiaQsaFloat32   ? 2e-5f
                          : q_type == kLiteRtNvidiaQsaFloat16 ? 2e-3f
                                                              : 1e-2f;
        const auto mask_view = c.mask.View(c.bool_mask);
        int extra_blocks = 0;
        const int all_blocks = (shape.cache_len + 3) / 4;
        for (int b = 0; b < all_blocks; ++b) {
          uint32_t seen = 0;
          for (int t = 0; t < 4 && 4 * b + t < shape.cache_len; ++t) {
            if (mask_view.Visible(0, 4 * b + t)) seen |= 1u << t;
          }
          if (seen != 0 && seen != 0xFu) ++extra_blocks;
        }
        // QsaListKernel caps unrequested partly-seen blocks at kMaxExtraBlocks
        // (64), whereas QsaAttendRowKernel handles all of them against ref.
        if (extra_blocks <= 64) {
          std::vector<float> got_legacy;
          {
            ScopedQsaDecodeFast fast_on(1);
            ScopedQsaInt8DecodeRow row_off(0);
            got_legacy = RunAttention(c);
          }
          ExpectClose(got_row, got_legacy, tol,
                      "int8 row vs legacy dim=" + std::to_string(dim) +
                          " topk=" + std::to_string(topk));
        }

        const std::vector<float> ref_out = ref::SparseAttention(
            c.shape, AsType(c.q, c.q_type).held,
            AsCache(c.k, c.cache_type, c.k_scale).held,
            AsCache(c.v, c.cache_type, c.v_scale).held, c.topk,
            [&](int r, int t) { return mask_view.Visible(r, t); });
        ExpectClose(got_row, ref_out, tol,
                    "int8 row vs ref dim=" + std::to_string(dim) +
                        " topk=" + std::to_string(topk));
      }
    }
  }

  // Row-model parity (ancestors, non-multiple cache_len, slot stride).
  for (int32_t q_type : std::vector<int32_t>{kLiteRtNvidiaQsaFloat32,
                                             kLiteRtNvidiaQsaBFloat16}) {
    ref::AttentionShape shape;
    shape.rows = 1;
    shape.q_heads = 16;
    shape.kv_heads = 2;
    shape.head_dim = 256;
    shape.cache_len = 2051;
    shape.block_topk = 512;
    shape.scale = 1.0f / 16.0f;
    AttentionCase rm = MakeAttentionCase(shape, 1599 + q_type);
    rm.q_type = q_type;
    rm.cache_type = kLiteRtNvidiaQsaCacheInt8;
    rm.k_scale = 0.008f;
    rm.v_scale = 0.015f;
    rm.int8_tiled = 2;
    const int32_t ctx = 2046;
    SelectRandomBlocks(rm, ctx, 1600 + q_type);
    std::vector<int32_t> ctx_v = {ctx}, write_v = {2049};
    std::vector<uint64_t> anc_v = {1ull};
    Device ctx_d = Upload(ctx_v), write_d = Upload(write_v),
           anc_d = Upload(anc_v);
    LiteRtNvidiaQsaRows rows = {};
    rows.context_len = static_cast<const int32_t*>(ctx_d.get());
    rows.write_index = static_cast<const int32_t*>(write_d.get());
    rows.ancestors = static_cast<const uint64_t*>(anc_d.get());
    std::vector<float> got_rm;
    {
      ScopedQsaDecodeFast fast_on(1);
      ScopedQsaInt8DecodeRow row_on(1);
      got_rm = RunAttention(rm, &rows);
    }
    std::vector<float> want_rm;
    {
      ScopedQsaDecodeFast fast_on(1);
      ScopedQsaInt8DecodeRow row_off(0);
      want_rm = RunAttention(rm, &rows);
    }
    const float tol = q_type == kLiteRtNvidiaQsaFloat32 ? 2e-5f : 1e-2f;
    ExpectClose(got_rm, want_rm, tol, "int8 row model");
  }
}

TEST(QsaAttentionTest, MaskRowsIntervalMatchesDirectMaskBitForBit) {
  const auto compare_attention = [&](AttentionCase c, bool poison_mask,
                                     const std::string& label) {
    SCOPED_TRACE(label);
    const Typed q = AsType(c.q, c.q_type);
    const Typed k = AsCache(c.k, c.cache_type, c.k_scale);
    const Typed v = AsCache(c.v, c.cache_type, c.v_scale);
    Device q_d = Upload(q.bytes), k_d = Upload(k.bytes), v_d = Upload(v.bytes);
    Device topk_d = Upload(c.topk);
    Device mask_d = c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);

    LiteRtNvidiaQsaAttentionParams p = {};
    p.rows = c.shape.rows;
    p.q_heads = c.shape.q_heads;
    p.kv_heads = c.shape.kv_heads;
    p.head_dim = c.shape.head_dim;
    p.cache_len = c.shape.cache_len;
    p.block_topk = c.shape.block_topk;
    p.q_type = c.q_type;
    p.cache_type = c.cache_type;
    p.value_columns = c.shape.value_columns ? 1 : 0;
    p.mask_type =
        c.bool_mask ? kLiteRtNvidiaQsaMaskBool : kLiteRtNvidiaQsaMaskFloat;
    p.scale = c.shape.scale;
    p.k_scale = c.k_scale;
    p.v_scale = c.v_scale;
    p.int8_tiled = c.int8_tiled;
    ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&p)) << label;

    const size_t ws_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&p);
    const size_t out_bytes = q.bytes.size();
    Device mr_d = Allocate(static_cast<size_t>(p.rows) * 4 * sizeof(int32_t));
    ASSERT_EQ(LiteRtNvidiaLaunchQsaMaskRows(
                  p.rows, p.cache_len, p.mask_type, mask_d.get(),
                  static_cast<int32_t*>(mr_d.get()), nullptr),
              cudaSuccess);

    Device out0 = Allocate(out_bytes), ws0 = Allocate(ws_bytes);
    ASSERT_EQ(cudaMemset(out0.get(), 0xA5, out_bytes), cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                  &p, q_d.get(), k_d.get(), v_d.get(),
                  static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                  nullptr, out0.get(), ws0.get(), nullptr),
              cudaSuccess);

    Device mask_for_mr =
        c.bool_mask ? Upload(c.mask.bools) : Upload(c.mask.floats);
    if (poison_mask) {
      const size_t mask_bytes = static_cast<size_t>(p.rows) * p.cache_len *
                                (c.bool_mask ? sizeof(uint8_t) : sizeof(float));
      ASSERT_EQ(cudaMemset(mask_for_mr.get(), 0xFF, mask_bytes), cudaSuccess);
    }

    Device out1 = Allocate(out_bytes), ws1 = Allocate(ws_bytes);
    ASSERT_EQ(cudaMemset(out1.get(), 0xA5, out_bytes), cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchQsaAttentionWithMaskRows(
                  &p, q_d.get(), k_d.get(), v_d.get(),
                  static_cast<const int32_t*>(topk_d.get()), mask_for_mr.get(),
                  static_cast<const int32_t*>(mr_d.get()), nullptr, out1.get(),
                  ws1.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got0 = Download<uint8_t>(out0, out_bytes);
    const auto got1 = Download<uint8_t>(out1, out_bytes);
    EXPECT_EQ(std::memcmp(got0.data(), got1.data(), out_bytes), 0) << label;
  };

  // 1) Tiled prefill (QsaRowBitmapKernel multi-slice + QsaTileListKernel +
  //    QsaAttendTileKernel) for both FP16 cache and INT8 high-precision tiled
  //    cache, across multi-slice cache_len=20000 (2 slices of 4096 blocks) and
  //    short trailing block cache_len=515.
  for (const bool int8_cache : {false, true}) {
    for (const int cache_len : {515, 20000}) {
      ref::AttentionShape s;
      s.rows = 32;
      s.q_heads = 8;
      s.kv_heads = 2;
      s.head_dim = 128;
      s.cache_len = cache_len;
      s.block_topk = 64;
      s.scale = 1.0f / std::sqrt(128.0f);
      s.value_columns = false;

      // All-interval batch (causal + windowed + right-padded) with poisoned
      // dense mask verifying zero reads of the byte mask.
      AttentionCase c = MakeAttentionCase(s, 1700 + cache_len + int8_cache);
      c.q_type = kLiteRtNvidiaQsaBFloat16;
      c.cache_type =
          int8_cache ? kLiteRtNvidiaQsaCacheInt8 : kLiteRtNvidiaQsaFloat16;
      if (int8_cache) {
        c.k_scale = 0.008f;
        c.v_scale = 0.012f;
        c.int8_tiled = 2;
      }
      const int pos0 = cache_len - 25;
      c.mask.Causal(pos0, /*valid=*/25,
                    /*window=*/cache_len > 1000 ? 15003 : 301);
      SelectRandomBlocks(c, pos0 + 24, 1710 + cache_len);
      // Include one boundary block in topk to exercise partly-seen exclusion.
      if (c.topk.size() >= 2) c.topk[0] = (pos0 - 1) / 4;
      compare_attention(c, /*poison_mask=*/true,
                        std::string("tiled_interval_poisoned_int8=") +
                            std::to_string(int8_cache) +
                            "_L=" + std::to_string(cache_len));

      // Mixed batch: rows 2, 11, 20 have holes -> per-row fallback to mask.
      AttentionCase c_mix = c;
      c_mix.mask.Set(2, pos0 - 50, false);
      c_mix.mask.Set(11, pos0 - 101, false);
      c_mix.mask.Set(20, pos0 - 17, false);
      compare_attention(c_mix, /*poison_mask=*/false,
                        std::string("tiled_mixed_fallback_int8=") +
                            std::to_string(int8_cache) +
                            "_L=" + std::to_string(cache_len));
    }
  }

  // 2) Single-row decode (QsaAttendRowKernel): causal, sliding-window (both
  //    boundary blocks in one split), empty, and non-interval across FP16 &
  //    INT8 caches.
  for (const bool int8_cache : {false, true}) {
    for (const int mode : {0, 1, 2, 3}) {
      ref::AttentionShape s;
      s.rows = 1;
      s.q_heads = 8;
      s.kv_heads = 2;
      s.head_dim = 128;
      s.cache_len = 4099;
      s.block_topk = 64;
      s.scale = 1.0f / std::sqrt(128.0f);
      s.value_columns = false;
      AttentionCase c = MakeAttentionCase(s, 1800 + int8_cache * 10 + mode);
      c.q_type = kLiteRtNvidiaQsaBFloat16;
      c.cache_type =
          int8_cache ? kLiteRtNvidiaQsaCacheInt8 : kLiteRtNvidiaQsaFloat16;
      if (int8_cache) {
        c.k_scale = 0.007f;
        c.v_scale = 0.011f;
        c.int8_tiled = 2;
      }
      const int pos0 = 4098;
      if (mode == 0) {
        c.mask.Causal(pos0, 1);
      } else if (mode == 1) {
        // Window with both lo%4!=0 and hi%4!=0 in the same split.
        c.mask.Causal(pos0, 1, /*window=*/522);
      } else if (mode == 2) {
        c.mask.Causal(pos0, /*valid=*/0);
      } else {
        c.mask.Causal(pos0, 1);
        c.mask.Set(0, 1003, false);
      }
      SelectRandomBlocks(c, pos0, 1820 + mode);
      compare_attention(c, /*poison_mask=*/mode != 3,
                        std::string("decode_row_int8=") +
                            std::to_string(int8_cache) +
                            "_mode=" + std::to_string(mode));
    }
  }

  // 3) CUDA-core QsaListKernel + QsaAttendKernel (FP32 cache, rows=1 and 8).
  for (const int rows : {1, 8}) {
    ref::AttentionShape s;
    s.rows = rows;
    s.q_heads = 4;
    s.kv_heads = 2;
    s.head_dim = 64;
    s.cache_len = 515;
    s.block_topk = 32;
    s.scale = 0.125f;
    s.value_columns = false;
    AttentionCase c = MakeAttentionCase(s, 1900 + rows);
    c.q_type = kLiteRtNvidiaQsaFloat32;
    c.cache_type = kLiteRtNvidiaQsaFloat32;
    c.mask.Causal(450, rows > 1 ? 6 : 1, /*window=*/173);
    SelectRandomBlocks(c, 450, 1910 + rows);
    compare_attention(c, /*poison_mask=*/true,
                      "list_fp32_poisoned_rows=" + std::to_string(rows));
    c.mask.Set(0, 400, false);
    compare_attention(c, /*poison_mask=*/false,
                      "list_fp32_mixed_rows=" + std::to_string(rows));
  }
}

struct ScopedQsaTileFetch {
  explicit ScopedQsaTileFetch(int32_t mode) {
    LiteRtNvidiaSetQsaTileFetchForTest(mode);
  }
  ~ScopedQsaTileFetch() { LiteRtNvidiaSetQsaTileFetchForTest(0); }
};

TEST(QsaAttentionTest, TiledInt8UnpackExactForAll256Int8Values) {
  ref::AttentionShape shape;
  shape.rows = 2;
  shape.q_heads = 1;
  shape.kv_heads = 1;
  shape.head_dim = 256;
  shape.cache_len = 8;
  shape.block_topk = 2;
  shape.scale = 1.0f / 256.0f;
  shape.value_columns = false;

  AttentionCase c = MakeAttentionCase(shape, 2026);
  c.cache_type = kLiteRtNvidiaQsaCacheInt8;
  c.k_scale = 1.0f;
  c.v_scale = 1.0f;
  c.bool_mask = true;
  // Token 0 holds every signed 8-bit integer [-128, 127] in K and V; token 1
  // holds the reverse ordering so row 1 probes all 256 K values in Q*K^T.
  for (int d = 0; d < 256; ++d) {
    c.k[0 * 256 + d] = static_cast<float>(d - 128);
    c.v[0 * 256 + d] = static_cast<float>(d - 128);
    c.k[1 * 256 + d] = static_cast<float>(127 - d);
    c.v[1 * 256 + d] = static_cast<float>(127 - d);
  }
  c.topk = {0, 1, 0, 1};
  c.mask = HostMask(shape.rows, shape.cache_len);
  // Row 0 sees only token 0 -> softmax weight is 1.0, output equals V[0].
  c.mask.Set(0, 0, true);
  // Row 1 sees tokens 0 and 1 -> softmax weights depend on all 256 K values.
  c.mask.Set(1, 0, true);
  c.mask.Set(1, 1, true);

  for (int32_t int8_tiled : {1, 2}) {
    for (int32_t q_type : {kLiteRtNvidiaQsaFloat32, kLiteRtNvidiaQsaFloat16,
                           kLiteRtNvidiaQsaBFloat16}) {
      c.int8_tiled = int8_tiled;
      c.q_type = q_type;
      std::vector<float> legacy_out, fast_out;
      {
        ScopedQsaTileFetch guard(1);
        legacy_out = RunAttention(c);
      }
      {
        ScopedQsaTileFetch guard(2);
        fast_out = RunAttention(c);
      }
      ASSERT_EQ(fast_out.size(), legacy_out.size());
      EXPECT_EQ(std::memcmp(fast_out.data(), legacy_out.data(),
                            fast_out.size() * sizeof(float)),
                0)
          << "int8_tiled=" << int8_tiled << " q_type=" << q_type;
      if (q_type == kLiteRtNvidiaQsaFloat32) {
        for (int d = 0; d < 256; ++d) {
          EXPECT_EQ(fast_out[d], static_cast<float>(d - 128))
              << "exact int8 value d=" << d << " int8_tiled=" << int8_tiled;
        }
      }
    }
  }
}

TEST(QsaAttentionTest, TiledInt8FetchMatchesPreviousPathBitForBit) {
  struct FetchCase {
    int rows;
    int q_heads;
    int kv_heads;
    int head_dim;
    int cache_len;
    int block_topk;
    int32_t q_type;
    int32_t int8_tiled;
    int valid_rows;
    bool bool_mask;
  };
  const FetchCase cases[] = {
      // kDim=64 (half helpers per K/V), small cache, partly visible & hidden.
      {2, 8, 2, 64, 64, 8, kLiteRtNvidiaQsaFloat16, 1, 2, true},
      {16, 16, 2, 64, 67, 12, kLiteRtNvidiaQsaFloat16, 2, 13, false},
      {17, 8, 2, 64, 4096, 64, kLiteRtNvidiaQsaBFloat16, 2, 15, true},
      // kDim=128 (1 round per helper), splits > 1 and multi-tile.
      {4, 16, 2, 128, 4096, 512, kLiteRtNvidiaQsaFloat16, 2, 4, true},
      {16, 16, 2, 128, 4096, 256, kLiteRtNvidiaQsaFloat32, 2, 14, true},
      {64, 16, 2, 128, 4096, 512, kLiteRtNvidiaQsaBFloat16, 1, 60, true},
      // kDim=256 (2 rounds per helper), >48KB smem, splits > 1 & 64k context.
      {2, 16, 2, 256, 64, 8, kLiteRtNvidiaQsaFloat16, 2, 2, true},
      {4, 16, 2, 256, 4096, 512, kLiteRtNvidiaQsaFloat16, 2, 4, true},
      {16, 16, 2, 256, 4096, 512, kLiteRtNvidiaQsaFloat16, 1, 13, true},
      {17, 16, 2, 256, 4096, 512, kLiteRtNvidiaQsaFloat16, 2, 15, false},
      {64, 16, 2, 256, 65536, 512, kLiteRtNvidiaQsaFloat16, 2, 61, true},
      {16, 16, 2, 256, 65536, 512, kLiteRtNvidiaQsaBFloat16, 2, 16, true},
  };
  int seed = 2100;
  for (const FetchCase& fc : cases) {
    ++seed;
    ref::AttentionShape shape;
    shape.rows = fc.rows;
    shape.q_heads = fc.q_heads;
    shape.kv_heads = fc.kv_heads;
    shape.head_dim = fc.head_dim;
    shape.cache_len = fc.cache_len;
    shape.block_topk = fc.block_topk;
    shape.scale = 1.0f / std::sqrt(static_cast<float>(fc.head_dim));
    shape.value_columns = false;

    AttentionCase c = MakeAttentionCase(shape, seed);
    c.q_type = fc.q_type;
    c.cache_type = kLiteRtNvidiaQsaCacheInt8;
    c.k_scale = 0.0079f;
    c.v_scale = 0.0137f;
    c.int8_tiled = fc.int8_tiled;
    c.bool_mask = fc.bool_mask;
    const int pos0 = fc.cache_len - fc.rows - 1;
    c.mask.Causal(pos0, fc.valid_rows);
    // Add a hidden key inside a visible block to exercise hidden != 0 zeroing.
    if (pos0 >= 16) {
      for (int r = 0; r < fc.valid_rows; ++r) {
        c.mask.Set(r, 9, false);
      }
    }
    SelectRandomBlocks(c, pos0, seed + 100);
    if (fc.block_topk >= 4 && pos0 >= 16) {
      c.topk[0] = 2;  // block containing hidden token 9
    }

    std::vector<float> legacy_out, fast_out, async_out, default_out;
    {
      ScopedQsaTileFetch guard(1);
      legacy_out = RunAttention(c);
    }
    {
      ScopedQsaTileFetch guard(2);
      fast_out = RunAttention(c);
    }
    {
      ScopedQsaTileFetch guard(3);
      async_out = RunAttention(c);
    }
    {
      ScopedQsaTileFetch guard(0);
      default_out = RunAttention(c);
    }
    const std::string what = "rows=" + std::to_string(fc.rows) +
                             " dim=" + std::to_string(fc.head_dim) +
                             " cache=" + std::to_string(fc.cache_len) +
                             " tiled=" + std::to_string(fc.int8_tiled) +
                             " q_type=" + std::to_string(fc.q_type);
    ASSERT_EQ(fast_out.size(), legacy_out.size()) << what;
    EXPECT_EQ(std::memcmp(fast_out.data(), legacy_out.data(),
                          fast_out.size() * sizeof(float)),
              0)
        << what << " (mode 2 vs legacy)";
    EXPECT_EQ(std::memcmp(async_out.data(), legacy_out.data(),
                          async_out.size() * sizeof(float)),
              0)
        << what << " (mode 3 vs legacy)";
    EXPECT_EQ(std::memcmp(default_out.data(), legacy_out.data(),
                          default_out.size() * sizeof(float)),
              0)
        << what << " (default vs legacy)";
  }
}

TEST(QsaAttentionTest, TiledInt8AsyncStagingChunkCountsAndHeadDimsBitForBit) {
  // Use one-split tile shapes (kv_heads * tiles = 16 * 6 = 96 >=
  // kTileTargetCtas = 84) so every CTA walks the exact target_chunks in
  // {0, 1, 2, 3, 4, 5, 10} across the 4-deep slot ring / 2-deep cp.async raw
  // INT8 staging pipeline for head_dim 64/128/256 and all query types.
  for (int32_t head_dim : {64, 128, 256}) {
    for (int32_t target_chunks : {0, 1, 2, 3, 4, 5, 10}) {
      for (int32_t int8_tiled : {1, 2}) {
        const int32_t q_type =
            (head_dim == 64)
                ? kLiteRtNvidiaQsaFloat32
                : ((target_chunks & 1) == 0 ? kLiteRtNvidiaQsaFloat16
                                            : kLiteRtNvidiaQsaBFloat16);
        ref::AttentionShape shape;
        shape.rows = 96;
        // head_dim=256 uses group=4 (m_pad=64, 83,968 B smem) with splits == 1.
        shape.q_heads = head_dim == 256 ? 64 : 16;
        shape.kv_heads = 16;
        shape.head_dim = head_dim;
        shape.cache_len = 512;
        shape.block_topk = std::max(1, target_chunks * 4);
        shape.scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        shape.value_columns = false;

        AttentionCase c = MakeAttentionCase(
            shape, 3100 + head_dim + target_chunks * 7 + int8_tiled);
        c.q_type = q_type;
        c.cache_type = kLiteRtNvidiaQsaCacheInt8;
        c.k_scale = 0.0091f;
        c.v_scale = 0.0143f;
        c.int8_tiled = int8_tiled;
        c.bool_mask = (target_chunks % 3) != 1;
        c.mask = HostMask(shape.rows, shape.cache_len);
        c.topk.assign(static_cast<size_t>(shape.rows) * shape.block_topk, -1);
        if (target_chunks > 0) {
          // All rows share the exact `target_chunks * 4` visible whole blocks
          // (no extra partly visible tail block) so chunk count ==
          // target_chunks.
          const int32_t visible_tokens = target_chunks * 4 * 4;
          for (int r = 0; r < shape.rows; ++r) {
            for (int t = 0; t < visible_tokens; ++t) {
              c.mask.Set(r, t, true);
            }
            // Hide one key in the last block to exercise hidden != 0 zeroing.
            if (visible_tokens >= 4) {
              c.mask.Set(r, visible_tokens - 1, false);
            }
            for (int k = 0; k < shape.block_topk; ++k) {
              c.topk[r * shape.block_topk + k] = k;
            }
          }
        }

        std::vector<float> legacy_out, sync_out, async_out;
        {
          ScopedQsaTileFetch guard(1);
          legacy_out = RunAttention(c);
        }
        {
          ScopedQsaTileFetch guard(2);
          sync_out = RunAttention(c);
        }
        {
          ScopedQsaTileFetch guard(3);
          async_out = RunAttention(c);
        }
        const std::string what = "dim=" + std::to_string(head_dim) +
                                 " chunks=" + std::to_string(target_chunks) +
                                 " tiled=" + std::to_string(int8_tiled) +
                                 " q_type=" + std::to_string(q_type);
        ASSERT_EQ(async_out.size(), legacy_out.size()) << what;
        if (target_chunks > 0) {
          bool nonzero = false;
          for (float v : async_out) {
            if (std::isfinite(v) && v != 0.0f) {
              nonzero = true;
              break;
            }
          }
          ASSERT_TRUE(nonzero) << what;
        }
        EXPECT_EQ(std::memcmp(async_out.data(), legacy_out.data(),
                              async_out.size() * sizeof(float)),
                  0)
            << what << " (async vs legacy)";
        EXPECT_EQ(std::memcmp(async_out.data(), sync_out.data(),
                              async_out.size() * sizeof(float)),
                  0)
            << what << " (async vs mode 2)";
      }
    }
  }
}

TEST(QsaAttentionTest, TiledInt8FetchWorksUnderCudaGraphCapture) {
  ref::AttentionShape shape;
  shape.rows = 16;
  shape.q_heads = 16;
  shape.kv_heads = 2;
  shape.head_dim = 256;
  shape.cache_len = 512;
  shape.block_topk = 64;
  shape.scale = 1.0f / 16.0f;
  shape.value_columns = false;

  AttentionCase c1 = MakeAttentionCase(shape, 2301);
  c1.q_type = kLiteRtNvidiaQsaFloat16;
  c1.cache_type = kLiteRtNvidiaQsaCacheInt8;
  c1.k_scale = 0.008f;
  c1.v_scale = 0.015f;
  c1.int8_tiled = 2;
  c1.bool_mask = true;
  c1.mask.Causal(450, 14);
  SelectRandomBlocks(c1, 450, 2302);

  AttentionCase c2 = MakeAttentionCase(shape, 2303);
  c2.q_type = c1.q_type;
  c2.cache_type = c1.cache_type;
  c2.k_scale = c1.k_scale;
  c2.v_scale = c1.v_scale;
  c2.int8_tiled = c1.int8_tiled;
  c2.bool_mask = c1.bool_mask;
  c2.mask = c1.mask;
  c2.topk = c1.topk;

  LiteRtNvidiaQsaAttentionParams params = {};
  params.rows = shape.rows;
  params.q_heads = shape.q_heads;
  params.kv_heads = shape.kv_heads;
  params.head_dim = shape.head_dim;
  params.cache_len = shape.cache_len;
  params.block_topk = shape.block_topk;
  params.q_type = c1.q_type;
  params.cache_type = c1.cache_type;
  params.mask_type = kLiteRtNvidiaQsaMaskBool;
  params.scale = shape.scale;
  params.k_scale = c1.k_scale;
  params.v_scale = c1.v_scale;
  params.int8_tiled = c1.int8_tiled;
  ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&params));

  const Typed q1 = AsType(c1.q, c1.q_type);
  const Typed k1 = AsCache(c1.k, c1.cache_type, c1.k_scale);
  const Typed v1 = AsCache(c1.v, c1.cache_type, c1.v_scale);
  const Typed q2 = AsType(c2.q, c2.q_type);
  const Typed k2 = AsCache(c2.k, c2.cache_type, c2.k_scale);
  const Typed v2 = AsCache(c2.v, c2.cache_type, c2.v_scale);

  Device q_d = Upload(q1.bytes), k_d = Upload(k1.bytes), v_d = Upload(v1.bytes);
  Device topk_d = Upload(c1.topk);
  Device mask_d = c1.mask.Upload(true);
  const size_t out_bytes = q1.bytes.size();
  Device out_cap = Allocate(out_bytes), out_eager = Allocate(out_bytes);
  const size_t work_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&params);
  Device work_d = Allocate(work_bytes);

  const auto capture_nodes = [&](int32_t fetch_mode,
                                 cudaStreamCaptureMode cap_mode) -> size_t {
    ScopedQsaTileFetch guard(fetch_mode);
    cudaStream_t stream = nullptr;
    EXPECT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              cudaSuccess);
    EXPECT_EQ(cudaStreamBeginCapture(stream, cap_mode), cudaSuccess);
    const cudaError_t launch_err = LiteRtNvidiaLaunchQsaAttention(
        &params, q_d.get(), k_d.get(), v_d.get(),
        static_cast<const int32_t*>(topk_d.get()), mask_d.get(), nullptr,
        out_cap.get(), work_d.get(), stream);
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
    EXPECT_EQ(launch_err, cudaSuccess);
    EXPECT_EQ(end_err, cudaSuccess);
    size_t num_nodes = 0;
    if (graph != nullptr) {
      EXPECT_EQ(cudaGraphGetNodes(graph, nullptr, &num_nodes), cudaSuccess);
      cudaGraphDestroy(graph);
    }
    cudaStreamDestroy(stream);
    return num_nodes;
  };

  const size_t legacy_nodes = capture_nodes(1, cudaStreamCaptureModeGlobal);
  ASSERT_GT(legacy_nodes, 0u);

  for (int32_t tiled_mode : {2, 1}) {
    params.int8_tiled = tiled_mode;
    for (cudaStreamCaptureMode cap_mode :
         {cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal}) {
      SCOPED_TRACE(::testing::Message()
                   << "int8_tiled=" << tiled_mode << " "
                   << (cap_mode == cudaStreamCaptureModeGlobal
                           ? "Global"
                           : "ThreadLocal"));
      ScopedQsaTileFetch guard(0);
      ASSERT_EQ(cudaMemcpy(q_d.get(), q1.bytes.data(), q1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(k_d.get(), k1.bytes.data(), k1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(v_d.get(), v1.bytes.data(), v1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);

      // Capture graph and verify node count <= legacy (fresh >80 KB smem
      // capture-time configuration is covered by WorksUnderCudaGraphCapture
      // which runs first in this suite).
      cudaStream_t stream = nullptr;
      ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                cudaSuccess);
      ASSERT_EQ(cudaStreamBeginCapture(stream, cap_mode), cudaSuccess);
      const cudaError_t cap_err = LiteRtNvidiaLaunchQsaAttention(
          &params, q_d.get(), k_d.get(), v_d.get(),
          static_cast<const int32_t*>(topk_d.get()), mask_d.get(), nullptr,
          out_cap.get(), work_d.get(), stream);
      cudaGraph_t graph = nullptr;
      const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
      ASSERT_EQ(cap_err, cudaSuccess);
      ASSERT_EQ(end_err, cudaSuccess);
      ASSERT_NE(graph, nullptr);
      size_t new_nodes = 0;
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &new_nodes), cudaSuccess);
      EXPECT_LE(new_nodes, legacy_nodes);

      // Eager run #1.
      ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                    &params, q_d.get(), k_d.get(), v_d.get(),
                    static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                    nullptr, out_eager.get(), work_d.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto eager1 = Download<uint8_t>(out_eager, out_bytes);

      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      // Replay #1 on inputs 1.
      ASSERT_EQ(cudaMemset(out_cap.get(), 0, out_bytes), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      EXPECT_EQ(Download<uint8_t>(out_cap, out_bytes), eager1);

      // Update inputs in place with different data -> Replay #2 vs Eager #2.
      ASSERT_EQ(cudaMemcpy(q_d.get(), q2.bytes.data(), q2.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(k_d.get(), k2.bytes.data(), k2.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(cudaMemcpy(v_d.get(), v2.bytes.data(), v2.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                    &params, q_d.get(), k_d.get(), v_d.get(),
                    static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                    nullptr, out_eager.get(), work_d.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      const auto eager2 = Download<uint8_t>(out_eager, out_bytes);
      ASSERT_NE(eager1, eager2);

      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      EXPECT_EQ(Download<uint8_t>(out_cap, out_bytes), eager2);

      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      cudaStreamDestroy(stream);
    }
  }
}

TEST(QsaSparseAttentionTest,
     Bf16QueryWithOutTypeAndRoundingMatchesCastThenLaunchBitForBit) {
  struct Case {
    const char* name;
    int32_t rows;
    int32_t q_heads;
    int32_t kv_heads;
    int32_t head_dim;
    int32_t cache_len;
    int32_t block_topk;
    int32_t cache_type;
    int32_t value_columns;
    int32_t int8_tiled;
    bool bool_mask;
    uint32_t seed;
  };
  const std::vector<Case> cases = {
      // Single-row QsaAttendRowKernel: splits == 1 (block_topk <= kRowEntries
      // = 14) and splits > 1 (QsaCombineRowKernel), INT8 and FP16 caches.
      {"row_int8_1split", 1, 8, 2, 128, 256, 8, kLiteRtNvidiaQsaCacheInt8, 0, 2,
       true, 1201},
      {"row_fp16_1split", 1, 8, 2, 128, 256, 8, kLiteRtNvidiaQsaFloat16, 0, 0,
       true, 1210},
      {"row_int8_multi_split", 1, 16, 2, 256, 4096, 256,
       kLiteRtNvidiaQsaCacheInt8, 0, 2, true, 1202},
      {"row_fp16_multi_split", 1, 8, 2, 128, 4096, 256, kLiteRtNvidiaQsaFloat16,
       0, 0, true, 1203},
      // Multi-row QsaAttendTileKernel: splits == 1 (kv_heads * tiles = 16 * 6
      // = 96 >= kTileTargetCtas = 84) and splits > 1 (QsaCombineKernel),
      // INT8 fast/hp and FP16 caches.
      {"tile_int8_hp_1split", 96, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 0, 2, true, 1204},
      {"tile_int8_fast_1split", 96, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 0, 1, false, 1206},
      {"tile_fp16_1split", 96, 16, 16, 64, 512, 32, kLiteRtNvidiaQsaFloat16, 0,
       0, true, 1211},
      {"tile_int8_hp_multi_split", 4, 16, 2, 256, 4096, 128,
       kLiteRtNvidiaQsaCacheInt8, 0, 2, true, 1205},
      {"tile_fp16_multi_split", 4, 8, 2, 128, 4096, 128,
       kLiteRtNvidiaQsaFloat16, 0, 0, true, 1207},
      // Generic CUDA-core QsaAttendKernel: splits == 1 (kv_heads * row_groups
      // = 16 * 16 = 256 >= kTargetCtas = 256) and splits > 1
      // (QsaCombineKernel).
      {"generic_int8_cols_1split", 64, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 1, 0, true, 1208},
      {"generic_int8_rows_1split", 64, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 0, 0, true, 1212},
      {"generic_int8_multi_split", 2, 8, 2, 128, 4096, 128,
       kLiteRtNvidiaQsaCacheInt8, 0, 0, true, 1209},
  };

  for (const Case& tc : cases) {
    for (int32_t target_type :
         {kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaFloat32}) {
      SCOPED_TRACE(::testing::Message()
                   << tc.name << " target_type=" << target_type);
      ref::AttentionShape shape;
      shape.rows = tc.rows;
      shape.q_heads = tc.q_heads;
      shape.kv_heads = tc.kv_heads;
      shape.head_dim = tc.head_dim;
      shape.cache_len = tc.cache_len;
      shape.block_topk = tc.block_topk;
      shape.scale = 1.0f / std::sqrt(static_cast<float>(tc.head_dim));
      shape.value_columns = tc.value_columns != 0;

      AttentionCase c = MakeAttentionCase(shape, tc.seed);
      const int pos0 = std::max(0, tc.cache_len - tc.rows - 1);
      c.mask.Causal(pos0, tc.rows);
      SelectRandomBlocks(c, pos0, tc.seed + 100);
      // Inject FP16 edge values (subnormals, underflow, ties, and FP16
      // overflow > 65504) into head 0 while keeping the remaining heads in
      // normal range, so both finite non-zero attention and BF16->FP16
      // rounding/overflow parity are directly exercised.
      const float edge_vals[] = {1e-5f,     -1e-5f,        1e-9f,
                                 -1e-9f,    65504.0f,      -65504.0f,
                                 3.140625f, -0.333984375f, 70144.0f};
      for (size_t i = 0; i < std::min(c.q.size(), std::size(edge_vals)); ++i) {
        c.q[i] = edge_vals[i];
      }

      const Typed q_bf16 = AsType(c.q, kLiteRtNvidiaQsaBFloat16);
      const Typed q_cast = AsType(q_bf16.held, target_type);
      const float k_scale =
          tc.cache_type == kLiteRtNvidiaQsaCacheInt8 ? 0.0113f : 0.0f;
      const float v_scale =
          tc.cache_type == kLiteRtNvidiaQsaCacheInt8 ? 0.0179f : 0.0f;
      const Typed k_buf = AsCache(c.k, tc.cache_type, k_scale);
      const Typed v_buf = AsCache(c.v, tc.cache_type, v_scale);

      Device q_bf16_d = Upload(q_bf16.bytes);
      Device q_cast_d = Upload(q_cast.bytes);
      Device k_d = Upload(k_buf.bytes);
      Device v_d = Upload(v_buf.bytes);
      Device topk_d = Upload(c.topk);
      Device mask_d = c.mask.Upload(tc.bool_mask);

      LiteRtNvidiaQsaAttentionParams cast_params = {};
      cast_params.rows = shape.rows;
      cast_params.q_heads = shape.q_heads;
      cast_params.kv_heads = shape.kv_heads;
      cast_params.head_dim = shape.head_dim;
      cast_params.cache_len = shape.cache_len;
      cast_params.block_topk = shape.block_topk;
      cast_params.q_type = target_type;
      cast_params.cache_type = tc.cache_type;
      cast_params.value_columns = tc.value_columns;
      cast_params.mask_type =
          tc.bool_mask ? kLiteRtNvidiaQsaMaskBool : kLiteRtNvidiaQsaMaskFloat;
      cast_params.scale = shape.scale;
      cast_params.k_scale = k_scale;
      cast_params.v_scale = v_scale;
      cast_params.int8_tiled = tc.int8_tiled;
      ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&cast_params));

      LiteRtNvidiaQsaAttentionParams folded_params = cast_params;
      folded_params.q_type = kLiteRtNvidiaQsaBFloat16;
      folded_params.out_type = target_type + 1;
      folded_params.q_round_type = target_type + 1;
      ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&folded_params));

      const size_t work_bytes =
          LiteRtNvidiaQsaAttentionWorkspaceBytes(&cast_params);
      ASSERT_EQ(LiteRtNvidiaQsaAttentionWorkspaceBytes(&folded_params),
                work_bytes);
      Device work_d = Allocate(work_bytes);
      const size_t out_bytes = q_cast.bytes.size();
      Device out_cast_d = Allocate(out_bytes);
      Device out_folded_d = Allocate(out_bytes);

      ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                    &cast_params, q_cast_d.get(), k_d.get(), v_d.get(),
                    static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                    nullptr, out_cast_d.get(), work_d.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                    &folded_params, q_bf16_d.get(), k_d.get(), v_d.get(),
                    static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                    nullptr, out_folded_d.get(), work_d.get(), nullptr),
                cudaSuccess);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto out_cast = Download<uint8_t>(out_cast_d, out_bytes);
      const auto out_folded = Download<uint8_t>(out_folded_d, out_bytes);
      // Confirm non-trivial outputs (test is not vacuously comparing zeros).
      const auto out_floats = FromType(out_folded, target_type);
      bool has_nonzero_finite = false;
      for (float val : out_floats) {
        if (std::isfinite(val) && val != 0.0f) {
          has_nonzero_finite = true;
          break;
        }
      }
      ASSERT_TRUE(has_nonzero_finite);
      EXPECT_EQ(std::memcmp(out_folded.data(), out_cast.data(), out_bytes), 0);

      // On row, CUDA-core, and tiled INT8 HP paths with BF16->FP16 overflow in
      // q, omitting q_round_type must produce different bits (proving
      // q_round_type is active and needed for bit-exact cast folding).
      if (target_type == kLiteRtNvidiaQsaFloat16 &&
          (tc.rows == 1 || tc.value_columns != 0 ||
           (tc.cache_type == kLiteRtNvidiaQsaCacheInt8 &&
            tc.int8_tiled != 1))) {
        LiteRtNvidiaQsaAttentionParams unrounded_params = folded_params;
        unrounded_params.q_round_type = kLiteRtNvidiaQsaTypeDefault;
        Device out_unrounded_d = Allocate(out_bytes);
        ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                      &unrounded_params, q_bf16_d.get(), k_d.get(), v_d.get(),
                      static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                      nullptr, out_unrounded_d.get(), work_d.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto out_unrounded =
            Download<uint8_t>(out_unrounded_d, out_bytes);
        EXPECT_NE(std::memcmp(out_unrounded.data(), out_cast.data(), out_bytes),
                  0);
      }
    }
  }
}

TEST(QsaSparseAttentionTest,
     SubnormalQueryRoundingMatchesCastThenLaunchBitForBit) {
  // All query values lie strictly in +/-[2^-25, 2^-17) (no FP16 overflow/inf)
  // while keys are scaled large enough that q.k moves softmax weights; this
  // isolates FP16 subnormal/underflow rounding in RoundQueryEight below
  // overflow across direct (splits == 1) and combined (splits > 1) paths.
  struct Case {
    const char* name;
    int32_t rows;
    int32_t q_heads;
    int32_t kv_heads;
    int32_t head_dim;
    int32_t cache_len;
    int32_t block_topk;
    int32_t cache_type;
    int32_t value_columns;
    int32_t int8_tiled;
    uint32_t seed;
  };
  const std::vector<Case> cases = {
      {"row_int8_1split", 1, 8, 2, 128, 256, 8, kLiteRtNvidiaQsaCacheInt8, 0, 2,
       1301},
      {"row_int8_multi_split", 1, 8, 2, 128, 512, 64, kLiteRtNvidiaQsaCacheInt8,
       0, 2, 1302},
      {"row_fp16_1split", 1, 8, 2, 128, 256, 8, kLiteRtNvidiaQsaFloat16, 0, 0,
       1303},
      {"generic_int8_1split", 64, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 1, 0, 1304},
      {"generic_int8_multi_split", 2, 8, 2, 128, 512, 64,
       kLiteRtNvidiaQsaCacheInt8, 0, 0, 1305},
      {"tile_int8_hp_1split", 96, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 0, 2, 1306},
      {"tile_int8_hp_multi_split", 4, 8, 2, 128, 512, 64,
       kLiteRtNvidiaQsaCacheInt8, 0, 2, 1307},
  };

  for (const Case& tc : cases) {
    SCOPED_TRACE(tc.name);
    ref::AttentionShape shape;
    shape.rows = tc.rows;
    shape.q_heads = tc.q_heads;
    shape.kv_heads = tc.kv_heads;
    shape.head_dim = tc.head_dim;
    shape.cache_len = tc.cache_len;
    shape.block_topk = tc.block_topk;
    shape.scale = 1.0f / std::sqrt(static_cast<float>(tc.head_dim));
    shape.value_columns = tc.value_columns != 0;

    AttentionCase c = MakeAttentionCase(shape, tc.seed);
    const int pos0 = std::max(0, tc.cache_len - tc.rows - 1);
    c.mask.Causal(pos0, tc.rows);
    SelectRandomBlocks(c, pos0, tc.seed + 100);

    Random q_rng(tc.seed + 200);
    for (float& qv : c.q) {
      const int exp = q_rng.Int(-25, -18);
      const float mag = std::ldexp(q_rng.Uniform(1.0f, 2.0f), exp);
      qv = (q_rng.Int(0, 1) == 0) ? mag : -mag;
    }
    const Typed q_bf16 = AsType(c.q, kLiteRtNvidiaQsaBFloat16);
    const Typed q_fp16 = AsType(q_bf16.held, kLiteRtNvidiaQsaFloat16);
    size_t changed = 0;
    for (size_t i = 0; i < q_bf16.held.size(); ++i) {
      if (q_bf16.held[i] != q_fp16.held[i]) ++changed;
    }
    ASSERT_GT(changed * 2, q_bf16.held.size());

    float k_scale = 0.0f;
    float v_scale = 0.0f;
    if (tc.cache_type == kLiteRtNvidiaQsaCacheInt8) {
      // INT8 keys represent values up to +/-635000 while staying finite in FP32
      // and moving q.k into O(1) for subnormal q.
      k_scale = 5000.0f;
      v_scale = 0.0179f;
      for (float& kv : c.k) kv *= k_scale * 127.0f;
    } else {
      for (float& kv : c.k) kv *= 16000.0f;
    }
    const Typed k_buf = AsCache(c.k, tc.cache_type, k_scale);
    const Typed v_buf = AsCache(c.v, tc.cache_type, v_scale);

    Device q_bf16_d = Upload(q_bf16.bytes);
    Device q_fp16_d = Upload(q_fp16.bytes);
    Device k_d = Upload(k_buf.bytes);
    Device v_d = Upload(v_buf.bytes);
    Device topk_d = Upload(c.topk);
    Device mask_d = c.mask.Upload(true);

    LiteRtNvidiaQsaAttentionParams cast_params = {};
    cast_params.rows = shape.rows;
    cast_params.q_heads = shape.q_heads;
    cast_params.kv_heads = shape.kv_heads;
    cast_params.head_dim = shape.head_dim;
    cast_params.cache_len = shape.cache_len;
    cast_params.block_topk = shape.block_topk;
    cast_params.q_type = kLiteRtNvidiaQsaFloat16;
    cast_params.cache_type = tc.cache_type;
    cast_params.value_columns = tc.value_columns;
    cast_params.mask_type = kLiteRtNvidiaQsaMaskBool;
    cast_params.scale = shape.scale;
    cast_params.k_scale = k_scale;
    cast_params.v_scale = v_scale;
    cast_params.int8_tiled = tc.int8_tiled;

    LiteRtNvidiaQsaAttentionParams folded_params = cast_params;
    folded_params.q_type = kLiteRtNvidiaQsaBFloat16;
    folded_params.out_type = kLiteRtNvidiaQsaTypeFloat16;
    folded_params.q_round_type = kLiteRtNvidiaQsaTypeFloat16;

    LiteRtNvidiaQsaAttentionParams unrounded_params = folded_params;
    unrounded_params.q_round_type = kLiteRtNvidiaQsaTypeDefault;

    const size_t work_bytes =
        LiteRtNvidiaQsaAttentionWorkspaceBytes(&cast_params);
    Device work_d = Allocate(work_bytes);
    const size_t out_bytes = q_fp16.bytes.size();
    Device out_cast_d = Allocate(out_bytes);
    Device out_folded_d = Allocate(out_bytes);
    Device out_unrounded_d = Allocate(out_bytes);

    ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                  &cast_params, q_fp16_d.get(), k_d.get(), v_d.get(),
                  static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                  nullptr, out_cast_d.get(), work_d.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                  &folded_params, q_bf16_d.get(), k_d.get(), v_d.get(),
                  static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                  nullptr, out_folded_d.get(), work_d.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                  &unrounded_params, q_bf16_d.get(), k_d.get(), v_d.get(),
                  static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                  nullptr, out_unrounded_d.get(), work_d.get(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto out_cast = Download<uint8_t>(out_cast_d, out_bytes);
    const auto out_folded = Download<uint8_t>(out_folded_d, out_bytes);
    const auto out_unrounded = Download<uint8_t>(out_unrounded_d, out_bytes);
    const auto out_floats = FromType(out_folded, kLiteRtNvidiaQsaFloat16);
    bool nonzero = false;
    for (float val : out_floats) {
      ASSERT_TRUE(std::isfinite(val));
      if (val != 0.0f) nonzero = true;
    }
    ASSERT_TRUE(nonzero);
    EXPECT_EQ(std::memcmp(out_folded.data(), out_cast.data(), out_bytes), 0);
    EXPECT_NE(std::memcmp(out_unrounded.data(), out_cast.data(), out_bytes), 0);
  }
}

TEST(QsaSparseAttentionTest,
     AllQueryAndOutputTypePairsMatchCastThenLaunchBitForBit) {
  // Exercise every supported (src_type, target_type) pair in {FP32, FP16, BF16}
  // — including out_type/q_round_type == BF16 and FP16/FP32 queries with
  // rounding — across 1-split direct writers and multi-split combine writers.
  struct Case {
    const char* name;
    int32_t rows;
    int32_t q_heads;
    int32_t kv_heads;
    int32_t head_dim;
    int32_t cache_len;
    int32_t block_topk;
    int32_t cache_type;
    int32_t value_columns;
    int32_t int8_tiled;
    uint32_t seed;
  };
  const std::vector<Case> cases = {
      {"row_int8_1split", 1, 8, 2, 128, 256, 8, kLiteRtNvidiaQsaCacheInt8, 0, 2,
       1401},
      {"row_int8_multi_split", 1, 8, 2, 128, 512, 64, kLiteRtNvidiaQsaCacheInt8,
       0, 2, 1402},
      {"row_fp16_1split", 1, 8, 2, 128, 256, 8, kLiteRtNvidiaQsaFloat16, 0, 0,
       1403},
      {"tile_int8_hp_1split", 96, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 0, 2, 1404},
      {"tile_int8_fast_1split", 96, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 0, 1, 1405},
      {"tile_fp16_1split", 96, 16, 16, 64, 512, 32, kLiteRtNvidiaQsaFloat16, 0,
       0, 1406},
      {"tile_int8_hp_multi_split", 4, 8, 2, 128, 512, 64,
       kLiteRtNvidiaQsaCacheInt8, 0, 2, 1407},
      {"generic_int8_cols_1split", 64, 16, 16, 64, 512, 32,
       kLiteRtNvidiaQsaCacheInt8, 1, 0, 1408},
      {"generic_int8_multi_split", 2, 8, 2, 128, 512, 64,
       kLiteRtNvidiaQsaCacheInt8, 0, 0, 1409},
  };
  const int32_t kTypes[3] = {kLiteRtNvidiaQsaFloat32, kLiteRtNvidiaQsaFloat16,
                             kLiteRtNvidiaQsaBFloat16};

  for (const Case& tc : cases) {
    ref::AttentionShape shape;
    shape.rows = tc.rows;
    shape.q_heads = tc.q_heads;
    shape.kv_heads = tc.kv_heads;
    shape.head_dim = tc.head_dim;
    shape.cache_len = tc.cache_len;
    shape.block_topk = tc.block_topk;
    shape.scale = 1.0f / std::sqrt(static_cast<float>(tc.head_dim));
    shape.value_columns = tc.value_columns != 0;

    AttentionCase c = MakeAttentionCase(shape, tc.seed);
    const int pos0 = std::max(0, tc.cache_len - tc.rows - 1);
    c.mask.Causal(pos0, tc.rows);
    SelectRandomBlocks(c, pos0, tc.seed + 100);

    const float k_scale =
        tc.cache_type == kLiteRtNvidiaQsaCacheInt8 ? 0.0113f : 0.0f;
    const float v_scale =
        tc.cache_type == kLiteRtNvidiaQsaCacheInt8 ? 0.0179f : 0.0f;
    const Typed k_buf = AsCache(c.k, tc.cache_type, k_scale);
    const Typed v_buf = AsCache(c.v, tc.cache_type, v_scale);
    Device k_d = Upload(k_buf.bytes);
    Device v_d = Upload(v_buf.bytes);
    Device topk_d = Upload(c.topk);
    Device mask_d = c.mask.Upload(true);

    for (int32_t src_type : kTypes) {
      const Typed q_src = AsType(c.q, src_type);
      Device q_src_d = Upload(q_src.bytes);
      for (int32_t target_type : kTypes) {
        if (src_type == target_type) continue;
        SCOPED_TRACE(::testing::Message() << tc.name << " src=" << src_type
                                          << " dst=" << target_type);
        const Typed q_cast = AsType(q_src.held, target_type);
        Device q_cast_d = Upload(q_cast.bytes);

        LiteRtNvidiaQsaAttentionParams cast_params = {};
        cast_params.rows = shape.rows;
        cast_params.q_heads = shape.q_heads;
        cast_params.kv_heads = shape.kv_heads;
        cast_params.head_dim = shape.head_dim;
        cast_params.cache_len = shape.cache_len;
        cast_params.block_topk = shape.block_topk;
        cast_params.q_type = target_type;
        cast_params.cache_type = tc.cache_type;
        cast_params.value_columns = tc.value_columns;
        cast_params.mask_type = kLiteRtNvidiaQsaMaskBool;
        cast_params.scale = shape.scale;
        cast_params.k_scale = k_scale;
        cast_params.v_scale = v_scale;
        cast_params.int8_tiled = tc.int8_tiled;

        LiteRtNvidiaQsaAttentionParams folded_params = cast_params;
        folded_params.q_type = src_type;
        folded_params.out_type = target_type + 1;
        folded_params.q_round_type = target_type + 1;

        const size_t work_bytes =
            LiteRtNvidiaQsaAttentionWorkspaceBytes(&cast_params);
        Device work_d = Allocate(work_bytes);
        const size_t out_bytes = q_cast.bytes.size();
        Device out_cast_d = Allocate(out_bytes);
        Device out_folded_d = Allocate(out_bytes);

        ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                      &cast_params, q_cast_d.get(), k_d.get(), v_d.get(),
                      static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                      nullptr, out_cast_d.get(), work_d.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                      &folded_params, q_src_d.get(), k_d.get(), v_d.get(),
                      static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                      nullptr, out_folded_d.get(), work_d.get(), nullptr),
                  cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto out_cast = Download<uint8_t>(out_cast_d, out_bytes);
        const auto out_folded = Download<uint8_t>(out_folded_d, out_bytes);
        const auto out_floats = FromType(out_folded, target_type);
        bool nonzero = false;
        for (float val : out_floats) {
          ASSERT_TRUE(std::isfinite(val));
          if (val != 0.0f) nonzero = true;
        }
        ASSERT_TRUE(nonzero);
        EXPECT_EQ(std::memcmp(out_folded.data(), out_cast.data(), out_bytes),
                  0);
      }
    }
  }
}

struct ScopedQsaTileSkip {
  explicit ScopedQsaTileSkip(int32_t enabled) {
    LiteRtNvidiaSetQsaTileSkipForTest(enabled);
  }
  ~ScopedQsaTileSkip() { LiteRtNvidiaSetQsaTileSkipForTest(1); }
};

TEST(QsaAttentionTest, TiledSkipsUnseenChunksBitForBit) {
  struct Config {
    const char* name;
    int32_t rows;
    int32_t q_heads;
    int32_t kv_heads;
    int32_t head_dim;
    int32_t cache_len;
    int32_t block_topk;
    int32_t q_type;
    int32_t cache_type;
    int32_t int8_tiled;
    uint32_t seed;
  };
  // Covers rows in {8, 16, 64}, cache_len in {4096, 65536, 262144},
  // splits == 1 (kv_heads=12, q_heads=192 -> tiles=8, base=96 >= 84) and
  // splits > 1, group=6 (warps straddling rows), group=8, group=16, both INT8
  // precision modes (1=fast, 2=hp) with FP16/BF16 queries, and FP16 caches.
  const std::vector<Config> configs = {
      {"r8_c4k_int8_fast_fp16", 8, 16, 2, 256, 4096, 32,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaCacheInt8, 1, 1501},
      {"r8_c4k_int8_hp_fp16", 8, 16, 2, 256, 4096, 32, kLiteRtNvidiaQsaFloat16,
       kLiteRtNvidiaQsaCacheInt8, 2, 1502},
      {"r8_c4k_int8_hp_bf16", 8, 16, 2, 256, 4096, 32, kLiteRtNvidiaQsaBFloat16,
       kLiteRtNvidiaQsaCacheInt8, 2, 1503},
      {"r8_c4k_fp16_cache", 8, 16, 2, 256, 4096, 32, kLiteRtNvidiaQsaFloat16,
       kLiteRtNvidiaQsaFloat16, 0, 1504},
      {"r16_c4k_g6_int8_hp", 16, 24, 4, 256, 4096, 24, kLiteRtNvidiaQsaFloat16,
       kLiteRtNvidiaQsaCacheInt8, 2, 1505},
      {"r16_c4k_g6_fp16_cache", 16, 24, 4, 256, 4096, 24,
       kLiteRtNvidiaQsaBFloat16, kLiteRtNvidiaQsaFloat16, 0, 1506},
      {"r64_c4k_1split_int8_hp", 64, 192, 12, 64, 4096, 12,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaCacheInt8, 2, 1507},
      {"r64_c4k_1split_fp16_cache", 64, 192, 12, 64, 4096, 12,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaFloat16, 0, 1508},
      {"r16_c64k_int8_fast", 16, 16, 2, 128, 65536, 64, kLiteRtNvidiaQsaFloat16,
       kLiteRtNvidiaQsaCacheInt8, 1, 1509},
      {"r16_c64k_int8_hp", 16, 16, 2, 128, 65536, 64, kLiteRtNvidiaQsaBFloat16,
       kLiteRtNvidiaQsaCacheInt8, 2, 1510},
      {"r16_c64k_fp16_cache", 16, 16, 2, 128, 65536, 64,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaFloat16, 0, 1511},
      {"r64_c256k_int8_hp", 64, 16, 2, 64, 262144, 64, kLiteRtNvidiaQsaFloat16,
       kLiteRtNvidiaQsaCacheInt8, 2, 1512},
      {"r64_c256k_fp16_cache", 64, 16, 2, 64, 262144, 64,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaFloat16, 0, 1513},
  };

  for (const Config& cfg : configs) {
    ref::AttentionShape shape;
    shape.rows = cfg.rows;
    shape.q_heads = cfg.q_heads;
    shape.kv_heads = cfg.kv_heads;
    shape.head_dim = cfg.head_dim;
    shape.cache_len = cfg.cache_len;
    shape.block_topk = cfg.block_topk;
    shape.scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    shape.value_columns = false;

    // Build compact inputs directly (avoiding redundant copies at 256k).
    AttentionCase base = MakeAttentionCase(shape, cfg.seed);
    const int pos0 = cfg.cache_len - cfg.rows - 3;
    const int complete = pos0 / 4;
    ASSERT_GT(complete, cfg.block_topk);

    // Causal mask with partly visible trailing blocks, per-key holes inside
    // selected blocks, and row (rows - 1) completely hidden.
    base.mask.Causal(pos0, cfg.rows - 1);
    for (int r = 0; r < cfg.rows - 1; ++r) {
      // Leave block 0..3 partly visible (1, 2, or 3 keys hidden).
      for (int k = 0; k < (r % 3) + 1; ++k) {
        base.mask.Set(r, 4 * ((r * 5) % complete) + k, false);
      }
      // Also hide a whole selected block for odd rows.
      if (r % 2 == 1) {
        const int hb = (r * cfg.block_topk + 3) % complete;
        for (int k = 0; k < 4; ++k) base.mask.Set(r, 4 * hb + k, false);
      }
    }

    const float k_scale =
        cfg.cache_type == kLiteRtNvidiaQsaCacheInt8 ? 0.0117f : 0.0f;
    const float v_scale =
        cfg.cache_type == kLiteRtNvidiaQsaCacheInt8 ? 0.0183f : 0.0f;
    const Typed q_buf = AsType(base.q, cfg.q_type);
    const Typed k_buf = AsCache(base.k, cfg.cache_type, k_scale);
    const Typed v_buf = AsCache(base.v, cfg.cache_type, v_scale);
    Device q_d = Upload(q_buf.bytes);
    Device k_d = Upload(k_buf.bytes);
    Device v_d = Upload(v_buf.bytes);
    Device mask_d = base.mask.Upload(true);

    LiteRtNvidiaQsaAttentionParams params = {};
    params.rows = shape.rows;
    params.q_heads = shape.q_heads;
    params.kv_heads = shape.kv_heads;
    params.head_dim = shape.head_dim;
    params.cache_len = shape.cache_len;
    params.block_topk = shape.block_topk;
    params.q_type = cfg.q_type;
    params.cache_type = cfg.cache_type;
    params.value_columns = 0;
    params.mask_type = kLiteRtNvidiaQsaMaskBool;
    params.scale = shape.scale;
    params.k_scale = k_scale;
    params.v_scale = v_scale;
    params.int8_tiled = cfg.int8_tiled;
    ASSERT_TRUE(LiteRtNvidiaQsaAttentionSupports(&params)) << cfg.name;

    const size_t work_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&params);
    Device work_d = Allocate(work_bytes);
    const size_t out_bytes = q_buf.bytes.size();
    Device out_off_d = Allocate(out_bytes);
    Device out_on_d = Allocate(out_bytes);

    // 0: fully shared, 1: half shared, 2: pairwise disjoint.
    for (int pattern = 0; pattern < 3; ++pattern) {
      SCOPED_TRACE(::testing::Message() << cfg.name << " pattern=" << pattern);
      std::vector<int32_t> topk(static_cast<size_t>(cfg.rows) * cfg.block_topk);
      for (int r = 0; r < cfg.rows; ++r) {
        for (int i = 0; i < cfg.block_topk; ++i) {
          int32_t blk = 0;
          if (pattern == 0) {
            blk = (i * 7) % complete;
          } else if (pattern == 1) {
            blk = i < cfg.block_topk / 2
                      ? (i * 7) % complete
                      : (cfg.block_topk * 7 + r * (cfg.block_topk / 2) +
                         (i - cfg.block_topk / 2)) %
                            complete;
          } else {
            blk = (r * cfg.block_topk + i) % complete;
          }
          topk[static_cast<size_t>(r) * cfg.block_topk + i] = blk;
        }
      }
      Device topk_d = Upload(topk);
      {
        ScopedQsaTileSkip skip_off(0);
        ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                      &params, q_d.get(), k_d.get(), v_d.get(),
                      static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                      nullptr, out_off_d.get(), work_d.get(), nullptr),
                  cudaSuccess);
      }
      {
        ScopedQsaTileSkip skip_on(1);
        ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                      &params, q_d.get(), k_d.get(), v_d.get(),
                      static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                      nullptr, out_on_d.get(), work_d.get(), nullptr),
                  cudaSuccess);
      }
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

      const auto out_off = Download<uint8_t>(out_off_d, out_bytes);
      const auto out_on = Download<uint8_t>(out_on_d, out_bytes);
      EXPECT_EQ(std::memcmp(out_on.data(), out_off.data(), out_bytes), 0);

      // Non-vacuity: active rows have finite non-zero outputs; hidden last row
      // is exact zero.
      const auto floats = FromType(out_on, cfg.q_type);
      const size_t row_elems = static_cast<size_t>(cfg.q_heads) * cfg.head_dim;
      bool any_nonzero = false;
      for (size_t i = 0; i < (cfg.rows - 1) * row_elems; ++i) {
        ASSERT_TRUE(std::isfinite(floats[i]));
        if (floats[i] != 0.0f) any_nonzero = true;
      }
      EXPECT_TRUE(any_nonzero);
      for (size_t i = (cfg.rows - 1) * row_elems; i < cfg.rows * row_elems;
           ++i) {
        EXPECT_EQ(floats[i], 0.0f);
      }
    }
  }

  // CUDA graph capture (Global + ThreadLocal) + mutated in-place replay in both
  // skip modes for INT8 hp and FP16 caches with pairwise-disjoint selections.
  for (const bool int8_cache : {true, false}) {
    ref::AttentionShape shape;
    shape.rows = 16;
    shape.q_heads = 16;
    shape.kv_heads = 2;
    shape.head_dim = 128;
    shape.cache_len = 4096;
    shape.block_topk = 32;
    shape.scale = 1.0f / std::sqrt(128.0f);
    shape.value_columns = false;

    AttentionCase c1 = MakeAttentionCase(shape, 1601 + int8_cache);
    AttentionCase c2 = MakeAttentionCase(shape, 1605 + int8_cache);
    const int pos0 = shape.cache_len - shape.rows - 3;
    const int complete = pos0 / 4;
    c1.mask.Causal(pos0, shape.rows);
    std::vector<int32_t> topk1(static_cast<size_t>(shape.rows) *
                               shape.block_topk);
    std::vector<int32_t> topk2(static_cast<size_t>(shape.rows) *
                               shape.block_topk);
    for (int r = 0; r < shape.rows; ++r) {
      for (int i = 0; i < shape.block_topk; ++i) {
        topk1[static_cast<size_t>(r) * shape.block_topk + i] =
            (r * shape.block_topk + i) % complete;
        topk2[static_cast<size_t>(r) * shape.block_topk + i] =
            ((shape.rows - 1 - r) * shape.block_topk + i + 17) % complete;
      }
    }

    const int32_t cache_type =
        int8_cache ? kLiteRtNvidiaQsaCacheInt8 : kLiteRtNvidiaQsaFloat16;
    const float k_scale = int8_cache ? 0.012f : 0.0f;
    const float v_scale = int8_cache ? 0.019f : 0.0f;
    const Typed q1 = AsType(c1.q, kLiteRtNvidiaQsaFloat16);
    const Typed q2 = AsType(c2.q, kLiteRtNvidiaQsaFloat16);
    const Typed k1 = AsCache(c1.k, cache_type, k_scale);
    const Typed v1 = AsCache(c1.v, cache_type, v_scale);

    LiteRtNvidiaQsaAttentionParams params = {};
    params.rows = shape.rows;
    params.q_heads = shape.q_heads;
    params.kv_heads = shape.kv_heads;
    params.head_dim = shape.head_dim;
    params.cache_len = shape.cache_len;
    params.block_topk = shape.block_topk;
    params.q_type = kLiteRtNvidiaQsaFloat16;
    params.cache_type = cache_type;
    params.value_columns = 0;
    params.mask_type = kLiteRtNvidiaQsaMaskBool;
    params.scale = shape.scale;
    params.k_scale = k_scale;
    params.v_scale = v_scale;
    params.int8_tiled = int8_cache ? 2 : 0;

    const size_t work_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&params);
    const size_t out_bytes = q1.bytes.size();
    Device q_d = Upload(q1.bytes);
    Device k_d = Upload(k1.bytes);
    Device v_d = Upload(v1.bytes);
    Device topk_d = Upload(topk1);
    Device mask_d = c1.mask.Upload(true);
    Device work_d = Allocate(work_bytes);
    Device out_d = Allocate(out_bytes);

    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);

    const auto capture_and_replay = [&](cudaStreamCaptureMode cap_mode,
                                        int32_t skip_mode,
                                        size_t* num_nodes_out,
                                        std::vector<uint8_t>* out1,
                                        std::vector<uint8_t>* out2) {
      ScopedQsaTileSkip skip_guard(skip_mode);
      ASSERT_EQ(cudaMemcpy(q_d.get(), q1.bytes.data(), q1.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(topk_d.get(), topk1.data(), topk1.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);

      cudaGraph_t graph = nullptr;
      ASSERT_EQ(cudaStreamBeginCapture(stream, cap_mode), cudaSuccess);
      ASSERT_EQ(LiteRtNvidiaLaunchQsaAttention(
                    &params, q_d.get(), k_d.get(), v_d.get(),
                    static_cast<const int32_t*>(topk_d.get()), mask_d.get(),
                    nullptr, out_d.get(), work_d.get(), stream),
                cudaSuccess);
      ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
      ASSERT_NE(graph, nullptr);
      ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, num_nodes_out), cudaSuccess);
      cudaGraphExec_t exec = nullptr;
      ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      *out1 = Download<uint8_t>(out_d, out_bytes);

      // Mutate queries and disjoint top-k selections in-place and replay.
      ASSERT_EQ(cudaMemcpy(q_d.get(), q2.bytes.data(), q2.bytes.size(),
                           cudaMemcpyHostToDevice),
                cudaSuccess);
      ASSERT_EQ(
          cudaMemcpy(topk_d.get(), topk2.data(), topk2.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice),
          cudaSuccess);
      ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
      *out2 = Download<uint8_t>(out_d, out_bytes);

      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
    };

    for (const cudaStreamCaptureMode cap_mode :
         {cudaStreamCaptureModeGlobal, cudaStreamCaptureModeThreadLocal}) {
      size_t nodes_off = 0, nodes_on = 0;
      std::vector<uint8_t> off1, off2, on1, on2;
      capture_and_replay(cap_mode, 0, &nodes_off, &off1, &off2);
      capture_and_replay(cap_mode, 1, &nodes_on, &on1, &on2);
      ASSERT_EQ(on1.size(), out_bytes);
      ASSERT_EQ(on2.size(), out_bytes);
      EXPECT_LE(nodes_on, nodes_off);
      EXPECT_EQ(std::memcmp(on1.data(), off1.data(), out_bytes), 0);
      EXPECT_EQ(std::memcmp(on2.data(), off2.data(), out_bytes), 0);
      EXPECT_NE(std::memcmp(on1.data(), on2.data(), out_bytes), 0);
    }
    cudaStreamDestroy(stream);
  }
}

// ---------------------------------------------------------------------------
// The order of the tiles of a tensor-core launch
// ---------------------------------------------------------------------------

// The bytes a launch leaves in its output and its workspace, each overwritten
// with a known byte before the launch.
struct TileLaunch {
  std::vector<uint8_t> out;
  std::vector<uint8_t> workspace;
};

constexpr int kOutPoison = 0xff;
constexpr int kWorkspacePoison = 0xa5;

// RunAttention from an overwritten output and workspace.
TileLaunch RunTileLaunch(const AttentionCase& c,
                         const LiteRtNvidiaQsaRows* rows) {
  const auto& s = c.shape;
  LiteRtNvidiaQsaAttentionParams params = {};
  params.rows = s.rows;
  params.q_heads = s.q_heads;
  params.kv_heads = s.kv_heads;
  params.head_dim = s.head_dim;
  params.cache_len = s.cache_len;
  params.block_topk = s.block_topk;
  params.q_type = c.q_type;
  params.cache_type = c.cache_type;
  params.value_columns = s.value_columns ? 1 : 0;
  params.mask_type = rows != nullptr ? kLiteRtNvidiaQsaMaskRows
                     : c.bool_mask   ? kLiteRtNvidiaQsaMaskBool
                                     : kLiteRtNvidiaQsaMaskFloat;
  params.scale = s.scale;
  params.k_scale = c.k_scale;
  params.v_scale = c.v_scale;
  params.int8_tiled = c.int8_tiled;
  EXPECT_TRUE(LiteRtNvidiaQsaAttentionSupports(&params));
  const Typed q = AsType(c.q, c.q_type);
  const Typed k = AsCache(c.k, c.cache_type, c.k_scale);
  const Typed v = AsCache(c.v, c.cache_type, c.v_scale);
  Device q_d = Upload(q.bytes), k_d = Upload(k.bytes), v_d = Upload(v.bytes);
  Device topk_d = Upload(c.topk);
  Device mask_d = rows != nullptr ? Allocate(4) : c.mask.Upload(c.bool_mask);
  const size_t width = c.q_type == kLiteRtNvidiaQsaFloat32 ? 4 : 2;
  const size_t out_bytes =
      static_cast<size_t>(s.rows) * s.q_heads * s.head_dim * width;
  Device out_d = Allocate(out_bytes);
  const size_t work_bytes = LiteRtNvidiaQsaAttentionWorkspaceBytes(&params);
  Device work_d = work_bytes != 0 ? Allocate(work_bytes) : nullptr;
  EXPECT_EQ(cudaMemset(out_d.get(), kOutPoison, out_bytes), cudaSuccess);
  if (work_bytes != 0) {
    EXPECT_EQ(cudaMemset(work_d.get(), kWorkspacePoison, work_bytes),
              cudaSuccess);
  }
  EXPECT_EQ(LiteRtNvidiaLaunchQsaAttention(
                &params, q_d.get(), k_d.get(), v_d.get(),
                static_cast<const int32_t*>(topk_d.get()), mask_d.get(), rows,
                out_d.get(), work_d.get(), nullptr),
            cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  TileLaunch launch;
  launch.out = Download<uint8_t>(out_d, out_bytes);
  if (work_bytes != 0) {
    launch.workspace = Download<uint8_t>(work_d, work_bytes);
  }
  return launch;
}

// A launch of the tensor-core kernel: row r is at position pos0 + r and sees
// the keys up to its own, the rows from `valid` on see nothing, and every row
// selects blocks at random among the complete ones before it.
struct TileConfig {
  const char* name;
  int32_t rows;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t head_dim;
  int32_t cache_len;
  int32_t block_topk;
  int32_t q_type;
  int32_t cache_type;
  int32_t int8_tiled;
  int32_t pos0;
  int32_t valid;
  uint32_t seed;
};

AttentionCase MakeTileCase(const TileConfig& cfg) {
  ref::AttentionShape shape;
  shape.rows = cfg.rows;
  shape.q_heads = cfg.q_heads;
  shape.kv_heads = cfg.kv_heads;
  shape.head_dim = cfg.head_dim;
  shape.cache_len = cfg.cache_len;
  shape.block_topk = cfg.block_topk;
  shape.scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  shape.value_columns = false;
  AttentionCase c = MakeAttentionCase(shape, cfg.seed);
  c.q_type = cfg.q_type;
  c.cache_type = cfg.cache_type;
  if (cfg.cache_type == kLiteRtNvidiaQsaCacheInt8) {
    c.k_scale = 0.0073f;
    c.v_scale = 0.0131f;
    c.int8_tiled = cfg.int8_tiled;
  }
  c.mask.Causal(cfg.pos0, cfg.valid);
  SelectRandomBlocks(c, cfg.pos0, cfg.seed + 1000);
  return c;
}

// Chunks at the start of a context, whose rows list every block before them,
// and far into one, whose rows select a few; FP16 and INT8 caches; chunks of
// enough tiles for one split and steps of a few rows, which split their
// lists.
std::vector<TileConfig> TileLptOrderConfigs() {
  return {
      {"start_r256_h4_g6_d256_fp16_cache", 256, 24, 4, 256, 4096, 64,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaFloat16, 0, 0, 256, 2101},
      {"start_r512_h2_g8_d256_int8_hp_bf16", 512, 16, 2, 256, 4096, 128,
       kLiteRtNvidiaQsaBFloat16, kLiteRtNvidiaQsaCacheInt8, 2, 0, 512, 2102},
      {"far_r256_h4_g6_d256_fp16_cache_bf16", 256, 24, 4, 256, 8192, 32,
       kLiteRtNvidiaQsaBFloat16, kLiteRtNvidiaQsaFloat16, 0, 8192 - 256 - 3,
       255, 2103},
      {"far_r256_h4_g6_d256_int8_fast", 256, 24, 4, 256, 8192, 32,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaCacheInt8, 1, 8192 - 256 - 3,
       256, 2104},
      {"far_r64_h12_g16_d64_fp16_cache", 64, 192, 12, 64, 4096, 12,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaFloat16, 0, 4096 - 64 - 3, 64,
       2105},
      {"step_r16_h2_g8_d128_int8_hp", 16, 16, 2, 128, 4096, 32,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaCacheInt8, 2, 4096 - 16 - 3, 16,
       2106},
      {"step_r8_h2_g8_d256_int8_hp", 8, 16, 2, 256, 4096, 32,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaCacheInt8, 2, 4096 - 8 - 3, 8,
       2107},
      {"step_r16_h4_g6_d256_fp16_cache", 16, 24, 4, 256, 4096, 24,
       kLiteRtNvidiaQsaBFloat16, kLiteRtNvidiaQsaFloat16, 0, 4096 - 16 - 3, 15,
       2108},
  };
}

using TileCaseFn = std::function<void(const char* name, const AttentionCase& c,
                                      const LiteRtNvidiaQsaRows* rows)>;

// Holds the launches of TileLptOrderConfigs and a step of the row model over
// two slots to the reference, and hands each to `run`.
void ForEachTileLptOrderCase(const TileCaseFn& run) {
  for (const TileConfig& cfg : TileLptOrderConfigs()) {
    SCOPED_TRACE(cfg.name);
    const AttentionCase c = MakeTileCase(cfg);
    CheckAttention(c, cfg.name);
    run(cfg.name, c, nullptr);
  }

  // The row model: rows 0..2 in slot 0, 3..5 in slot 1, each a linear chain
  // of its own; slot 1's caches follow slot 0's in the same buffers.
  {
    const char* name = "row_model_two_slots_r6_h2_g4_d256_fp16_cache";
    SCOPED_TRACE(name);
    ref::AttentionShape shape;
    shape.rows = 6;
    shape.q_heads = 8;
    shape.kv_heads = 2;
    shape.head_dim = 256;
    shape.cache_len = 256;
    shape.block_topk = 8;
    shape.scale = 0.1f;
    const int context = 101;
    AttentionCase c = MakeAttentionCase(shape, 2201);
    c.cache_type = kLiteRtNvidiaQsaFloat16;
    c.k = AsType(c.k, c.cache_type).held;
    c.v = AsType(c.v, c.cache_type).held;
    c.mask.Causal(context, 6);
    SelectRandomBlocks(c, context, 2202);
    AttentionCase slots = c;
    const size_t per_slot =
        static_cast<size_t>(shape.kv_heads) * shape.cache_len * shape.head_dim;
    Random random(2203);
    const std::vector<float> k1 =
        AsType(random.Values(per_slot, -1.0f, 1.0f), c.cache_type).held;
    const std::vector<float> v1 =
        AsType(random.Values(per_slot, -1.0f, 1.0f), c.cache_type).held;
    slots.k.insert(slots.k.end(), k1.begin(), k1.end());
    slots.v.insert(slots.v.end(), v1.begin(), v1.end());
    const std::vector<int32_t> slot_of = {0, 0, 0, 1, 1, 1};
    const std::vector<int32_t> slot_context = {context, context, context,
                                               60,      60,      60};
    const std::vector<int32_t> slot_write = {context, context + 1, context + 2,
                                             60,      61,          62};
    Device slot_d = Upload(slot_of), slot_context_d = Upload(slot_context);
    Device slot_write_d = Upload(slot_write);
    LiteRtNvidiaQsaRows slot_rows = {};
    slot_rows.context_len = static_cast<const int32_t*>(slot_context_d.get());
    slot_rows.write_index = static_cast<const int32_t*>(slot_write_d.get());
    slot_rows.slot = static_cast<const int32_t*>(slot_d.get());
    slot_rows.slot_stride = static_cast<int64_t>(per_slot);
    const std::vector<float> got = RunAttention(slots, &slot_rows);
    const size_t slot_elements =
        static_cast<size_t>(3) * shape.q_heads * shape.head_dim;
    for (int slot = 0; slot < 2; ++slot) {
      AttentionCase one = c;
      one.shape.rows = 3;
      one.q.clear();
      for (int h = 0; h < shape.q_heads; ++h) {
        for (int r = 0; r < 3; ++r) {
          const float* row =
              c.q.data() +
              (static_cast<size_t>(h) * 6 + slot * 3 + r) * shape.head_dim;
          one.q.insert(one.q.end(), row, row + shape.head_dim);
        }
      }
      one.topk.assign(c.topk.begin() + slot * 3 * shape.block_topk,
                      c.topk.begin() + (slot * 3 + 3) * shape.block_topk);
      if (slot == 1) {
        one.k = k1;
        one.v = v1;
      }
      const int base = slot_context[slot * 3];
      const auto want = ref::SparseAttention(
          one.shape, one.q, one.k, one.v, one.topk,
          [&](int row, int token) { return token <= base + row; });
      const std::vector<float> slice(got.begin() + slot * slot_elements,
                                     got.begin() + (slot + 1) * slot_elements);
      ExpectClose(slice, want, 2e-3f, "slot " + std::to_string(slot));
    }
    run(name, slots, &slot_rows);
  }
}

struct ScopedQsaTileLptOrder {
  explicit ScopedQsaTileLptOrder(int32_t enabled) {
    LiteRtNvidiaSetQsaTileLptOrder(enabled);
  }
  ~ScopedQsaTileLptOrder() { LiteRtNvidiaSetQsaTileLptOrder(-1); }
};

// A tensor-core launch that starts its last tile first leaves the bits of
// one that starts its tiles in ascending order, in the output and in the
// whole workspace.
TEST(QsaAttentionTest, TileLptOrderMatchesAscendingBitForBit) {
  const auto compare = [](const char* name, const AttentionCase& c,
                          const LiteRtNvidiaQsaRows* rows) {
    SCOPED_TRACE(name);
    TileLaunch lpt, ascending;
    {
      ScopedQsaTileLptOrder on(1);
      lpt = RunTileLaunch(c, rows);
    }
    {
      ScopedQsaTileLptOrder off(0);
      ascending = RunTileLaunch(c, rows);
    }
    ASSERT_FALSE(lpt.out.empty());
    EXPECT_EQ(lpt.out, ascending.out);
    EXPECT_EQ(lpt.workspace, ascending.workspace);
    // The launch wrote every row.
    const std::vector<float> values = FromType(lpt.out, c.q_type);
    for (const float value : values) {
      ASSERT_TRUE(std::isfinite(value));
    }
  };
  ForEachTileLptOrderCase(compare);
  // More chunks of one split: a whole prompt chunk at the start of a context
  // and one far into it, a tile count that is not a multiple of anything, a
  // padded tail, and the three head sizes.
  const TileConfig more[] = {
      {"start_r1024_h4_g6_d256_fp16_cache", 1024, 24, 4, 256, 4096, 256,
       kLiteRtNvidiaQsaBFloat16, kLiteRtNvidiaQsaFloat16, 0, 0, 1024, 2301},
      {"far_r1024_h2_g8_d256_int8_hp_padded", 1024, 16, 2, 256, 8192, 64,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaCacheInt8, 2, 8192 - 1024 - 3,
       1011, 2302},
      {"start_r437_h4_g6_d256_int8_fast", 437, 24, 4, 256, 2048, 128,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaCacheInt8, 1, 0, 437, 2303},
      {"start_r256_h12_g16_d64_fp16_cache", 256, 192, 12, 64, 2048, 64,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaFloat16, 0, 0, 256, 2304},
      {"start_r512_h4_g6_d128_int8_hp", 512, 24, 4, 128, 2048, 128,
       kLiteRtNvidiaQsaFloat16, kLiteRtNvidiaQsaCacheInt8, 2, 0, 512, 2305},
  };
  for (const TileConfig& cfg : more) {
    compare(cfg.name, MakeTileCase(cfg), nullptr);
  }
}

}  // namespace
