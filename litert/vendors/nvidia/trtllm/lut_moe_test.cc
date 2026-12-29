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

#include "litert/vendors/nvidia/trtllm/lut_moe.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"

extern "C" int32_t LiteRtNvidiaParseLutMoeDecodeTileForTest(const char* value);
extern "C" void LiteRtNvidiaSetLutMoeDecodeTileForTest(int32_t tile);
extern "C" int32_t LiteRtNvidiaGetLutMoeDecodeTileForTest();
extern "C" cudaError_t LiteRtNvidiaLaunchLutMoeDirectProjectionForTest(
    const LiteRtNvidiaLutMoeShape* s, const LiteRtNvidiaLutMoeSlotArena* a,
    const LiteRtNvidiaLutTables* tables, const void* activation,
    int32_t activation_type, const int32_t* top_indices,
    const float* top_weights, const int32_t* slot_of, float* out, bool is_up,
    cudaStream_t stream);

namespace litert::nvidia::lut {
namespace {

class LutMoeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
      GTEST_SKIP() << "no CUDA device";
    }
  }
};

template <class T>
class Buffer {
 public:
  explicit Buffer(size_t count) : count_(count) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, count * sizeof(T)), cudaSuccess);
    data_ = static_cast<T*>(p);
  }
  ~Buffer() { cudaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  T* data() const { return data_; }
  void Upload(const std::vector<T>& v) const {
    EXPECT_LE(v.size(), count_);
    if (v.size() > count_) return;
    EXPECT_EQ(cudaMemcpy(data_, v.data(), v.size() * sizeof(T),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
  }

 private:
  size_t count_;
  T* data_;
};

constexpr int kReluSquare = kLiteRtNvidiaLutActivationReluSquare;
constexpr int kFloat = kLiteRtNvidiaLutFloat32;
constexpr int kBf16 = kLiteRtNvidiaLutBf16;

class ScopedDecodeTileOverride {
 public:
  explicit ScopedDecodeTileOverride(int32_t tile) {
    LiteRtNvidiaSetLutMoeDecodeTileForTest(tile);
  }
  ~ScopedDecodeTileOverride() { LiteRtNvidiaSetLutMoeDecodeTileForTest(0); }
  ScopedDecodeTileOverride(const ScopedDecodeTileOverride&) = delete;
  ScopedDecodeTileOverride& operator=(const ScopedDecodeTileOverride&) = delete;
};

LiteRtNvidiaLutMoeShape Small(int rows) {
  return {rows, /*top_k=*/4, /*experts=*/20, /*model_dim=*/64,
          /*hidden_dim=*/128, kReluSquare, /*activation_limit=*/16.0f};
}

// Keep both layouts on the device. Only routed experts need initialization,
// so a full-sized geometry requires just one host record at a time.
class DeviceMoe {
 public:
  DeviceMoe(const LiteRtNvidiaLutMoeShape& s, int block, int bits = 4)
      : shape(s),
        codes(static_cast<size_t>(s.model_dim) * s.hidden_dim * bits / 8),
        scales(static_cast<size_t>(s.model_dim) * s.hidden_dim / block),
        stride(2 * (codes + scales)),
        tables(MakeLutTables(bits == 4 ? LutCodeFormat::kE2m1
                                       : LutCodeFormat::kE4m3,
                             block == 16 ? LutScaleFormat::kE4m3
                                         : LutScaleFormat::kUe8m0)),
        ids(s.rows * s.top_k),
        routed(s.experts),
        resident(stride * s.experts),
        pool(stride * s.experts),
        up(s.experts),
        down(s.experts),
        x(s.rows * s.model_dim),
        indices(ids.size()),
        weights(ids.size()),
        plan(s.experts * s.experts),
        workspace(LiteRtNvidiaLutMoeWorkspaceBytes(&shape)),
        output(s.rows * s.model_dim) {
    if (::testing::Test::HasFailure()) return;
    std::mt19937 rng(412);
    std::vector<float> activations(s.rows * s.model_dim);
    for (float& v : activations) {
      v = (static_cast<int>(rng() % 257) - 128) / 128.0f;
    }
    x.Upload(activations);
    std::vector<float> routing(ids.size());
    for (int r = 0; r < s.rows; ++r) {
      for (int j = 0; j < s.top_k; ++j) {
        // One frequent expert crosses multiple GEMM groups on long sequences.
        const int e =
            j == 0 ? s.experts - 1 : (5 * r + j - 1) % (s.experts - 1);
        routed[e] = true;
        ids[r * s.top_k + j] = e;
        routing[r * s.top_k + j] = (1 + rng() % 97) / 97.f;
      }
    }
    indices.Upload(ids);
    weights.Upload(routing);
    std::vector<float> up_scale(s.experts, 1), down_scale(s.experts, 1);
    std::vector<uint8_t> record(stride);
    for (int e = 0; e < s.experts; ++e) {
      if (!routed[e]) continue;
      for (size_t i = 0; i < 2 * codes; i += 4) {
        // Clear the high exponent bit of E4M3 codes to exclude NaNs.
        const uint32_t word = bits == 8 ? rng() & 0xbfbfbfbfu : rng();
        std::memcpy(record.data() + i, &word, sizeof(word));
      }
      for (size_t i = 2 * codes; i < stride; ++i) {
        record[i] = block == 16 ? 0x28 + rng() % 16 : 119 + rng() % 4;
      }
      if (block == 16) {
        up_scale[e] = (3 + e % 13) / 512.f;
        down_scale[e] = (2 + e % 7) / 256.f;
      }
      EXPECT_EQ(cudaMemcpy(resident.data() + e * stride, record.data(), stride,
                           cudaMemcpyHostToDevice),
                cudaSuccess) << e;
    }
    up.Upload(up_scale);
    down.Upload(down_scale);
    resident_weights = {resident.data(),
                        resident.data() + 2 * codes,
                        resident.data() + codes,
                        resident.data() + 2 * codes + scales,
                        stride, up.data(), down.data(), bits, block};
    // For block 32, check that absent tensor scales are equivalent to ones.
    arena = {base.data(), slots.data(), stride, 0, 2 * codes, codes,
             2 * codes + scales, block == 16 ? up.data() : nullptr,
             block == 16 ? down.data() : nullptr, bits, block};
    Regions(pool.data(), s.experts, nullptr, 0);
  }

  void Regions(const uint8_t* first, int n0, const uint8_t* second, int n1) {
    base.Upload({first, second});
    slots.Upload({n0, n1});
  }

  void Place(const int32_t* table) {
    for (int e = 0; e < shape.experts; ++e) {
      if (!routed[e] || table[e] < 0) continue;
      EXPECT_EQ(cudaMemcpy(pool.data() + table[e] * stride,
                           resident.data() + e * stride, stride,
                           cudaMemcpyDeviceToDevice),
                cudaSuccess) << e;
    }
  }

  void Poison() {
    EXPECT_EQ(cudaMemset(workspace.data(), 0xff,
                         LiteRtNvidiaLutMoeWorkspaceBytes(&shape)),
              cudaSuccess);
    EXPECT_EQ(cudaMemset(output.data(), 0xff,
                         shape.rows * shape.model_dim * sizeof(float)),
              cudaSuccess);
  }

  cudaError_t Contiguous() {
    return LiteRtNvidiaLaunchLutMoe(
        &shape, &resident_weights, &tables, x.data(), kFloat, indices.data(),
        weights.data(), output.data(), kFloat, workspace.data(), nullptr);
  }

  cudaError_t Pass(const int32_t* table, cudaStream_t stream = nullptr) {
    return LiteRtNvidiaLaunchLutMoePass(
        &shape, &arena, &tables, x.data(), kFloat, indices.data(),
        weights.data(), table, workspace.data(), stream);
  }

  cudaError_t Combine(int count, cudaStream_t stream = nullptr) {
    return LiteRtNvidiaLaunchLutMoeCombine(
        &shape, indices.data(), count == 0 ? nullptr : plan.data(), count,
        workspace.data(), output.data(), kFloat, stream);
  }

  std::vector<uint32_t> Bits() const {
    std::vector<uint32_t> bits(shape.rows * shape.model_dim);
    EXPECT_EQ(cudaMemcpy(bits.data(), output.data(),
                         bits.size() * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    return bits;
  }

  LiteRtNvidiaLutMoeShape shape;
  size_t codes, scales, stride;
  LiteRtNvidiaLutTables tables;
  LiteRtNvidiaLutMoeWeights resident_weights{};
  LiteRtNvidiaLutMoeSlotArena arena{};
  std::vector<int32_t> ids;
  std::vector<bool> routed;
  Buffer<uint8_t> resident, pool;
  Buffer<float> up, down, x;
  Buffer<int32_t> indices;
  Buffer<float> weights;
  Buffer<int32_t> plan;
  Buffer<const uint8_t*> base{2};
  Buffer<int32_t> slots{2};
  Buffer<uint8_t> workspace;
  Buffer<float> output;
};

std::vector<int32_t> ReverseSlots(int experts) {
  std::vector<int32_t> table(experts);
  std::iota(table.rbegin(), table.rend(), 0);
  return table;
}

TEST_F(LutMoeTest, SlotIndexedIsBitIdenticalToContiguous) {
  struct Example {
    LiteRtNvidiaLutMoeShape shape;
    int block;
  };
  std::vector<Example> examples;
  for (int rows : {1, 2, 7, 8, 9, 64, 300}) {
    examples.push_back({Small(rows), 16});
    examples.push_back({Small(rows), 32});
  }
  for (int rows : {1, 8}) {
    // Shape A and Shape B, respectively.
    examples.push_back({{rows, 10, 512, 768, 4096, kReluSquare, 16.0f}, 32});
    examples.push_back({{rows, 22, 512, 1024, 2688, kReluSquare, 0.0f}, 16});
  }
  for (const auto& [s, block] : examples) {
    SCOPED_TRACE(::testing::Message() << s.rows << " rows, block " << block
                                     << ", model dim " << s.model_dim);
    DeviceMoe m(s, block);
    ASSERT_FALSE(HasFailure());
    ASSERT_EQ(m.Contiguous(), cudaSuccess);
    const auto single = m.Bits();
    ASSERT_TRUE(std::any_of(single.begin(), single.end(),
                            [](uint32_t v) { return (v & 0x7fffffff) != 0; }));
    ASSERT_TRUE(std::none_of(single.begin(), single.end(), [](uint32_t v) {
      return (v & 0x7f800000) == 0x7f800000;
    }));

    const auto table = ReverseSlots(s.experts);
    m.Place(table.data());
    m.plan.Upload(table);
    m.Poison();
    ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
    ASSERT_EQ(m.Combine(1), cudaSuccess);
    EXPECT_EQ(m.Bits(), single);
  }
}

TEST_F(LutMoeTest, SmallBatchesMatchSingleRowLaunchesBitForBit) {
  // 34 and 130 chunks select 64 and 128 threads. Swap the widths to test
  // both projections with multiple active warps and a second chunk iteration.
  constexpr int kNarrow = 34 * 32;
  constexpr int kWide = 130 * 32;
  for (int bits : {4, 8}) {
    for (int model : {kNarrow, kWide}) {
      const int hidden = model == kNarrow ? kWide : kNarrow;
      DeviceMoe m({8, 2, 4, model, hidden, kReluSquare, 16.0f}, 32, bits);
      ASSERT_FALSE(HasFailure());
      for (int rows = 2; rows <= 8; ++rows) {
        SCOPED_TRACE(::testing::Message() << "rows=" << rows << " bits=" << bits
                                         << " model=" << model);
        m.shape.rows = rows;
        if (rows == 7) {
          // One extra pair for the frequent expert fills an eight-pair group
          // before the GEMM cutoff. Other experts still have partial groups.
          m.ids[1] = m.ids[0];
          m.indices.Upload(m.ids);
        }
        if (rows == 8) {
          // GEMM starts at eight rows. Use one-hot inputs and small integers
          // so BF16 staging and a different reduction order are both exact.
          m.shape.activation_limit = 0.0f;
          std::vector<float> x(rows * model, 0.0f);
          for (int r = 0; r < rows; ++r) x[r * model + r] = 1.0f;
          m.x.Upload(x);
          for (int i = 0; i < 256; ++i) {
            m.tables.code[i] = i % 3 - 1;
            m.tables.scale[i] = 1.0f;
          }
        }
        m.Poison();
        ASSERT_EQ(m.Contiguous(), cudaSuccess);
        const auto batch = m.Bits();
        m.Poison();
        auto single = m.shape;
        single.rows = 1;
        for (int r = 0; r < rows; ++r) {
          const int start = r * single.top_k;
          ASSERT_EQ(LiteRtNvidiaLaunchLutMoe(
                        &single, &m.resident_weights, &m.tables,
                        m.x.data() + r * model, kFloat, m.indices.data() + start,
                        m.weights.data() + start, m.output.data() + r * model,
                        kFloat, m.workspace.data(), nullptr),
                    cudaSuccess) << r;
        }
        EXPECT_EQ(batch, m.Bits());
      }
    }
  }
}

TEST_F(LutMoeTest, DecodePreservesDuplicatePairsAcrossSlotPasses) {
  // Swap input widths to exercise both projections with 64 and 128 threads.
  for (int bits : {4, 8}) {
    for (int model : {128, 4160}) {
      SCOPED_TRACE(::testing::Message()
                   << "bits=" << bits << " model=" << model);
      const int hidden = model == 128 ? 4160 : 128;
      DeviceMoe m({1, 4, 4, model, hidden, kReluSquare, 16.0f}, 16, bits);
      ASSERT_FALSE(HasFailure());
      m.indices.Upload({3, 0, 3, 2});
      ASSERT_EQ(m.Contiguous(), cudaSuccess);
      const auto expected = m.Bits();

      // Null slot table: expert ID is the slot, including the borrowed half.
      m.Regions(m.resident.data(), 2, m.resident.data() + 2 * m.stride, 2);
      m.Poison();
      ASSERT_EQ(m.Pass(nullptr), cudaSuccess);
      ASSERT_EQ(m.Combine(0), cudaSuccess);
      EXPECT_EQ(m.Bits(), expected);

      // Reverse the regions. Both hits on expert 3 must survive the miss pass
      // in their distinct pair rows, each with its own routing weight.
      m.Regions(m.resident.data() + 2 * m.stride, 2, m.resident.data(), 2);
      m.plan.Upload({-1, -1, -1, 1, 2, -1, 0, -1});
      m.Poison();
      ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
      ASSERT_EQ(m.Pass(m.plan.data() + 4), cudaSuccess);
      ASSERT_EQ(m.Combine(2), cudaSuccess);
      EXPECT_EQ(m.Bits(), expected);
    }
  }
}

TEST_F(LutMoeTest, DecodeGraphReadsRoutesWithoutASeparateRoutingNode) {
  DeviceMoe m({1, 4, 4, 64, 128, kReluSquare, 16.0f}, 32);
  ASSERT_FALSE(HasFailure());
  ASSERT_EQ(LiteRtNvidiaLutMoePreload(), cudaSuccess);
  m.Regions(m.resident.data(), 2, m.resident.data() + 2 * m.stride, 2);
  m.plan.Upload({0, 1, 2, 3});
  ASSERT_EQ(m.Contiguous(), cudaSuccess);
  const auto all = m.Bits();

  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_EQ(m.Pass(m.plan.data(), stream), cudaSuccess);
  ASSERT_EQ(m.Combine(1, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  size_t nodes = 0;
  ASSERT_EQ(cudaGraphGetNodes(graph, nullptr, &nodes), cudaSuccess);
  EXPECT_EQ(nodes, 3u);  // Up, down, combine.
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  m.Poison();
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(m.Bits(), all);

  // Only expert 3 remains. Ignore invalid IDs and an unowned slot, but zero
  // the poisoned partial of expert 2: its nonnegative slot is out of bounds.
  m.indices.Upload({3, -1, -1, -1});
  ASSERT_EQ(m.Contiguous(), cudaSuccess);
  const auto hot = m.Bits();
  ASSERT_NE(hot, all);
  m.indices.Upload({3, 4, 0, 2});
  m.plan.Upload({-1, 1, 4, 3});
  m.Poison();
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(m.Bits(), hot);
  ASSERT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  ASSERT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST_F(LutMoeTest, TwoPassIsBitIdenticalToSinglePass) {
  for (int rows : {1, 7, 8, 64}) {
    SCOPED_TRACE(rows);
    const auto s = Small(rows);
    DeviceMoe m(s, 16);
    ASSERT_FALSE(HasFailure());
    const auto table = ReverseSlots(s.experts);
    m.Place(table.data());
    m.plan.Upload(table);
    ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
    ASSERT_EQ(m.Combine(1), cudaSuccess);
    const auto single = m.Bits();

    for (int hits : {0, s.experts * 3 / 10, s.experts}) {
      SCOPED_TRACE(hits);
      std::vector<int32_t> plan(2 * s.experts, -1);
      for (int e = 0; e < s.experts; ++e) {
        plan[(e < hits ? 0 : s.experts) + e] = table[e];
      }
      m.plan.Upload(plan);
      m.Poison();
      ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
      ASSERT_EQ(m.Pass(m.plan.data() + s.experts), cudaSuccess);
      ASSERT_EQ(m.Combine(2), cudaSuccess);
      EXPECT_EQ(m.Bits(), single);
    }
  }
}

TEST_F(LutMoeTest, SkippedExpertsContributeExactZeros) {
  for (int rows : {1, 9}) {
    SCOPED_TRACE(rows);
    const auto s = Small(rows);
    DeviceMoe m(s, 32);
    ASSERT_FALSE(HasFailure());
    auto table = ReverseSlots(s.experts);
    m.Place(table.data());
    auto masked = m.ids;
    std::replace(masked.begin(), masked.end(), s.experts - 1, -1);
    m.indices.Upload(masked);
    ASSERT_EQ(m.Contiguous(), cudaSuccess);
    const auto without_hot = m.Bits();

    m.indices.Upload(m.ids);
    table.back() = -1;
    m.plan.Upload(table);
    m.Poison();
    ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
    ASSERT_EQ(m.Combine(1), cudaSuccess);
    EXPECT_EQ(m.Bits(), without_hot);

    // Leave valid partial rows from the preceding launch in the workspace.
    m.plan.Upload(std::vector<int32_t>(s.experts, -1));
    ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
    ASSERT_EQ(m.Combine(1), cudaSuccess);
    EXPECT_EQ(m.Bits(), std::vector<uint32_t>(s.rows * s.model_dim, 0));
  }
}

TEST_F(LutMoeTest, WavesAreBitIdenticalToSingleWave) {
  const auto s = Small(300);
  DeviceMoe m(s, 32);
  ASSERT_FALSE(HasFailure());
  m.Regions(m.resident.data(), s.experts, nullptr, 0);
  ASSERT_EQ(m.Pass(nullptr), cudaSuccess);
  ASSERT_EQ(m.Combine(0), cudaSuccess);
  const auto single = m.Bits();

  for (int width : {s.top_k, s.experts / 4, s.experts}) {
    SCOPED_TRACE(width);
    const int waves = (s.experts + width - 1) / width;
    std::vector<int32_t> plan(waves * s.experts, -1);
    for (int e = 0; e < s.experts; ++e) {
      plan[(e / width) * s.experts + e] = e % width;
    }
    m.Regions(m.pool.data(), width, nullptr, 0);
    m.plan.Upload(plan);
    m.Poison();
    for (int wave = 0; wave < waves; ++wave) {
      // Overwrite the same slots each wave, preserving the partial rows.
      m.Place(plan.data() + wave * s.experts);
      ASSERT_EQ(m.Pass(m.plan.data() + wave * s.experts), cudaSuccess) << wave;
    }
    ASSERT_EQ(m.Combine(waves), cudaSuccess);
    EXPECT_EQ(m.Bits(), single);
  }
}

TEST_F(LutMoeTest, BorrowedRegionIsBitIdentical) {
  for (int rows : {2, 8}) {
    SCOPED_TRACE(rows);
    const auto s = Small(rows);
    DeviceMoe m(s, 16);
    ASSERT_FALSE(HasFailure());
    ASSERT_EQ(m.Contiguous(), cudaSuccess);
    const auto single = m.Bits();
    const int half = s.experts / 2;
    auto table = ReverseSlots(s.experts);
    m.Place(table.data());
    // Swap the two halves: ignoring the boundary or using a global index
    // within the borrowed region now reads the wrong record.
    m.Regions(m.pool.data() + half * m.stride, half, m.pool.data(), half);
    for (int32_t& slot : table) slot = (slot + half) % s.experts;
    m.plan.Upload(table);
    m.Poison();
    ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
    ASSERT_EQ(m.Combine(1), cudaSuccess);
    EXPECT_EQ(m.Bits(), single);

    m.Regions(nullptr, 0, nullptr, 0);
    ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
    ASSERT_EQ(m.Combine(1), cudaSuccess);
    EXPECT_EQ(m.Bits(), std::vector<uint32_t>(s.rows * s.model_dim, 0));
  }
}

TEST_F(LutMoeTest, ReplaysAsCapturedGraph) {
  const auto s = Small(8);
  DeviceMoe m(s, 32);
  ASSERT_FALSE(HasFailure());
  auto table = ReverseSlots(s.experts);
  m.Place(table.data());
  m.plan.Upload(table);
  ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
  ASSERT_EQ(m.Combine(1), cudaSuccess);
  const auto original = m.Bits();

  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
  ASSERT_EQ(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
            cudaSuccess);
  ASSERT_EQ(m.Pass(m.plan.data(), stream), cudaSuccess);
  ASSERT_EQ(m.Combine(1, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamEndCapture(stream, &graph), cudaSuccess);
  ASSERT_EQ(cudaGraphInstantiate(&exec, graph, 0), cudaSuccess);
  m.Poison();
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(m.Bits(), original);

  // Change both region words and the slot table without recapturing. Drop
  // the frequent expert so an accidental replay of the old plan cannot pass.
  const int half = s.experts / 2;
  m.Regions(m.pool.data() + half * m.stride, half, m.pool.data(), half);
  for (int32_t& slot : table) slot = (slot + half) % s.experts;
  table.back() = -1;
  m.plan.Upload(table);
  m.Poison();
  ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
  ASSERT_EQ(m.Combine(1), cudaSuccess);
  const auto updated = m.Bits();
  ASSERT_NE(updated, original);
  m.Poison();
  ASSERT_EQ(cudaGraphLaunch(exec, stream), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
  EXPECT_EQ(m.Bits(), updated);
  EXPECT_EQ(cudaGraphExecDestroy(exec), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
  EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(LutMoeDecodeTileTest, ParsesKnobAndFallsBackToEight) {
  EXPECT_EQ(LiteRtNvidiaParseLutMoeDecodeTileForTest("8"), 8);
  EXPECT_EQ(LiteRtNvidiaParseLutMoeDecodeTileForTest("16"), 16);
  EXPECT_EQ(LiteRtNvidiaParseLutMoeDecodeTileForTest("32"), 32);
  for (const char* invalid :
       {static_cast<const char*>(nullptr), "", "0", "4", "12", "24", "64",
        "-16", "16x", " 16", "16 ", "abc"}) {
    SCOPED_TRACE(invalid == nullptr ? "<null>" : invalid);
    EXPECT_EQ(LiteRtNvidiaParseLutMoeDecodeTileForTest(invalid), 8);
  }

  const int32_t expected_env = LiteRtNvidiaParseLutMoeDecodeTileForTest(
      std::getenv("LITERT_NVIDIA_LUT_MOE_DECODE_TILE"));
  EXPECT_EQ(LiteRtNvidiaGetLutMoeDecodeTileForTest(), expected_env);
  {
    ScopedDecodeTileOverride guard(8);
    EXPECT_EQ(LiteRtNvidiaGetLutMoeDecodeTileForTest(), 8);
  }
  {
    ScopedDecodeTileOverride guard(16);
    EXPECT_EQ(LiteRtNvidiaGetLutMoeDecodeTileForTest(), 16);
  }
  {
    ScopedDecodeTileOverride guard(32);
    EXPECT_EQ(LiteRtNvidiaGetLutMoeDecodeTileForTest(), 32);
  }
  for (int32_t invalid : {1, 4, 12, 24, 64, -8}) {
    SCOPED_TRACE(invalid);
    ScopedDecodeTileOverride guard(invalid);
    EXPECT_EQ(LiteRtNvidiaGetLutMoeDecodeTileForTest(), 8);
  }
  EXPECT_EQ(LiteRtNvidiaGetLutMoeDecodeTileForTest(), expected_env);
}

TEST_F(LutMoeTest, WideDecodeTilesMatchTile8BitForBit) {
  ASSERT_EQ(LiteRtNvidiaLutMoePreload(), cudaSuccess);
  for (int bits : {4, 8}) {
    for (int block : {16, 32}) {
      // Swap widths to exercise both 64-thread and 128-thread kernels on both
      // up and down projections.
      for (int model : {128, 4160}) {
        SCOPED_TRACE(::testing::Message() << "bits=" << bits << " block="
                                          << block << " model=" << model);
        const int hidden = model == 128 ? 4160 : 128;
        DeviceMoe m({1, 4, 4, model, hidden, kReluSquare, 16.0f}, block, bits);
        ASSERT_FALSE(HasFailure());
        m.indices.Upload({3, 0, 3, 2});
        ASSERT_EQ(m.Contiguous(), cudaSuccess);
        const auto contiguous = m.Bits();

        m.Regions(m.resident.data() + 2 * m.stride, 2, m.resident.data(), 2);
        std::vector<uint32_t> tile8_two_pass;
        std::vector<uint32_t> tile8_oob;
        {
          ScopedDecodeTileOverride tile8(8);
          m.plan.Upload({-1, -1, -1, 1, 2, -1, 0, -1});
          m.Poison();
          ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
          ASSERT_EQ(m.Pass(m.plan.data() + 4), cudaSuccess);
          ASSERT_EQ(m.Combine(2), cudaSuccess);
          tile8_two_pass = m.Bits();
          ASSERT_EQ(tile8_two_pass, contiguous);

          // Exercise OOB slot zeroing (expert 2 -> slot 4 >= 2 + 2) and
          // invalid expert IDs (4) alongside one valid expert (3 -> slot 1).
          m.indices.Upload({3, 4, 0, 2});
          m.plan.Upload({-1, 0, 4, 1});
          m.Poison();
          ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
          ASSERT_EQ(m.Combine(1), cudaSuccess);
          tile8_oob = m.Bits();
        }

        // Test tile 16, tile 32, and an invalid value that falls back to 8.
        for (int32_t tile : {16, 32, 24}) {
          SCOPED_TRACE(::testing::Message() << "tile=" << tile);
          ScopedDecodeTileOverride guard(tile);
          m.indices.Upload({3, 0, 3, 2});
          m.plan.Upload({-1, -1, -1, 1, 2, -1, 0, -1});
          m.Poison();
          ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
          ASSERT_EQ(m.Pass(m.plan.data() + 4), cudaSuccess);
          ASSERT_EQ(m.Combine(2), cudaSuccess);
          EXPECT_EQ(m.Bits(), tile8_two_pass);

          m.indices.Upload({3, 4, 0, 2});
          m.plan.Upload({-1, 0, 4, 1});
          m.Poison();
          ASSERT_EQ(m.Pass(m.plan.data()), cudaSuccess);
          ASSERT_EQ(m.Combine(1), cudaSuccess);
          EXPECT_EQ(m.Bits(), tile8_oob);
        }
      }
    }
  }
}

TEST_F(LutMoeTest, WideDecodeTilesHandleNonMultipleOutputSize) {
  constexpr int kTopK = 4;
  constexpr int kExperts = 4;
  constexpr int kGuard = 64;
  constexpr uint32_t kSentinelBits = 0x4640e600u;  // 12345.5f
  constexpr int kBlock = 32;
  const auto align16 = [](size_t v) { return (v + 15) & ~size_t{15}; };

  for (int bits : {4, 8}) {
    const auto tables = MakeLutTables(
        bits == 4 ? LutCodeFormat::kE2m1 : LutCodeFormat::kE4m3,
        LutScaleFormat::kUe8m0);
    for (int input_size : {64, 4160}) {
      // 24 (< 32, single partial tile for tile 32), 75 (partial for 8/16/32),
      // and 88 (tail 8 for tile 16, tail 24 for tile 32).
      for (int output_size : {24, 75, 88}) {
        for (bool is_up : {true, false}) {
          SCOPED_TRACE(::testing::Message()
                       << "bits=" << bits << " in=" << input_size
                       << " out=" << output_size << " up=" << is_up);
          const size_t codes =
              static_cast<size_t>(input_size) * output_size * bits / 8;
          const size_t scales =
              static_cast<size_t>(input_size) * output_size / kBlock;
          const size_t scales_offset = align16(codes);
          const size_t stride = align16(scales_offset + scales);

          std::mt19937 rng(701 + bits * 17 + input_size + output_size + is_up);
          const int act_rows = is_up ? 1 : kTopK;
          std::vector<float> act_host(act_rows * input_size);
          for (float& v : act_host) {
            v = (static_cast<int>(rng() % 257) - 128) / 128.0f;
          }
          std::vector<float> weights_host(kTopK);
          for (float& v : weights_host) v = (1 + rng() % 97) / 97.0f;
          std::vector<float> tensor_scale_host(kExperts);
          for (int e = 0; e < kExperts; ++e) {
            tensor_scale_host[e] = (3 + e % 5) / 16.0f;
          }
          std::vector<uint8_t> pool_host(kExperts * stride, 0);
          for (int e = 0; e < kExperts; ++e) {
            uint8_t* rec = pool_host.data() + e * stride;
            for (size_t i = 0; i < codes; i += 4) {
              const uint32_t word = bits == 8 ? rng() & 0xbfbfbfbfu : rng();
              std::memcpy(rec + i, &word, sizeof(word));
            }
            for (size_t i = 0; i < scales; ++i) {
              rec[scales_offset + i] = 119 + rng() % 4;
            }
          }

          Buffer<uint8_t> pool(pool_host.size());
          Buffer<float> act(act_host.size());
          Buffer<float> top_weights(kTopK);
          Buffer<float> tensor_scale(kExperts);
          Buffer<int32_t> indices(kTopK);
          Buffer<int32_t> slot_of(kExperts);
          Buffer<const uint8_t*> base(2);
          Buffer<int32_t> slots(2);
          Buffer<uint32_t> out(kTopK * output_size + kGuard);
          ASSERT_FALSE(HasFailure());

          pool.Upload(pool_host);
          act.Upload(act_host);
          top_weights.Upload(weights_host);
          tensor_scale.Upload(tensor_scale_host);
          base.Upload({pool.data(), pool.data() + 2 * stride});
          slots.Upload({2, 2});

          const LiteRtNvidiaLutMoeShape shape{
              /*rows=*/1,
              kTopK,
              kExperts,
              /*model_dim=*/is_up ? input_size : output_size,
              /*hidden_dim=*/is_up ? output_size : input_size,
              kReluSquare,
              /*activation_limit=*/16.0f};
          const LiteRtNvidiaLutMoeSlotArena arena{
              base.data(),
              slots.data(),
              stride,
              /*up_codes=*/0,
              /*up_scales=*/is_up ? scales_offset : 0,
              /*down_codes=*/0,
              /*down_scales=*/is_up ? 0 : scales_offset,
              /*up_tensor_scale=*/is_up ? tensor_scale.data() : nullptr,
              /*down_tensor_scale=*/is_up ? nullptr : tensor_scale.data(),
              bits,
              kBlock};

          const std::vector<uint32_t> init_out(kTopK * output_size + kGuard,
                                               kSentinelBits);
          const auto run = [&](int32_t tile, const std::vector<int32_t>& ids,
                               const std::vector<int32_t>& table) {
            ScopedDecodeTileOverride guard(tile);
            indices.Upload(ids);
            slot_of.Upload(table);
            out.Upload(init_out);
            EXPECT_EQ(
                LiteRtNvidiaLaunchLutMoeDirectProjectionForTest(
                    &shape, &arena, &tables, act.data(), kFloat, indices.data(),
                    top_weights.data(), slot_of.data(),
                    reinterpret_cast<float*>(out.data()), is_up, nullptr),
                cudaSuccess);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<uint32_t> got(init_out.size());
            EXPECT_EQ(cudaMemcpy(got.data(), out.data(),
                                 got.size() * sizeof(uint32_t),
                                 cudaMemcpyDeviceToHost),
                      cudaSuccess);
            return got;
          };

          // Case 1: valid slots across both regions + duplicate expert IDs.
          const std::vector<int32_t> ids_valid = {3, 0, 3, 2};
          const std::vector<int32_t> table_valid = {2, 3, 0, 1};
          const auto ref_valid = run(8, ids_valid, table_valid);
          // Case 2: mix of valid (3 -> slot 1), unowned (0 -> -1), invalid ID
          // (4), and OOB slot (2 -> slot 4 >= 2 + 2).
          const std::vector<int32_t> ids_edge = {3, 0, 4, 2};
          const std::vector<int32_t> table_edge = {-1, 0, 4, 1};
          const auto ref_edge = run(8, ids_edge, table_edge);

          for (int32_t tile : {16, 32}) {
            SCOPED_TRACE(::testing::Message() << "tile=" << tile);
            const auto got_valid = run(tile, ids_valid, table_valid);
            EXPECT_EQ(got_valid, ref_valid);
            for (int g = 0; g < kGuard; ++g) {
              EXPECT_EQ(got_valid[kTopK * output_size + g], kSentinelBits) << g;
            }
            const auto got_edge = run(tile, ids_edge, table_edge);
            EXPECT_EQ(got_edge, ref_edge);
            for (int g = 0; g < kGuard; ++g) {
              EXPECT_EQ(got_edge[kTopK * output_size + g], kSentinelBits) << g;
            }
          }
        }
      }
    }
  }
}

struct ScopedTimingGraph {
  cudaStream_t stream = nullptr;
  std::vector<cudaGraph_t> graphs;
  std::vector<cudaGraphExec_t> execs;

  ~ScopedTimingGraph() {
    for (cudaGraphExec_t e : execs) {
      if (e) cudaGraphExecDestroy(e);
    }
    for (cudaGraph_t g : graphs) {
      if (g) cudaGraphDestroy(g);
    }
    if (stream) cudaStreamDestroy(stream);
  }
};

template <typename LaunchFn>
void TimeDecodeGraph(const char* op_name, int32_t tile, const char* cache_mode,
                     int sets, size_t expected_nodes, LaunchFn launch_fn) {
  ScopedTimingGraph tg;
  ASSERT_EQ(cudaStreamCreate(&tg.stream), cudaSuccess);
  tg.graphs.resize(sets, nullptr);
  tg.execs.resize(sets, nullptr);
  for (int s = 0; s < sets; ++s) {
    ASSERT_EQ(cudaStreamBeginCapture(tg.stream, cudaStreamCaptureModeGlobal),
              cudaSuccess);
    ASSERT_EQ(launch_fn(s, tg.stream), cudaSuccess);
    ASSERT_EQ(cudaStreamEndCapture(tg.stream, &tg.graphs[s]), cudaSuccess);
    size_t n = 0;
    ASSERT_EQ(cudaGraphGetNodes(tg.graphs[s], nullptr, &n), cudaSuccess);
    ASSERT_EQ(n, expected_nodes) << op_name;
    ASSERT_EQ(cudaGraphInstantiate(&tg.execs[s], tg.graphs[s], 0), cudaSuccess);
  }
  const int warmup = std::max(10, sets * 2);
  for (int i = 0; i < warmup; ++i) {
    ASSERT_EQ(cudaGraphLaunch(tg.execs[i % sets], tg.stream), cudaSuccess);
  }
  ASSERT_EQ(cudaStreamSynchronize(tg.stream), cudaSuccess);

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
  for (int i = 0; i < kIters; ++i) {
    ASSERT_EQ(cudaEventRecord(start.event, tg.stream), cudaSuccess);
    ASSERT_EQ(cudaGraphLaunch(tg.execs[i % sets], tg.stream), cudaSuccess);
    ASSERT_EQ(cudaEventRecord(stop.event, tg.stream), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(tg.stream), cudaSuccess);
    float ms = 0.0f;
    ASSERT_EQ(cudaEventElapsedTime(&ms, start.event, stop.event), cudaSuccess);
    us[i] = ms * 1000.0;
  }
  std::sort(us.begin(), us.end());
  std::printf(
      "[TIMING] lut_moe op=%s tile=%d cache=%s act=bf16 "
      "shape=1x10x512x3072x1024 median_us=%.3f p90_us=%.3f n=%d\n",
      op_name, tile, cache_mode, (us[kIters / 2 - 1] + us[kIters / 2]) * 0.5,
      us[9 * kIters / 10 - 1], kIters);
  std::fflush(stdout);
}

TEST_F(LutMoeTest, CapturedDecodeTiming) {
  const char* env = std::getenv("LUT_MOE_TIMING");
  if (env == nullptr || std::strcmp(env, "1") != 0) {
    GTEST_SKIP() << "Set LUT_MOE_TIMING=1";
  }
  ASSERT_EQ(LiteRtNvidiaLutMoePreload(), cudaSuccess);

  // Single-row routed decode geometry: 10 active 4-bit block-32 experts out of
  // 512, [3072 -> 1024 -> 3072], BF16 activations/output. Rotate across 8
  // disjoint 10-expert sets (80 slots, ~255 MiB total) to exceed GPU L2 on
  // cold runs while also reporting L2-warm timings on set 0.
  const LiteRtNvidiaLutMoeShape shape{
      /*rows=*/1,     /*top_k=*/10,     /*experts=*/512,
      /*model_dim=*/3072, /*hidden_dim=*/1024, kReluSquare,
      /*activation_limit=*/16.0f};
  constexpr int kBits = 4;
  constexpr int kBlock = 32;
  constexpr int kSets = 8;
  const int pool_slots = kSets * shape.top_k;
  const size_t codes =
      static_cast<size_t>(shape.model_dim) * shape.hidden_dim * kBits / 8;
  const size_t scales =
      static_cast<size_t>(shape.model_dim) * shape.hidden_dim / kBlock;
  const size_t stride = 2 * (codes + scales);
  const auto tables =
      MakeLutTables(LutCodeFormat::kE2m1, LutScaleFormat::kUe8m0);

  Buffer<uint8_t> pool(static_cast<size_t>(pool_slots) * stride);
  Buffer<uint16_t> x(shape.model_dim);
  Buffer<uint16_t> out(shape.model_dim);
  Buffer<int32_t> indices(shape.top_k);
  Buffer<float> weights(shape.top_k);
  Buffer<int32_t> hit_tables(static_cast<size_t>(kSets) * shape.experts);
  Buffer<int32_t> empty_table(shape.experts);
  Buffer<int32_t> combine_tables(2 * shape.experts);
  Buffer<const uint8_t*> base(2);
  Buffer<int32_t> slots(2);
  Buffer<uint8_t> workspace(LiteRtNvidiaLutMoeWorkspaceBytes(&shape));
  Buffer<float> hidden(shape.top_k * shape.hidden_dim);
  Buffer<float> partial(shape.top_k * shape.model_dim);
  ASSERT_FALSE(HasFailure());

  std::mt19937 rng(2026);
  std::vector<uint8_t> record(stride);
  for (size_t i = 0; i < 2 * codes; i += 4) {
    const uint32_t word = rng();
    std::memcpy(record.data() + i, &word, sizeof(word));
  }
  for (size_t i = 2 * codes; i < stride; ++i) {
    record[i] = 119 + rng() % 4;
  }
  ASSERT_EQ(cudaMemcpy(pool.data(), record.data(), stride,
                       cudaMemcpyHostToDevice),
            cudaSuccess);
  for (int slot = 1; slot < pool_slots; ++slot) {
    ASSERT_EQ(cudaMemcpy(pool.data() + static_cast<size_t>(slot) * stride,
                         pool.data(), stride, cudaMemcpyDeviceToDevice),
              cudaSuccess);
  }

  std::vector<uint16_t> x_bf16(shape.model_dim);
  for (uint16_t& v : x_bf16) {
    const float f = (static_cast<int>(rng() % 257) - 128) / 128.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    v = static_cast<uint16_t>(bits >> 16);
  }
  x.Upload(x_bf16);

  std::vector<int32_t> ids(shape.top_k);
  std::vector<float> routing(shape.top_k);
  for (int j = 0; j < shape.top_k; ++j) {
    ids[j] = j * 50 + 3;
    routing[j] = (1 + j) / 55.0f;
  }
  indices.Upload(ids);
  weights.Upload(routing);

  std::vector<int32_t> hit_host(static_cast<size_t>(kSets) * shape.experts, -1);
  for (int s = 0; s < kSets; ++s) {
    for (int j = 0; j < shape.top_k; ++j) {
      hit_host[static_cast<size_t>(s) * shape.experts + ids[j]] =
          s * shape.top_k + j;
    }
  }
  hit_tables.Upload(hit_host);
  const std::vector<int32_t> empty_host(shape.experts, -1);
  empty_table.Upload(empty_host);
  std::vector<int32_t> combine_host(2 * shape.experts, -1);
  std::copy_n(hit_host.begin(), shape.experts, combine_host.begin());
  combine_tables.Upload(combine_host);

  base.Upload({pool.data(), nullptr});
  slots.Upload({pool_slots, 0});
  const LiteRtNvidiaLutMoeSlotArena arena{
      base.data(),
      slots.data(),
      stride,
      /*up_codes=*/0,
      /*up_scales=*/2 * codes,
      /*down_codes=*/codes,
      /*down_scales=*/2 * codes + scales,
      /*up_tensor_scale=*/nullptr,
      /*down_tensor_scale=*/nullptr,
      kBits,
      kBlock};

  // Seed hidden and workspace partials with finite values before standalone
  // down_only and combine timing.
  {
    ScopedDecodeTileOverride tile8(8);
    ASSERT_EQ(LiteRtNvidiaLaunchLutMoeDirectProjectionForTest(
                  &shape, &arena, &tables, x.data(), kBf16, indices.data(),
                  weights.data(), hit_tables.data(), hidden.data(),
                  /*is_up=*/true, nullptr),
              cudaSuccess);
    ASSERT_EQ(LiteRtNvidiaLaunchLutMoePass(
                  &shape, &arena, &tables, x.data(), kBf16, indices.data(),
                  weights.data(), hit_tables.data(), workspace.data(), nullptr),
              cudaSuccess);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }

  ASSERT_NO_FATAL_FAILURE(TimeDecodeGraph(
      "combine", /*tile=*/0, "warm", /*sets=*/1, /*expected_nodes=*/1,
      [&](int /*s*/, cudaStream_t stream) {
        return LiteRtNvidiaLaunchLutMoeCombine(
            &shape, indices.data(), combine_tables.data(), /*num_tables=*/2,
            workspace.data(), out.data(), kBf16, stream);
      }));

  for (int32_t tile : {8, 16, 32}) {
    SCOPED_TRACE(::testing::Message() << "tile=" << tile);
    ScopedDecodeTileOverride guard(tile);
    const auto launch_up = [&](int s, cudaStream_t stream) {
      return LiteRtNvidiaLaunchLutMoeDirectProjectionForTest(
          &shape, &arena, &tables, x.data(), kBf16, indices.data(),
          weights.data(), hit_tables.data() + static_cast<size_t>(s) * shape.experts,
          hidden.data(), /*is_up=*/true, stream);
    };
    const auto launch_down = [&](int s, cudaStream_t stream) {
      return LiteRtNvidiaLaunchLutMoeDirectProjectionForTest(
          &shape, &arena, &tables, hidden.data(), kFloat, indices.data(),
          weights.data(), hit_tables.data() + static_cast<size_t>(s) * shape.experts,
          partial.data(), /*is_up=*/false, stream);
    };
    const auto launch_hit = [&](int s, cudaStream_t stream) {
      return LiteRtNvidiaLaunchLutMoePass(
          &shape, &arena, &tables, x.data(), kBf16, indices.data(),
          weights.data(), hit_tables.data() + static_cast<size_t>(s) * shape.experts,
          workspace.data(), stream);
    };
    const auto launch_empty = [&](int /*s*/, cudaStream_t stream) {
      return LiteRtNvidiaLaunchLutMoePass(
          &shape, &arena, &tables, x.data(), kBf16, indices.data(),
          weights.data(), empty_table.data(), workspace.data(), stream);
    };
    const auto launch_layer = [&](int s, cudaStream_t stream) {
      cudaError_t st = launch_hit(s, stream);
      if (st != cudaSuccess) return st;
      st = launch_empty(s, stream);
      if (st != cudaSuccess) return st;
      return LiteRtNvidiaLaunchLutMoeCombine(
          &shape, indices.data(), combine_tables.data(), /*num_tables=*/2,
          workspace.data(), out.data(), kBf16, stream);
    };

    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("up_only", tile, "cold", kSets, 1, launch_up));
    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("up_only", tile, "warm", 1, 1, launch_up));
    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("down_only", tile, "cold", kSets, 1, launch_down));
    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("down_only", tile, "warm", 1, 1, launch_down));
    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("full_hit_pass", tile, "cold", kSets, 2, launch_hit));
    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("full_hit_pass", tile, "warm", 1, 2, launch_hit));
    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("empty_pass", tile, "warm", 1, 2, launch_empty));
    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("full_layer_0miss", tile, "cold", kSets, 5, launch_layer));
    ASSERT_NO_FATAL_FAILURE(
        TimeDecodeGraph("full_layer_0miss", tile, "warm", 1, 5, launch_layer));
  }
}

}  // namespace
}  // namespace litert::nvidia::lut
