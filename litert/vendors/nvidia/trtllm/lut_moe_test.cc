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
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include "cuda_runtime_api.h"
#include "litert/vendors/nvidia/trtllm/lut_linear.h"
#include "litert/vendors/nvidia/trtllm/lut_linear_formats.h"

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

LiteRtNvidiaLutMoeShape Small(int rows) {
  return {rows, /*top_k=*/4, /*experts=*/20, /*model_dim=*/64,
          /*hidden_dim=*/128, kReluSquare, /*activation_limit=*/16.0f};
}

// Keep both layouts on the device. Only routed experts need initialization,
// so a full-sized geometry requires just one host record at a time.
class DeviceMoe {
 public:
  DeviceMoe(const LiteRtNvidiaLutMoeShape& s, int block)
      : shape(s),
        codes(static_cast<size_t>(s.model_dim) * s.hidden_dim / 2),
        scales(2 * codes / block),
        stride(2 * (codes + scales)),
        tables(MakeLutTables(LutCodeFormat::kE2m1,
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
        const uint32_t word = rng();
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
                        stride, up.data(), down.data(), 4, block};
    // For block 32, check that absent tensor scales are equivalent to ones.
    arena = {base.data(), slots.data(), stride, 0, 2 * codes, codes,
             2 * codes + scales, block == 16 ? up.data() : nullptr,
             block == 16 ? down.data() : nullptr, 4, block};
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

}  // namespace
}  // namespace litert::nvidia::lut
