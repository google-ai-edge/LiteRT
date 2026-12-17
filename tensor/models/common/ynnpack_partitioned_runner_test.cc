/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/ynnpack_partitioned_runner.h"

#include <cstddef>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/backends/ynnpack/arithmetic.h"
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/models/common/ynnpack_runtime_backend.h"
#include "tensor/tensor.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor::models::common::ynnpack_internal {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatEq;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pointwise;
using YnnTensor = Tensor<YnnpackMixinTag>;

TEST(ChooseChunkSplitsTest, PrefersSplitsWithFewCrossingTensors) {
  // 8 operations: the cheapest split near the middle is before operation 3.
  const std::vector<size_t> crossing = {0, 1, 3, 1, 4, 4, 2, 5, 0};
  EXPECT_THAT(ChooseChunkSplits(crossing, 2), IsOkAndHolds(ElementsAre(3)));
}

TEST(ChooseChunkSplitsTest, ReturnsNoSplitForOneChunk) {
  const std::vector<size_t> crossing = {0, 1, 1, 0};
  EXPECT_THAT(ChooseChunkSplits(crossing, 1), IsOkAndHolds(IsEmpty()));
}

TEST(ChooseChunkSplitsTest, NeverReturnsMoreSplitsThanOperations) {
  const std::vector<size_t> crossing = {0, 1, 0};
  EXPECT_THAT(ChooseChunkSplits(crossing, 8), IsOkAndHolds(ElementsAre(1)));
}

// Builds `((h + w) * w + x)` chains, which exercise tensors read across
// several chunks (`x`) and graph outputs produced by an early chunk (`mid`).
struct ChainGraph {
  YnnTensor x;
  YnnTensor mid;
  YnnTensor out;
};

ChainGraph BuildChain(int length) {
  ChainGraph graph;
  graph.x = YnnTensor({.name = "x", .type = Type::kFP32, .shape = {1, 4}});
  YnnTensor h = graph.x;
  for (int i = 0; i < length; ++i) {
    YnnTensor w({.type = Type::kFP32,
                 .shape = {1, 4},
                 .buffer = std::vector<float>{0.5f + i, 1.f, -1.f, 2.f}});
    h = Add(Mul(Add(h, w), w), graph.x);
    if (i == length / 3) graph.mid = h;
  }
  graph.out = h;
  return graph;
}

// Runs a 12-link chain split into `num_chunks` and returns `mid` then `out`.
void RunChain(int num_chunks, size_t& chunks_used, std::vector<float>& result) {
  ChainGraph graph = BuildChain(/*length=*/12);
  ASSERT_OK_AND_ASSIGN(
      PartitionedYnnpackRunner runner,
      PartitionedYnnpackRunner::Create({graph.mid, graph.out}, num_chunks));
  chunks_used = runner.num_chunks();
  ASSERT_OK(runner.PrepareRuntimes(/*threadpool=*/nullptr));
  const std::vector<float> x = {0.25f, -0.5f, 1.f, 0.125f};
  ASSERT_OK(runner.SetInput(graph.x, absl::MakeConstSpan(x)));
  ASSERT_OK(runner.Run());
  ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> mid,
                       runner.ReadOutputAs<float>(graph.mid));
  ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> out,
                       runner.ReadOutputAs<float>(graph.out));
  result.assign(mid.begin(), mid.end());
  result.insert(result.end(), out.begin(), out.end());
}

TEST(PartitionedYnnpackRunnerTest, MatchesSingleRuntime) {
  size_t single_chunks = 0;
  std::vector<float> expected;
  ASSERT_NO_FATAL_FAILURE(RunChain(1, single_chunks, expected));
  EXPECT_EQ(single_chunks, 1);
  for (int num_chunks : {2, 3, 7}) {
    size_t chunks_used = 0;
    std::vector<float> actual;
    ASSERT_NO_FATAL_FAILURE(RunChain(num_chunks, chunks_used, actual));
    EXPECT_EQ(chunks_used, num_chunks);
    EXPECT_THAT(actual, Pointwise(FloatEq(), expected))
        << "num_chunks=" << num_chunks;
  }
}

TEST(PartitionedYnnpackRunnerTest, RunsRepeatedlyWithNewInputs) {
  ChainGraph graph = BuildChain(/*length=*/6);
  ASSERT_OK_AND_ASSIGN(
      PartitionedYnnpackRunner runner,
      PartitionedYnnpackRunner::Create({graph.mid, graph.out}, 3));
  ASSERT_OK(runner.PrepareRuntimes(/*threadpool=*/nullptr));
  std::vector<float> first;
  for (float scale : {1.f, 2.f}) {
    const std::vector<float> x = {scale, -scale, 0.f, 1.f};
    ASSERT_OK(runner.SetInput(graph.x, absl::MakeConstSpan(x)));
    ASSERT_OK(runner.Run());
    ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> out,
                         runner.ReadOutputAs<float>(graph.out));
    if (first.empty()) {
      first.assign(out.begin(), out.end());
    } else {
      EXPECT_THAT(std::vector<float>(out.begin(), out.end()),
                  Not(ElementsAreArray(first)));
    }
  }
}

TEST(PartitionedYnnpackRunnerTest,
     ReshapeInputPropagatesBoundaryGrowthAndShrinkAcrossChunks) {
  ChainGraph ref_graph = BuildChain(/*length=*/12);
  ASSERT_OK_AND_ASSIGN(
      PartitionedYnnpackRunner ref_runner,
      PartitionedYnnpackRunner::Create({ref_graph.mid, ref_graph.out}, 1));
  ASSERT_OK(ref_runner.PrepareRuntimes(/*threadpool=*/nullptr));

  ChainGraph part_graph = BuildChain(/*length=*/12);
  ASSERT_OK_AND_ASSIGN(
      PartitionedYnnpackRunner part_runner,
      PartitionedYnnpackRunner::Create({part_graph.mid, part_graph.out}, 3));
  ASSERT_EQ(part_runner.num_chunks(), 3u);
  ASSERT_OK(part_runner.PrepareRuntimes(/*threadpool=*/nullptr));

  // Grow from 1 -> 4 rows, then shrink 4 -> 2 -> 1 rows across consecutive
  // runs, exercising cross-chunk shape propagation and shrinking boundary
  // buffers whose underlying `OwningCpuBuffer` retains the larger capacity.
  for (int rows : {1, 4, 2, 1}) {
    const size_t n = static_cast<size_t>(rows) * 4;
    std::vector<float> x(n);
    for (size_t i = 0; i < n; ++i) {
      x[i] = 0.125f * static_cast<float>(static_cast<int>(i % 9) - 4);
    }
    const std::vector<int> shape = {rows, 4};
    ASSERT_OK(ref_runner.ReshapeInput(ref_graph.x, shape));
    ASSERT_OK(ref_runner.SetInput(ref_graph.x, absl::MakeConstSpan(x)));
    ASSERT_OK(ref_runner.Run());
    ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> ref_mid,
                         ref_runner.ReadOutputAs<float>(ref_graph.mid));
    ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> ref_out,
                         ref_runner.ReadOutputAs<float>(ref_graph.out));

    ASSERT_OK(part_runner.ReshapeInput(part_graph.x, shape));
    ASSERT_OK(part_runner.SetInput(part_graph.x, absl::MakeConstSpan(x)));
    ASSERT_OK(part_runner.Run());
    ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> part_mid,
                         part_runner.ReadOutputAs<float>(part_graph.mid));
    ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> part_out,
                         part_runner.ReadOutputAs<float>(part_graph.out));

    ASSERT_GE(ref_mid.size(), n);
    ASSERT_GE(part_mid.size(), n);
    ASSERT_GE(ref_out.size(), n);
    ASSERT_GE(part_out.size(), n);
    EXPECT_THAT(absl::MakeConstSpan(part_mid.data(), n),
                Pointwise(FloatEq(), absl::MakeConstSpan(ref_mid.data(), n)))
        << "mid mismatch at rows=" << rows;
    EXPECT_THAT(absl::MakeConstSpan(part_out.data(), n),
                Pointwise(FloatEq(), absl::MakeConstSpan(ref_out.data(), n)))
        << "out mismatch at rows=" << rows;
  }
}

TEST(PartitionedYnnpackRunnerTest, ParallelOptimizeOnSlinkyPoolMatchesSingle) {
  size_t single_chunks = 0;
  std::vector<float> expected;
  ASSERT_NO_FATAL_FAILURE(RunChain(1, single_chunks, expected));

  SharedYnnpackState state(/*num_threads=*/4);
  ASSERT_OK(state.EnsureInitialized());
  ChainGraph graph = BuildChain(/*length=*/12);
  ASSERT_OK_AND_ASSIGN(
      PartitionedYnnpackRunner runner,
      PartitionedYnnpackRunner::Create({graph.mid, graph.out}, 4));
  EXPECT_GT(runner.num_values(), runner.max_chunk_values());
  SharedYnnpackState::ScopedCompilePool compile_pool =
      state.CreateCompilePool();
  ASSERT_OK(runner.PrepareRuntimes(state.threadpool(), compile_pool.get()));
  const std::vector<float> x = {0.25f, -0.5f, 1.f, 0.125f};
  ASSERT_OK(runner.SetInput(graph.x, absl::MakeConstSpan(x)));
  ASSERT_OK(runner.Run());
  ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> mid,
                       runner.ReadOutputAs<float>(graph.mid));
  ASSERT_OK_AND_ASSIGN(const LockedBufferSpan<const float> out,
                       runner.ReadOutputAs<float>(graph.out));
  std::vector<float> actual(mid.begin(), mid.end());
  actual.insert(actual.end(), out.begin(), out.end());
  EXPECT_THAT(actual, Pointwise(FloatEq(), expected));
}

}  // namespace
}  // namespace litert::tensor::models::common::ynnpack_internal
