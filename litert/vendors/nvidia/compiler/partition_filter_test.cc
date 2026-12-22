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

#include "litert/vendors/nvidia/compiler/partition_filter.h"

#include <cstdint>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

LiteRtOpT& AddBatchMatmul(Graph& graph, std::vector<int32_t> lhs_dims,
                          std::vector<int32_t> rhs_dims,
                          std::vector<int32_t> out_dims, bool adj_x = false,
                          bool adj_y = false) {
  auto& lhs = graph.Input("lhs", kF32, std::move(lhs_dims));
  auto& rhs = graph.Input("rhs", kF32, std::move(rhs_dims));
  auto& out = graph.Tensor("out", kF32, std::move(out_dims));
  auto& op = graph.Op(kLiteRtOpCodeTflBatchMatmul, {&lhs, &rhs}, {&out});
  tflite::BatchMatMulOptionsT options;
  options.adj_x = adj_x;
  options.adj_y = adj_y;
  tflite::BuiltinOptionsUnion holder;
  holder.Set(std::move(options));
  litert::internal::SetTflOptions(op, std::move(holder));
  return op;
}

LiteRtOpT& AddFullyConnected(Graph& graph, std::vector<int32_t> in_dims,
                             std::vector<int32_t> w_dims,
                             std::vector<int32_t> out_dims) {
  auto& x = graph.Input("x", kF32, std::move(in_dims));
  auto& w = graph.Input("w", kF32, std::move(w_dims));
  auto& out = graph.Tensor("out", kF32, std::move(out_dims));
  return graph.Op(kLiteRtOpCodeTflFullyConnected, {&x, &w}, {&out});
}

LiteRtOpT& AddConv2d(Graph& graph, std::vector<int32_t> in_dims,
                     std::vector<int32_t> filter_dims,
                     std::vector<int32_t> out_dims) {
  auto& x = graph.Input("x", kF32, std::move(in_dims));
  auto& w = graph.Input("w", kF32, std::move(filter_dims));
  auto& out = graph.Tensor("out", kF32, std::move(out_dims));
  return graph.Op(kLiteRtOpCodeTflConv2d, {&x, &w}, {&out});
}

TEST(PartitionFilterTest, TinyBatchMatmulDoesNotExemptIsland) {
  Graph graph;
  // [1, 4, 16] x [1, 16, 8] -> [1, 4, 8]: 32 * 16 = 512 multiply-adds.
  auto& bmm = AddBatchMatmul(graph, {1, 4, 16}, {1, 16, 8}, {1, 4, 8});
  const auto macs = DenseOpMultiplyAdds(View(bmm));
  ASSERT_TRUE(macs.has_value());
  EXPECT_EQ(*macs, 512u);

  const IslandDenseCost cost =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&bmm});
  EXPECT_TRUE(cost.has_dense_op);
  EXPECT_FALSE(cost.has_unknown_cost);
  EXPECT_EQ(cost.known_multiply_adds, 512u);
  EXPECT_FALSE(cost.ExemptsIsland(kDefaultMinDenseMultiplyAdds));
}

TEST(PartitionFilterTest, BatchMatmulWithAdjXUsesSecondToLastLhsDim) {
  Graph graph;
  // adj_x=true: LHS [1, 32, 4]^T x [1, 32, 8] -> [1, 4, 8]; contracted = 32.
  auto& bmm =
      AddBatchMatmul(graph, {1, 32, 4}, {1, 32, 8}, {1, 4, 8}, /*adj_x=*/true);
  const auto macs = DenseOpMultiplyAdds(View(bmm));
  ASSERT_TRUE(macs.has_value());
  EXPECT_EQ(*macs, 32u * 32u);
}

TEST(PartitionFilterTest, LargeFullyConnectedExemptsIsland) {
  Graph graph;
  // [1, 1, 256] x [512, 256]^T -> [1, 1, 512]: 512 * 256 = 131072.
  auto& fc = AddFullyConnected(graph, {1, 1, 256}, {512, 256}, {1, 1, 512});
  const auto macs = DenseOpMultiplyAdds(View(fc));
  ASSERT_TRUE(macs.has_value());
  EXPECT_EQ(*macs, 131072u);

  const IslandDenseCost cost =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&fc});
  EXPECT_TRUE(cost.has_dense_op);
  EXPECT_FALSE(cost.has_unknown_cost);
  EXPECT_TRUE(cost.ExemptsIsland(kDefaultMinDenseMultiplyAdds));
}

TEST(PartitionFilterTest, Conv2dCostUsesOutputAndFilterElementsPerChannel) {
  Graph graph;
  // Output [1, 8, 8, 16] (1024 elems), filter [16, 3, 3, 8] (72 per channel).
  auto& conv = AddConv2d(graph, {1, 8, 8, 8}, {16, 3, 3, 8}, {1, 8, 8, 16});
  const auto macs = DenseOpMultiplyAdds(View(conv));
  ASSERT_TRUE(macs.has_value());
  EXPECT_EQ(*macs, 1024u * 72u);

  const IslandDenseCost cost =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&conv});
  EXPECT_TRUE(cost.ExemptsIsland(kDefaultMinDenseMultiplyAdds));
}

TEST(PartitionFilterTest, UnknownShapeExemptsIsland) {
  Graph graph;
  auto& fc = AddFullyConnected(graph, {1, -1, 16}, {8, 16}, {1, -1, 8});
  EXPECT_FALSE(DenseOpMultiplyAdds(View(fc)).has_value());

  const IslandDenseCost cost =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&fc});
  EXPECT_TRUE(cost.has_dense_op);
  EXPECT_TRUE(cost.has_unknown_cost);
  EXPECT_TRUE(cost.ExemptsIsland(kDefaultMinDenseMultiplyAdds));
}

TEST(PartitionFilterTest, BoundaryAtThreshold) {
  Graph graph;
  // 256 * 256 = 65536 (exactly at default threshold).
  auto& at_threshold =
      AddFullyConnected(graph, {1, 1, 256}, {256, 256}, {1, 1, 256});
  const IslandDenseCost exact =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&at_threshold});
  EXPECT_EQ(exact.known_multiply_adds, kDefaultMinDenseMultiplyAdds);
  EXPECT_TRUE(exact.ExemptsIsland(kDefaultMinDenseMultiplyAdds));
  EXPECT_FALSE(exact.ExemptsIsland(kDefaultMinDenseMultiplyAdds + 1));

  // Two ops that each fall below the threshold but together meet it.
  auto& half_a = AddFullyConnected(graph, {1, 1, 128}, {256, 128}, {1, 1, 256});
  auto& half_b = AddFullyConnected(graph, {1, 1, 128}, {256, 128}, {1, 1, 256});
  const IslandDenseCost one =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&half_a});
  EXPECT_EQ(one.known_multiply_adds, 32768u);
  EXPECT_FALSE(one.ExemptsIsland(kDefaultMinDenseMultiplyAdds));
  const IslandDenseCost both =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&half_a, &half_b});
  EXPECT_EQ(both.known_multiply_adds, 65536u);
  EXPECT_TRUE(both.ExemptsIsland(kDefaultMinDenseMultiplyAdds));
}

TEST(PartitionFilterTest, SwitchZeroRestoresLegacyRule) {
  Graph graph;
  // Single tiny 1-element matmul (cost 1).
  auto& tiny = AddBatchMatmul(graph, {1, 1, 1}, {1, 1, 1}, {1, 1, 1});
  const IslandDenseCost tiny_cost =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&tiny});
  EXPECT_EQ(tiny_cost.known_multiply_adds, 1u);
  EXPECT_FALSE(tiny_cost.ExemptsIsland(kDefaultMinDenseMultiplyAdds));
  EXPECT_TRUE(tiny_cost.ExemptsIsland(/*min_multiply_adds=*/0));

  // An island without any dense op is still not exempt even when threshold = 0.
  auto& x = graph.Input("non_dense_in", kF32, {4});
  auto& y = graph.Tensor("non_dense_out", kF32, {4});
  auto& add = graph.Op(kLiteRtOpCodeTflAdd, {&x, &x}, {&y});
  const IslandDenseCost non_dense =
      ComputeIslandDenseCost(LrtGetCompilerContext(), {&add});
  EXPECT_FALSE(non_dense.has_dense_op);
  EXPECT_FALSE(non_dense.ExemptsIsland(/*min_multiply_adds=*/0));
}

}  // namespace
}  // namespace litert::nvidia
