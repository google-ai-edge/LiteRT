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

#include "litert/vendors/nvidia/compiler/element_scatter.h"

#include <cstdint>
#include <cstring>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/compiler/region_source.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using quant_test::Graph;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kF16 = kLiteRtElementTypeFloat16;
constexpr auto kI8 = kLiteRtElementTypeInt8;
constexpr auto kI32 = kLiteRtElementTypeInt32;
constexpr auto kI64 = kLiteRtElementTypeInt64;
constexpr auto kBool = kLiteRtElementTypeBool;

litert::compiler::Op View(LiteRtOpT& op) {
  return litert::compiler::Op(LrtGetCompilerContext(), &op);
}

litert::compiler::Subgraph View(LiteRtSubgraphT& subgraph) {
  return litert::compiler::Subgraph(LrtGetCompilerContext(), &subgraph);
}

// Adds an assign update computation `(old, new) -> new` (no operators) to
// `model` and returns its subgraph index.
int32_t AddAssignBody(LiteRtModelT& model) {
  const int32_t index = static_cast<int32_t>(model.NumSubgraphs());
  auto& body = model.EmplaceSubgraph();
  auto& old_val = body.EmplaceTensor();
  old_val.SetName("old");
  old_val.SetType(MakeRankedTensorType(kI32, {}));
  auto& new_val = body.EmplaceTensor();
  new_val.SetName("new");
  new_val.SetType(MakeRankedTensorType(kI32, {}));
  body.Inputs().push_back(&old_val);
  body.Inputs().push_back(&new_val);
  body.Outputs().push_back(&new_val);
  return index;
}

// Adds a body that returns its first input `(old, new) -> old`.
int32_t AddKeepOldBody(LiteRtModelT& model) {
  const int32_t index = static_cast<int32_t>(model.NumSubgraphs());
  auto& body = model.EmplaceSubgraph();
  auto& old_val = body.EmplaceTensor();
  old_val.SetName("old");
  old_val.SetType(MakeRankedTensorType(kI32, {}));
  auto& new_val = body.EmplaceTensor();
  new_val.SetName("new");
  new_val.SetType(MakeRankedTensorType(kI32, {}));
  body.Inputs().push_back(&old_val);
  body.Inputs().push_back(&new_val);
  body.Outputs().push_back(&old_val);
  return index;
}

// Adds a body with one operator: `(old, new) -> old + new`.
int32_t AddSumBody(LiteRtModelT& model) {
  const int32_t index = static_cast<int32_t>(model.NumSubgraphs());
  auto& body = model.EmplaceSubgraph();
  auto& old_val = body.EmplaceTensor();
  old_val.SetName("old");
  old_val.SetType(MakeRankedTensorType(kI32, {}));
  auto& new_val = body.EmplaceTensor();
  new_val.SetName("new");
  new_val.SetType(MakeRankedTensorType(kI32, {}));
  auto& out = body.EmplaceTensor();
  out.SetName("sum");
  out.SetType(MakeRankedTensorType(kI32, {}));
  auto& op = body.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);
  litert::internal::AttachInput(&old_val, op);
  litert::internal::AttachInput(&new_val, op);
  litert::internal::AttachOutput(&out, op);
  body.Inputs().push_back(&old_val);
  body.Inputs().push_back(&new_val);
  body.Outputs().push_back(&out);
  return index;
}

void SetScatterBody(LiteRtOpT& op, int32_t subgraph_index) {
  tflite::StablehloScatterOptionsT options;
  options.update_computation_subgraph_index = subgraph_index;
  tflite::BuiltinOptions2Union holder;
  holder.Set(std::move(options));
  litert::internal::SetTflOptions2(op, std::move(holder));
}

// A small model with one entry subgraph and backing storage for constants.
class ScatterModel {
 public:
  ScatterModel() : entry_(model_.EmplaceSubgraph()) {}

  LiteRtTensorT& Tensor(const char* name, LiteRtElementType type,
                        std::vector<int32_t> dims) {
    auto& tensor = entry_.EmplaceTensor();
    tensor.SetName(name);
    tensor.SetType(MakeRankedTensorType(type, std::move(dims)));
    return tensor;
  }

  LiteRtTensorT& Input(const char* name, LiteRtElementType type,
                       std::vector<int32_t> dims) {
    auto& tensor = Tensor(name, type, std::move(dims));
    entry_.Inputs().push_back(&tensor);
    return tensor;
  }

  template <typename T>
  LiteRtTensorT& Constant(const char* name, LiteRtElementType type,
                          std::vector<int32_t> dims,
                          const std::vector<T>& values) {
    bytes_.emplace_back(values.size() * sizeof(T));
    if (!values.empty()) {
      std::memcpy(bytes_.back().data(), values.data(), bytes_.back().size());
    }
    auto& tensor = Tensor(name, type, std::move(dims));
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(bytes_.back().data(), bytes_.back().size()));
    return tensor;
  }

  LiteRtOpT& Scatter(LiteRtTensorT& operand, LiteRtTensorT& indices,
                     LiteRtTensorT& update, LiteRtTensorT& out,
                     int32_t body_index = -1) {
    auto& op = entry_.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloScatter);
    litert::internal::AttachInput(&operand, op);
    litert::internal::AttachInput(&indices, op);
    litert::internal::AttachInput(&update, op);
    litert::internal::AttachOutput(&out, op);
    if (body_index >= 0) {
      SetScatterBody(op, body_index);
    }
    return op;
  }

  LiteRtModelT& model() { return model_; }
  LiteRtSubgraphT& entry() { return entry_; }

 private:
  LiteRtModelT model_;
  LiteRtSubgraphT& entry_;
  std::deque<std::vector<uint8_t>> bytes_;
};

std::string ScatterToken(LiteRtOpT& op,
                         const std::optional<litert::compiler::Subgraph>& body,
                         uint64_t max_bytes = kDefaultMaxStaticBroadcastBytes) {
  const ElementScatterMatch match =
      MatchElementScatter(View(op), body, max_bytes);
  if (match.scatter.has_value()) {
    EXPECT_EQ(match.reject_reason, nullptr);
    return "";
  }
  return match.reject_reason == nullptr ? "(no token)" : match.reject_reason;
}

// ---------------------------------------------------------------------------
// Element scatter and region source.
// ---------------------------------------------------------------------------

TEST(ElementScatterTest, TakesAllZeroAndSingleAxisIndices) {
  ScatterModel m;
  const int32_t body_idx = AddAssignBody(m.model());
  auto& base =
      m.Constant<int32_t>("base", kI32, {1, 1, 1, 7}, {0, 0, 0, 0, 0, 0, 0});
  auto& idx0 = m.Constant<int32_t>("idx0", kI32, {4}, {0, 0, 0, 0});
  auto& upd0 = m.Constant<int32_t>("upd0", kI32, {}, {11});
  auto& mid = m.Tensor("mid", kI32, {1, 1, 1, 7});
  auto& op0 = m.Scatter(base, idx0, upd0, mid, body_idx);

  auto& idx1 = m.Constant<int32_t>("idx1", kI32, {1, 4}, {0, 0, 0, 3});
  auto& upd1 = m.Constant<int32_t>("upd1", kI32, {1, 1, 1, 1}, {22});
  auto& out = m.Tensor("out", kI32, {1, 1, 1, 7});
  auto& op1 = m.Scatter(mid, idx1, upd1, out, body_idx);

  const ScopedRegionSource regions(&m.model());
  const auto body0 = RegionBody(View(op0));
  ASSERT_TRUE(body0.has_value());
  const ElementScatterMatch m0 = MatchElementScatter(View(op0), body0);
  ASSERT_TRUE(m0.scatter.has_value());
  EXPECT_EQ(m0.reject_reason, nullptr);
  EXPECT_EQ(m0.scatter->rank, 4u);
  EXPECT_EQ(m0.scatter->offset, 0u);
  EXPECT_EQ(m0.scatter->elements, 7u);

  const auto body1 = RegionBody(View(op1));
  ASSERT_TRUE(body1.has_value());
  const ElementScatterMatch m1 = MatchElementScatter(View(op1), body1);
  ASSERT_TRUE(m1.scatter.has_value());
  EXPECT_EQ(m1.reject_reason, nullptr);
  EXPECT_EQ(m1.scatter->position[3], 3);
  EXPECT_EQ(m1.scatter->offset, 3u);
  EXPECT_EQ(m1.scatter->elements, 7u);
}

TEST(ElementScatterTest, TakesAScatterReadByTwoScatters) {
  ScatterModel m;
  const int32_t body_idx = AddAssignBody(m.model());
  auto& base =
      m.Constant<int32_t>("base", kI32, {1, 1, 1, 7}, {0, 0, 0, 0, 0, 0, 0});
  auto& idx0 = m.Constant<int32_t>("idx0", kI32, {4}, {0, 0, 0, 0});
  auto& upd0 = m.Constant<int32_t>("upd0", kI32, {}, {1});
  auto& shared = m.Tensor("shared", kI32, {1, 1, 1, 7});
  auto& root = m.Scatter(base, idx0, upd0, shared, body_idx);

  auto& idx_a = m.Constant<int32_t>("idx_a", kI32, {4}, {0, 0, 0, 2});
  auto& upd_a = m.Constant<int32_t>("upd_a", kI32, {}, {10});
  auto& out_a = m.Tensor("out_a", kI32, {1, 1, 1, 7});
  auto& branch_a = m.Scatter(shared, idx_a, upd_a, out_a, body_idx);

  auto& idx_b = m.Constant<int32_t>("idx_b", kI32, {4}, {0, 0, 0, 5});
  auto& upd_b = m.Constant<int32_t>("upd_b", kI32, {}, {20});
  auto& out_b = m.Tensor("out_b", kI32, {1, 1, 1, 7});
  auto& branch_b = m.Scatter(shared, idx_b, upd_b, out_b, body_idx);

  const ScopedRegionSource regions(&m.model());
  EXPECT_EQ(ScatterToken(root, RegionBody(View(root))), "");
  EXPECT_EQ(ScatterToken(branch_a, RegionBody(View(branch_a))), "");
  EXPECT_EQ(ScatterToken(branch_b, RegionBody(View(branch_b))), "");
}

TEST(ElementScatterTest, TakesNonZeroIndexThatFitsOnlyOneNonUnitAxis) {
  // Shape [2, 5]: index 3 fits only axis 1 (3 < 5, 3 >= 2).
  ScatterModel m;
  const int32_t body_idx = AddAssignBody(m.model());
  auto& operand = m.Input("operand", kI32, {2, 5});
  auto& idx = m.Constant<int32_t>("idx", kI32, {2}, {0, 3});
  auto& upd = m.Input("upd", kI32, {});
  auto& out = m.Tensor("out", kI32, {2, 5});
  auto& op = m.Scatter(operand, idx, upd, out, body_idx);
  const auto match =
      MatchElementScatter(View(op), View(m.model().Subgraph(body_idx)));
  ASSERT_TRUE(match.scatter.has_value());
  EXPECT_EQ(match.scatter->position[0], 0);
  EXPECT_EQ(match.scatter->position[1], 3);
  EXPECT_EQ(match.scatter->offset, 3u);
  EXPECT_EQ(match.scatter->elements, 10u);
}

TEST(ElementScatterTest, DeclinesWithoutRegionSource) {
  ScatterModel m;
  const int32_t body_idx = AddAssignBody(m.model());
  auto& operand = m.Input("operand", kI32, {1, 1, 1, 7});
  auto& idx = m.Constant<int32_t>("idx", kI32, {4}, {0, 0, 0, 0});
  auto& upd = m.Input("upd", kI32, {});
  auto& out = m.Tensor("out", kI32, {1, 1, 1, 7});
  auto& op = m.Scatter(operand, idx, upd, out, body_idx);
  // No ScopedRegionSource published: RegionBody returns nullopt.
  EXPECT_FALSE(RegionBody(View(op)).has_value());
  EXPECT_EQ(ScatterToken(op, RegionBody(View(op))),
            kElementScatterNoRegionSource);
}

TEST(ElementScatterTest, DeclinesBodyThatKeepsOldOrHasAnOperator) {
  ScatterModel m;
  const int32_t keep_old = AddKeepOldBody(m.model());
  const int32_t sum_body = AddSumBody(m.model());
  auto& operand = m.Input("operand", kI32, {1, 1, 1, 7});
  auto& idx = m.Constant<int32_t>("idx", kI32, {4}, {0, 0, 0, 0});
  auto& upd = m.Input("upd", kI32, {});
  auto& out_a = m.Tensor("out_a", kI32, {1, 1, 1, 7});
  auto& out_b = m.Tensor("out_b", kI32, {1, 1, 1, 7});
  auto& op_keep = m.Scatter(operand, idx, upd, out_a, keep_old);
  auto& op_sum = m.Scatter(operand, idx, upd, out_b, sum_body);
  const ScopedRegionSource regions(&m.model());
  EXPECT_EQ(ScatterToken(op_keep, RegionBody(View(op_keep))),
            kElementScatterBodyNotAssign);
  EXPECT_EQ(ScatterToken(op_sum, RegionBody(View(op_sum))),
            kElementScatterBodyNotAssign);
}

TEST(ElementScatterTest, DeclinesNonConstantIndices) {
  ScatterModel m;
  const int32_t body_idx = AddAssignBody(m.model());
  auto& operand = m.Input("operand", kI32, {1, 1, 1, 7});
  auto& idx = m.Input("idx", kI32, {4});
  auto& upd = m.Input("upd", kI32, {});
  auto& out = m.Tensor("out", kI32, {1, 1, 1, 7});
  auto& op = m.Scatter(operand, idx, upd, out, body_idx);
  const ScopedRegionSource regions(&m.model());
  EXPECT_EQ(ScatterToken(op, RegionBody(View(op))),
            kElementScatterIndicesNotConstant);
}

TEST(ElementScatterTest, DeclinesAmbiguousIndices) {
  ScatterModel m;
  const int32_t body_idx = AddAssignBody(m.model());
  auto& operand = m.Input("operand", kI32, {3, 5});
  auto& upd = m.Input("upd", kI32, {});
  // One non-zero index that fits both axes (1 < 3 and 1 < 5).
  auto& idx_fits_two = m.Constant<int32_t>("idx_fits_two", kI32, {2}, {0, 1});
  auto& out_a = m.Tensor("out_a", kI32, {3, 5});
  auto& op_a = m.Scatter(operand, idx_fits_two, upd, out_a, body_idx);
  // Two non-zero indices.
  auto& idx_two = m.Constant<int32_t>("idx_two", kI32, {2}, {1, 4});
  auto& out_b = m.Tensor("out_b", kI32, {3, 5});
  auto& op_b = m.Scatter(operand, idx_two, upd, out_b, body_idx);
  const ScopedRegionSource regions(&m.model());
  EXPECT_EQ(ScatterToken(op_a, RegionBody(View(op_a))),
            kElementScatterIndexAmbiguous);
  EXPECT_EQ(ScatterToken(op_b, RegionBody(View(op_b))),
            kElementScatterIndexAmbiguous);
}

TEST(ElementScatterTest, DeclinesOutOfBoundsIndices) {
  ScatterModel m;
  const int32_t body_idx = AddAssignBody(m.model());
  auto& operand = m.Input("operand", kI32, {1, 1, 1, 7});
  auto& upd = m.Input("upd", kI32, {});
  auto& idx_neg = m.Constant<int32_t>("idx_neg", kI32, {4}, {0, 0, 0, -1});
  auto& out_a = m.Tensor("out_a", kI32, {1, 1, 1, 7});
  auto& op_a = m.Scatter(operand, idx_neg, upd, out_a, body_idx);
  auto& idx_hi = m.Constant<int32_t>("idx_hi", kI32, {4}, {0, 0, 0, 7});
  auto& out_b = m.Tensor("out_b", kI32, {1, 1, 1, 7});
  auto& op_b = m.Scatter(operand, idx_hi, upd, out_b, body_idx);
  const ScopedRegionSource regions(&m.model());
  EXPECT_EQ(ScatterToken(op_a, RegionBody(View(op_a))),
            kElementScatterIndexOutOfBounds);
  EXPECT_EQ(ScatterToken(op_b, RegionBody(View(op_b))),
            kElementScatterIndexOutOfBounds);
}

TEST(ElementScatterTest, DeclinesNonScalarUpdate) {
  ScatterModel m;
  const int32_t body_idx = AddAssignBody(m.model());
  auto& operand = m.Input("operand", kI32, {1, 1, 1, 7});
  auto& idx = m.Constant<int32_t>("idx", kI32, {4}, {0, 0, 0, 2});
  auto& upd = m.Input("upd", kI32, {2});
  auto& out = m.Tensor("out", kI32, {1, 1, 1, 7});
  auto& op = m.Scatter(operand, idx, upd, out, body_idx);
  const ScopedRegionSource regions(&m.model());
  EXPECT_EQ(ScatterToken(op, RegionBody(View(op))),
            kElementScatterUpdateNotScalar);
}

TEST(ElementScatterTest, DeclinesUnsupportedTypeOrShape) {
  // Float operand.
  {
    ScatterModel m;
    const int32_t body_idx = AddAssignBody(m.model());
    auto& operand = m.Input("operand", kF32, {1, 1, 1, 7});
    auto& idx = m.Constant<int32_t>("idx", kI32, {4}, {0, 0, 0, 0});
    auto& upd = m.Input("upd", kF32, {});
    auto& out = m.Tensor("out", kF32, {1, 1, 1, 7});
    auto& op = m.Scatter(operand, idx, upd, out, body_idx);
    const ScopedRegionSource regions(&m.model());
    EXPECT_EQ(ScatterToken(op, RegionBody(View(op))),
              kElementScatterTypeOrShape);
  }
  // Index count != operand rank.
  {
    ScatterModel m;
    const int32_t body_idx = AddAssignBody(m.model());
    auto& operand = m.Input("operand", kI32, {1, 1, 1, 7});
    auto& idx = m.Constant<int32_t>("idx", kI32, {3}, {0, 0, 0});
    auto& upd = m.Input("upd", kI32, {});
    auto& out = m.Tensor("out", kI32, {1, 1, 1, 7});
    auto& op = m.Scatter(operand, idx, upd, out, body_idx);
    const ScopedRegionSource regions(&m.model());
    EXPECT_EQ(ScatterToken(op, RegionBody(View(op))),
              kElementScatterTypeOrShape);
  }
  // Multi-index matrix [2, 2] for rank 4.
  {
    ScatterModel m;
    const int32_t body_idx = AddAssignBody(m.model());
    auto& operand = m.Input("operand", kI32, {1, 1, 1, 7});
    auto& idx = m.Constant<int32_t>("idx", kI32, {2, 2}, {0, 0, 0, 0});
    auto& upd = m.Input("upd", kI32, {});
    auto& out = m.Tensor("out", kI32, {1, 1, 1, 7});
    auto& op = m.Scatter(operand, idx, upd, out, body_idx);
    const ScopedRegionSource regions(&m.model());
    EXPECT_EQ(ScatterToken(op, RegionBody(View(op))),
              kElementScatterTypeOrShape);
  }
  // Operand mask exceeds byte cap.
  {
    ScatterModel m;
    const int32_t body_idx = AddAssignBody(m.model());
    auto& operand = m.Input("operand", kI32, {1, 1, 1, 7});
    auto& idx = m.Constant<int32_t>("idx", kI32, {4}, {0, 0, 0, 0});
    auto& upd = m.Input("upd", kI32, {});
    auto& out = m.Tensor("out", kI32, {1, 1, 1, 7});
    auto& op = m.Scatter(operand, idx, upd, out, body_idx);
    const ScopedRegionSource regions(&m.model());
    EXPECT_EQ(ScatterToken(op, RegionBody(View(op)), /*max_bytes=*/6),
              kElementScatterTypeOrShape);
  }
}

// ---------------------------------------------------------------------------
// Static BROADCAST_TO.
// ---------------------------------------------------------------------------

template <typename T>
LiteRtTensorT& TargetConstant(Graph& graph,
                              std::deque<std::vector<uint8_t>>& storage,
                              const char* name, LiteRtElementType type,
                              const std::vector<T>& dims) {
  storage.emplace_back(dims.size() * sizeof(T));
  if (!dims.empty()) {
    std::memcpy(storage.back().data(), dims.data(), storage.back().size());
  }
  auto& tensor = graph.Tensor(name, type, {static_cast<int32_t>(dims.size())});
  SetWeightsFromUnownedBuffer(
      tensor.Weights(),
      litert::BufferRef<uint8_t>(storage.back().data(), storage.back().size()));
  return tensor;
}

std::string BroadcastToken(
    LiteRtOpT& op, uint64_t max_bytes = kDefaultMaxStaticBroadcastBytes) {
  const StaticBroadcastMatch match = MatchStaticBroadcast(View(op), max_bytes);
  if (match.broadcast.has_value()) {
    EXPECT_EQ(match.reject_reason, nullptr);
    return "";
  }
  return match.reject_reason == nullptr ? "(no token)" : match.reject_reason;
}

TEST(StaticBroadcastTest, TakesInt32AndInt64Targets) {
  // Rank-3 FLOAT32 activation broadcast with INT64 target shape.
  {
    Graph graph;
    std::deque<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kF32, {1, 1, 16});
    auto& shape =
        TargetConstant<int64_t>(graph, storage, "shape", kI64, {1, 4, 16});
    auto& out = graph.Tensor("out", kF32, {1, 4, 16});
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    const StaticBroadcastMatch match = MatchStaticBroadcast(View(op));
    ASSERT_TRUE(match.broadcast.has_value());
    EXPECT_EQ(match.reject_reason, nullptr);
    EXPECT_EQ(match.broadcast->input_rank, 3u);
    EXPECT_EQ(match.broadcast->output_rank, 3u);
    EXPECT_EQ(match.broadcast->output_elements, 64u);
    EXPECT_EQ(match.broadcast->output_bytes, 256u);
  }
  // Rank-expanding INT32 target shape from scalar / lower-rank input.
  {
    Graph graph;
    std::deque<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kF16, {16});
    auto& shape =
        TargetConstant<int32_t>(graph, storage, "shape", kI32, {2, 3, 16});
    auto& out = graph.Tensor("out", kF16, {2, 3, 16});
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    const StaticBroadcastMatch match = MatchStaticBroadcast(View(op));
    ASSERT_TRUE(match.broadcast.has_value());
    EXPECT_EQ(match.broadcast->input_rank, 1u);
    EXPECT_EQ(match.broadcast->output_rank, 3u);
    EXPECT_EQ(match.broadcast->output_elements, 96u);
    EXPECT_EQ(match.broadcast->output_bytes, 192u);
  }
  // Scalar input broadcast to rank 2.
  {
    Graph graph;
    std::deque<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kBool, {});
    auto& shape =
        TargetConstant<int32_t>(graph, storage, "shape", kI32, {2, 4});
    auto& out = graph.Tensor("out", kBool, {2, 4});
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    EXPECT_EQ(BroadcastToken(op), "");
  }
}

TEST(StaticBroadcastTest, DeclinesDynamicShapes) {
  {
    Graph graph;
    std::deque<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kF32, {1, -1, 16});
    auto& shape =
        TargetConstant<int64_t>(graph, storage, "shape", kI64, {1, 4, 16});
    auto& out = graph.Tensor("out", kF32, {1, 4, 16});
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    EXPECT_EQ(BroadcastToken(op), kBroadcastToDynamicShape);
  }
  {
    Graph graph;
    std::deque<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kF32, {1, 1, 16});
    auto& shape =
        TargetConstant<int64_t>(graph, storage, "shape", kI64, {1, 4, 16});
    auto& out = graph.Tensor("out", kF32, {1, -1, 16});
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    EXPECT_EQ(BroadcastToken(op), kBroadcastToDynamicShape);
  }
}

TEST(StaticBroadcastTest, DeclinesWrongOrNonConstantTargetShape) {
  // Target shape disagrees with output shape.
  {
    Graph graph;
    std::deque<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kF32, {1, 1, 16});
    auto& shape =
        TargetConstant<int64_t>(graph, storage, "shape", kI64, {1, 5, 16});
    auto& out = graph.Tensor("out", kF32, {1, 4, 16});
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    EXPECT_EQ(BroadcastToken(op), kBroadcastToTargetShape);
  }
  // Target shape is not a constant.
  {
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 1, 16});
    auto& shape = graph.Input("shape", kI64, {3});
    auto& out = graph.Tensor("out", kF32, {1, 4, 16});
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    EXPECT_EQ(BroadcastToken(op), kBroadcastToTargetShape);
  }
  // Input shape is not broadcast-compatible with output shape.
  {
    Graph graph;
    std::deque<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kF32, {1, 3, 16});
    auto& shape =
        TargetConstant<int32_t>(graph, storage, "shape", kI32, {1, 4, 16});
    auto& out = graph.Tensor("out", kF32, {1, 4, 16});
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    EXPECT_EQ(BroadcastToken(op), kBroadcastToTargetShape);
  }
  // Quantized input is rejected.
  {
    Graph graph;
    std::deque<std::vector<uint8_t>> storage;
    auto& x = graph.Input("x", kI8, {1, 1, 16}, /*scale=*/0.5f);
    auto& shape =
        TargetConstant<int32_t>(graph, storage, "shape", kI32, {1, 4, 16});
    auto& out = graph.Tensor("out", kI8, {1, 4, 16}, /*scale=*/0.5f);
    auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
    EXPECT_EQ(BroadcastToken(op), kBroadcastToTargetShape);
  }
}

TEST(StaticBroadcastTest, DeclinesVolumeOverFillBytesCap) {
  Graph graph;
  std::deque<std::vector<uint8_t>> storage;
  auto& x = graph.Input("x", kF32, {1, 1, 16});
  auto& shape =
      TargetConstant<int64_t>(graph, storage, "shape", kI64, {1, 4, 16});
  auto& out = graph.Tensor("out", kF32, {1, 4, 16});
  auto& op = graph.Op(kLiteRtOpCodeTflBroadcastTo, {&x, &shape}, {&out});
  // 1 * 4 * 16 * 4 = 256 bytes.
  EXPECT_EQ(BroadcastToken(op, /*max_bytes=*/256), "");
  EXPECT_EQ(BroadcastToken(op, /*max_bytes=*/255), kBroadcastToFillBytes);
}

}  // namespace
}  // namespace litert::nvidia
