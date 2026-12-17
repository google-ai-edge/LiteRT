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

#include "tensor/internal/graph_traversal.h"

#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/source_location.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/arithmetic.h"
#include "tensor/internal/arithmetic_helpers.h"
#include "tensor/internal/graph.h"
#include "tensor/tensor.h"

namespace litert {
namespace tensor {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::UnorderedElementsAre;

// A simple operation that does nothing.
class NoOp : public graph::Operation {
 public:
  absl::string_view GetName() const override { return "NoOp"; }
};

TEST(GetExecutionPlan, LinearGraph) {
  Tensor a = Tensor().SetName("a");
  auto op_a = std::make_shared<NoOp>();
  op_a->outputs_group = a.GetRaw().group;
  a.GetRaw().group->producer = op_a;

  Tensor b = Abs(a);
  b.SetName("b");
  Tensor c = Abs(b);
  c.SetName("c");

  const auto op_c = graph::GetProducer(c.GetRaw()).value();
  const auto op_b = graph::GetProducer(b.GetRaw()).value();

  auto plan_or = GetExecutionPlan({c});
  ASSERT_TRUE(plan_or.ok());
  const auto plan = plan_or.value();

  EXPECT_THAT(plan, ElementsAre(op_a.get(), op_b.get(), op_c.get()));
}

TEST(GetExecutionPlan, DiamondGraph) {
  Tensor a = Tensor().SetName("a");
  auto op_a = std::make_shared<NoOp>();
  op_a->outputs_group = a.GetRaw().group;
  a.GetRaw().group->producer = op_a;

  Tensor b = Abs(a);
  b.SetName("b");
  Tensor c = Neg(a);
  c.SetName("c");
  Tensor d = Add(b, c);
  d.SetName("d");

  const auto op_d = graph::GetProducer(d.GetRaw()).value();
  const auto op_c = graph::GetProducer(c.GetRaw()).value();
  const auto op_b = graph::GetProducer(b.GetRaw()).value();

  auto plan_or = GetExecutionPlan({d});
  ASSERT_TRUE(plan_or.ok());
  const auto plan = plan_or.value();

  EXPECT_THAT(plan, UnorderedElementsAre(op_d.get(), op_c.get(), op_b.get(),
                                         op_a.get()));
}

TEST(GetExecutionPlan, MultipleOutputs) {
  auto op_a = std::make_shared<NoOp>();
  TensorHandle a_handle = AddOutput(op_a, absl::SourceLocation::current());
  Tensor a = TensorHandle(a_handle);
  a.SetName("a");

  Tensor b = Abs(a);
  b.SetName("b");
  Tensor c = Neg(a);
  c.SetName("c");

  const auto op_c = graph::GetProducer(c.GetRaw()).value();
  const auto op_b = graph::GetProducer(b.GetRaw()).value();

  auto plan_or = GetExecutionPlan({b, c});
  ASSERT_TRUE(plan_or.ok());
  const auto plan = plan_or.value();
  const std::vector<const graph::Operation*> plan_vec(plan.begin(), plan.end());

  // op_a must come after op_b and op_c. The relative order of op_b and op_c is
  // not important for correctness, but should be deterministic.
  ASSERT_EQ(plan_vec.size(), 3);
  EXPECT_THAT(plan_vec,
              UnorderedElementsAre(op_a.get(), op_b.get(), op_c.get()));
}

TEST(GetExecutionPlan, UnconnectedGraph) {
  Tensor a = Tensor().SetName("a");
  auto op_a = std::make_shared<NoOp>();
  op_a->outputs_group = a.GetRaw().group;
  a.GetRaw().group->producer = op_a;

  // Unconnected operation.
  Tensor b = Tensor().SetName("b");
  auto op_b = std::make_shared<NoOp>();
  op_b->outputs_group = b.GetRaw().group;
  b.GetRaw().group->producer = op_b;

  auto plan_or = GetExecutionPlan({a});
  ASSERT_TRUE(plan_or.ok());
  const auto plan = plan_or.value();

  EXPECT_THAT(plan, ElementsAre(op_a.get()));
}

TEST(GetExecutionPlan, EmptyOutputs) {
  auto plan_or = GetExecutionPlan({});
  ASSERT_TRUE(plan_or.ok());
  const auto plan = plan_or.value();
  EXPECT_THAT(plan, IsEmpty());
}

TEST(GetExecutionPlan, CycleDetection) {
  // Create a cycle manually.
  auto tensor_a = graph::NewTensor(absl::SourceLocation::current());
  auto tensor_b = graph::NewTensor(absl::SourceLocation::current());
  auto op_a = std::make_shared<NoOp>();
  auto op_b = std::make_shared<NoOp>();
  op_a->inputs = {tensor_b};
  op_b->inputs = {tensor_a};
  op_a->outputs_group = tensor_a.group;
  op_b->outputs_group = tensor_b.group;
  // Link producers:
  tensor_a.group->producer = op_a;
  tensor_b.group->producer = op_b;

  const auto plan = GetExecutionPlan({TensorHandle(tensor_a)});
  EXPECT_FALSE(plan.ok());
  EXPECT_EQ(plan.status().code(), absl::StatusCode::kInternal);
  EXPECT_TRUE(absl::StrContains(plan.status().message(),
                                "Cycle detected in the graph."));

  // Break the cycle to avoid memory leaks.
  op_a->inputs.clear();
  op_b->inputs.clear();
}

TEST(GetExecutionPlan, ReverseInputOrderVisitsSecondaryBeforePrimary) {
  Tensor a = Tensor().SetName("a");
  auto op_a = std::make_shared<NoOp>();
  op_a->outputs_group = a.GetRaw().group;
  a.GetRaw().group->producer = op_a;

  Tensor b = Abs(a);
  b.SetName("b");
  Tensor c = Neg(a);
  c.SetName("c");
  Tensor d = Add(b, c);
  d.SetName("d");

  const auto op_b = graph::GetProducer(b.GetRaw());
  ASSERT_TRUE(op_b.ok());
  const auto op_c = graph::GetProducer(c.GetRaw());
  ASSERT_TRUE(op_c.ok());
  const auto op_d = graph::GetProducer(d.GetRaw());
  ASSERT_TRUE(op_d.ok());

  auto forward = GetExecutionPlan({d}, ExecutionPlanInputOrder::kForward);
  ASSERT_TRUE(forward.ok());
  EXPECT_THAT(*forward, ElementsAre(op_a.get(), op_b->get(), op_c->get(),
                                    op_d->get()));

  auto reverse = GetExecutionPlan({d}, ExecutionPlanInputOrder::kReverse);
  ASSERT_TRUE(reverse.ok());
  EXPECT_THAT(*reverse, ElementsAre(op_a.get(), op_c->get(), op_b->get(),
                                    op_d->get()));
}

struct RootNode {
  Tensor<> tensor;
  std::shared_ptr<NoOp> op;
};

RootNode MakeRoot(absl::string_view name) {
  Tensor<> tensor = Tensor<>().SetName(std::string(name));
  auto op = std::make_shared<NoOp>();
  op->outputs_group = tensor.GetRaw().group;
  tensor.GetRaw().group->producer = op;
  return {tensor, op};
}

const graph::Operation* ProducerOf(const Tensor<>& tensor) {
  absl::StatusOr<std::shared_ptr<graph::Operation>> producer =
      graph::GetProducer(tensor.GetRaw());
  return producer.ok() ? producer->get() : nullptr;
}

TEST(GetExecutionPlan, CreationOrderPreservesAuthoringSchedule) {
  RootNode a = MakeRoot("a");
  Tensor<> b1 = Abs(a.tensor);
  Tensor<> c1 = Neg(a.tensor);
  Tensor<> b2 = Abs(b1);
  Tensor<> c2 = Neg(c1);
  Tensor<> d = Add(b2, c2);

  EXPECT_THAT(GetExecutionPlan({d}, ExecutionPlanOrder::kPostOrderDfs),
              IsOkAndHolds(ElementsAre(a.op.get(), ProducerOf(b1),
                                       ProducerOf(b2), ProducerOf(c1),
                                       ProducerOf(c2), ProducerOf(d))));
  EXPECT_THAT(GetExecutionPlan({d}, ExecutionPlanOrder::kCreationOrder),
              IsOkAndHolds(ElementsAre(a.op.get(), ProducerOf(b1),
                                       ProducerOf(c1), ProducerOf(b2),
                                       ProducerOf(c2), ProducerOf(d))));
}

TEST(GetExecutionPlan, CreationOrderHandlesDuplicateEdges) {
  RootNode a = MakeRoot("a");
  Tensor<> b = Abs(a.tensor);
  Tensor<> c = Add(b, b);

  EXPECT_THAT(GetExecutionPlan({c}, ExecutionPlanOrder::kCreationOrder),
              IsOkAndHolds(ElementsAre(a.op.get(), ProducerOf(b),
                                       ProducerOf(c))));
}

TEST(GetExecutionPlan, CreationOrderIgnoresOutputOrderAndSkipsUnreachableOps) {
  RootNode a = MakeRoot("a");
  Tensor<> b = Abs(a.tensor);
  Abs(a.tensor);
  Tensor<> c = Neg(a.tensor);

  EXPECT_THAT(GetExecutionPlan({c, b}, ExecutionPlanOrder::kCreationOrder),
              IsOkAndHolds(ElementsAre(a.op.get(), ProducerOf(b),
                                       ProducerOf(c))));
}

TEST(GetExecutionPlan, CreationOrderRespectsDependenciesOverId) {
  // Construct consumer before producer so consumer.op->id() < producer.op->id().
  RootNode consumer = MakeRoot("consumer");
  RootNode other = MakeRoot("other");
  RootNode producer = MakeRoot("producer");
  consumer.op->inputs = {producer.tensor.GetRaw()};

  ASSERT_LT(consumer.op->id(), other.op->id());
  ASSERT_LT(other.op->id(), producer.op->id());

  EXPECT_THAT(GetExecutionPlan({consumer.tensor, other.tensor},
                               ExecutionPlanOrder::kCreationOrder),
              IsOkAndHolds(ElementsAre(other.op.get(), producer.op.get(),
                                       consumer.op.get())));
}

TEST(GetExecutionPlan, CreationOrderIgnoresProducerlessAndInvalidInputs) {
  Tensor<> graph_input = Tensor<>().SetName("x");
  Tensor<> a = Abs(graph_input);
  RootNode consumer = MakeRoot("consumer");
  // Include a producerless graph input, an uninitialized invalid tensor, and
  // a real upstream producer so creation-order scheduling handles all three.
  consumer.op->inputs = {graph_input.GetRaw(), graph::Tensor{}, a.GetRaw()};

  EXPECT_THAT(
      GetExecutionPlan({consumer.tensor}, ExecutionPlanOrder::kCreationOrder),
      IsOkAndHolds(ElementsAre(ProducerOf(a), consumer.op.get())));
}

TEST(GetExecutionPlan, CreationOrderDetectsCycle) {
  RootNode a = MakeRoot("a");
  RootNode b = MakeRoot("b");
  a.op->inputs = {b.tensor.GetRaw()};
  b.op->inputs = {a.tensor.GetRaw()};

  EXPECT_THAT(GetExecutionPlan({a.tensor}, ExecutionPlanOrder::kCreationOrder),
              StatusIs(absl::StatusCode::kInternal));

  a.op->inputs.clear();
  b.op->inputs.clear();
}
}  // namespace
}  // namespace tensor
}  // namespace litert
