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

#include "litert/vendors/nvidia/compiler/tracked_ops_log.h"

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

constexpr char kLinear[] = "odml.rotated_linear";
constexpr char kMoe[] = "moe";

TEST(TrackedOpsLogTest, NoTrackedOpGivesNoLine) {
  EXPECT_THAT(TrackedOpsLogLines("decode", 1, 3, {}), IsEmpty());
}

TEST(TrackedOpsLogTest, AKindWithoutOpsGivesNoLine) {
  TrackedOpTally absent;
  absent.kind = kMoe;
  EXPECT_THAT(TrackedOpsLogLines("decode", 1, 3, {absent}), IsEmpty());
}

TEST(TrackedOpsLogTest, EveryOpLoweredGivesOneLinePerKind) {
  std::vector<TrackedOpTally> tallies;
  for (int i = 0; i < 5; ++i) CountTrackedOp(tallies, kLinear, nullptr);
  for (int i = 0; i < 2; ++i) CountTrackedOp(tallies, kMoe, nullptr);
  EXPECT_THAT(
      TrackedOpsLogLines("decode", 1, 1, tallies),
      ElementsAre("NVIDIA TensorRT-RTX tracked ops: signature=decode pass=1 "
                  "kind=moe total=2 lowered=2 rejected=0 partitions=1",
                  "NVIDIA TensorRT-RTX tracked ops: signature=decode pass=1 "
                  "kind=odml.rotated_linear total=5 lowered=5 rejected=0 "
                  "partitions=1"));
}

TEST(TrackedOpsLogTest, KindsAreSortedWhateverTheOrderOfTheOps) {
  std::vector<TrackedOpTally> forward;
  CountTrackedOp(forward, kMoe, nullptr);
  CountTrackedOp(forward, kLinear, nullptr);
  CountTrackedOp(forward, kMoe, nullptr);
  std::vector<TrackedOpTally> backward;
  CountTrackedOp(backward, kLinear, nullptr);
  CountTrackedOp(backward, kMoe, nullptr);
  CountTrackedOp(backward, kMoe, nullptr);
  ASSERT_EQ(forward.size(), 2u);
  EXPECT_EQ(forward[0].kind, kMoe);
  EXPECT_EQ(forward[0].total, 2);
  EXPECT_EQ(forward[1].kind, kLinear);
  EXPECT_EQ(forward[1].total, 1);
  EXPECT_EQ(TrackedOpsLogLines("s", 1, 1, forward),
            TrackedOpsLogLines("s", 1, 1, backward));
}

TEST(TrackedOpsLogTest, RejectedOpsAreCountedByReason) {
  std::vector<TrackedOpTally> tallies;
  CountTrackedOp(tallies, kLinear, nullptr);
  CountTrackedOp(tallies, kLinear, "weight_zero_point");
  CountTrackedOp(tallies, kLinear, kTrackedOpSmallIsland);
  CountTrackedOp(tallies, kLinear, "weight_zero_point");
  CountTrackedOp(tallies, kLinear, "attr_unknown_key");
  ASSERT_EQ(tallies.size(), 1u);
  EXPECT_EQ(tallies[0].total, 5);
  EXPECT_EQ(tallies[0].lowered, 1);
  EXPECT_THAT(
      TrackedOpsLogLines("prefill_8", 1, 7, tallies),
      ElementsAre(
          "NVIDIA TensorRT-RTX tracked ops: signature=prefill_8 pass=1 "
          "kind=odml.rotated_linear total=5 lowered=1 rejected=4 partitions=7",
          "NVIDIA TensorRT-RTX tracked ops rejected: signature=prefill_8 "
          "pass=1 kind=odml.rotated_linear reason=attr_unknown_key count=1",
          "NVIDIA TensorRT-RTX tracked ops rejected: signature=prefill_8 "
          "pass=1 kind=odml.rotated_linear reason=small_island count=1",
          "NVIDIA TensorRT-RTX tracked ops rejected: signature=prefill_8 "
          "pass=1 kind=odml.rotated_linear reason=weight_zero_point count=2"));
}

TEST(TrackedOpsLogTest, TheRejectedLinesOfAKindFollowItsLine) {
  std::vector<TrackedOpTally> tallies;
  CountTrackedOp(tallies, kLinear, "lowering_pending");
  CountTrackedOp(tallies, kMoe, "unsupported_form");
  CountTrackedOp(tallies, kMoe, nullptr);
  EXPECT_THAT(
      TrackedOpsLogLines("decode", 2, 0, tallies),
      ElementsAre(
          "NVIDIA TensorRT-RTX tracked ops: signature=decode pass=2 kind=moe "
          "total=2 lowered=1 rejected=1 partitions=0",
          "NVIDIA TensorRT-RTX tracked ops rejected: signature=decode pass=2 "
          "kind=moe reason=unsupported_form count=1",
          "NVIDIA TensorRT-RTX tracked ops: signature=decode pass=2 "
          "kind=odml.rotated_linear total=1 lowered=0 rejected=1 partitions=0",
          "NVIDIA TensorRT-RTX tracked ops rejected: signature=decode pass=2 "
          "kind=odml.rotated_linear reason=lowering_pending count=1"));
}

TEST(TrackedOpsLogTest, ThePartitionFunctionsReasonsAreTheDocumentedTokens) {
  std::vector<TrackedOpTally> tallies;
  CountTrackedOp(tallies, kMoe, kTrackedOpPartitionPolicy);
  CountTrackedOp(tallies, kMoe, kTrackedOpEnvDisabledOps);
  CountTrackedOp(tallies, kMoe, kTrackedOpSelectedOpCap);
  CountTrackedOp(tallies, kMoe, kTrackedOpSmallIsland);
  CountTrackedOp(tallies, kMoe, kTrackedOpBuilderDeclined);
  const std::string prefix =
      "NVIDIA TensorRT-RTX tracked ops rejected: signature=decode pass=1 "
      "kind=moe reason=";
  EXPECT_THAT(
      TrackedOpsLogLines("decode", 1, 4, tallies),
      ElementsAre("NVIDIA TensorRT-RTX tracked ops: signature=decode pass=1 "
                  "kind=moe total=5 lowered=0 rejected=5 partitions=4",
                  prefix + "builder_declined count=1",
                  prefix + "env_disabled_ops count=1",
                  prefix + "partition_policy count=1",
                  prefix + "selected_op_cap count=1",
                  prefix + "small_island count=1"));
}

TEST(TrackedOpsLogTest, ASignatureWithoutANameIsMarked) {
  std::vector<TrackedOpTally> tallies;
  CountTrackedOp(tallies, kMoe, nullptr);
  EXPECT_THAT(
      TrackedOpsLogLines("", 1, 1, tallies),
      ElementsAre("NVIDIA TensorRT-RTX tracked ops: signature=(unnamed) "
                  "pass=1 kind=moe total=1 lowered=1 rejected=0 partitions=1"));
}

}  // namespace
}  // namespace litert::nvidia
