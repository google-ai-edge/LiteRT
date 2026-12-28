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

#include "litert/vendors/nvidia/compiler/lut_moe_plugin_op.h"

#include <gtest/gtest.h>
#include "litert/vendors/nvidia/compiler/lut_moe_plugin_test_graph.h"
#include "litert/vendors/nvidia/compiler/windowed_moe_op.h"

namespace litert::nvidia::lut_ops::test {
namespace {

TEST(LutLoweringTest, ResidentBankIsTaken) {
  Switch enabled(kSwitch, "1");
  for (bool composite : {false, true}) {
    SCOPED_TRACE(composite);
    Graph g;
    g.Build(8, false, composite);
    Parsed p;
    ASSERT_EQ(Parse(g.Moe(), &p), nullptr);
    EXPECT_TRUE(p.moe);
    EXPECT_FALSE(p.streamed);
    EXPECT_EQ(p.rows, 8);
    EXPECT_EQ(p.bits, 4);
    EXPECT_EQ(p.experts.layout.activation_limit, 16);
    ASSERT_EQ(Parse(g.Linear(), &p), nullptr);
    EXPECT_FALSE(p.moe);
    EXPECT_EQ(p.bits, 8);
    EXPECT_EQ(p.linear.tensor_scale, 0.5f);
    g.bank[0] ^= 1;
    EXPECT_STREQ(Parse(g.Moe(), nullptr), "bank_header");
  }
}

TEST(LutLoweringTest, StreamedBankNeedsTheSourceTable) {
  Switch enabled(kSwitch, "1");
  Graph g;
  g.Build(1, true);
  Parsed p;
  EXPECT_STREQ(Parse(g.Moe(), &p, nullptr), "missing_stream_source");
  ScopedTensorRtWeightStreamSources scope(&g.sources);
  ASSERT_EQ(Parse(g.Moe(), &p), nullptr);
  EXPECT_TRUE(p.streamed);
  EXPECT_EQ(p.external_buffer_id, Graph::kBuffer);
  auto& source = g.sources.begin()->second;
  --source.length;
  EXPECT_STREQ(Parse(g.Moe(), &p), "bank_source");
  ++source.length;
  source.packing = "unknown";
  EXPECT_STREQ(Parse(g.Moe(), &p), "bank_source");
}

TEST(LutLoweringTest, SwitchOffDeclinesTheOp) {
  Graph g;
  g.Build(1, false);
  Switch disabled(kSwitch, "0");
  EXPECT_STREQ(Parse(g.Moe(), nullptr), "switch_off");
  EXPECT_STREQ(Parse(g.Linear(), nullptr), "switch_off");
}

TEST(LutLoweringTest, SchemaVersionIsBumped) {
  // The compiler's cache version is statically checked against this floor.
  EXPECT_EQ(kCacheSchema, 87);
  EXPECT_STREQ(kSwitch, "LITERT_NVIDIA_TENSORRT_LUT_MOE");
}

}  // namespace
}  // namespace litert::nvidia::lut_ops::test
