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

// Unit tests for the bytecode module container (amd_bytecode.h).

#include "litert/vendors/amd/amd_bytecode.h"

#include <gtest/gtest.h>

#include <cstring>
#include <string>

namespace amd {
namespace {

TEST(AmdBytecodeTest, RoundTripsAProgramWithoutWeights) {
  ModuleBuilder b;
  b.AddProgram("partition_0", "gpu", 2, 1, {}, std::string("\0\1\2", 3));
  const std::string bytes = b.Build();
  EXPECT_EQ(std::memcmp(bytes.data(), "AMDMGX02", 8), 0);
  DecodedModule m;
  ASSERT_TRUE(DecodeModule(bytes.data(), bytes.size(), &m));
  ASSERT_EQ(m.entries.size(), 1u);
  EXPECT_EQ(m.entries[0].name, "partition_0");
  EXPECT_EQ(m.entries[0].target, "gpu");
  EXPECT_EQ(m.entries[0].num_inputs, 2u);
  EXPECT_EQ(m.entries[0].num_outputs, 1u);
  EXPECT_EQ(m.entries[0].program, std::string("\0\1\2", 3));
  EXPECT_TRUE(m.entries[0].weights.empty());
  EXPECT_TRUE(m.weights.empty());
}

TEST(AmdBytecodeTest, EqualWeightsAreStoredOnce) {
  const std::string a(1000, 'a'), a_copy(1000, 'a'), b(1000, 'b'),
      shorter(999, 'a');
  ModuleBuilder builder;
  const uint32_t ia = builder.AddWeight(a.data(), a.size());
  const uint32_t ib = builder.AddWeight(b.data(), b.size());
  EXPECT_EQ(builder.AddWeight(a_copy.data(), a_copy.size()), ia);
  EXPECT_NE(ib, ia);
  EXPECT_NE(builder.AddWeight(shorter.data(), shorter.size()),
            ia);  // same bytes, other size
  builder.AddProgram("decode", "ref", 1, 1, {ia, ib}, "p0");
  builder.AddProgram("prefill", "ref", 1, 1, {ia}, "p1");
  const std::string bytes = builder.Build();
  DecodedModule m;
  ASSERT_TRUE(DecodeModule(bytes.data(), bytes.size(), &m));
  ASSERT_EQ(m.weights.size(), 3u);
  EXPECT_EQ(m.weights[ia], a);
  EXPECT_EQ(m.weights[ib], b);
  EXPECT_EQ(m.weights[2], shorter);
  ASSERT_NE(m.Find("prefill"), nullptr);
  EXPECT_EQ(m.Find("prefill")->weights, std::vector<uint32_t>({ia}));
  EXPECT_EQ(m.Find("decode")->weights, std::vector<uint32_t>({ia, ib}));
  EXPECT_EQ(m.Find("decode")->program, "p0");
  EXPECT_EQ(m.Find("missing"), nullptr);
  EXPECT_LT(bytes.size(), 3 * 1000 + 600);  // no copy per program
}

TEST(AmdBytecodeTest, WeightsAreAligned) {
  const std::string w(100, 'w');
  ModuleBuilder builder;
  builder.AddWeight(w.data(), w.size());
  builder.AddWeight(w.data(), w.size() - 1);
  builder.AddProgram("p", "ref", 0, 1, {0, 1}, "x");
  const std::string bytes = builder.Build();
  DecodedModule m;
  ASSERT_TRUE(DecodeModule(bytes.data(), bytes.size(), &m));
  for (std::string_view v : m.weights) {
    EXPECT_EQ((v.data() - bytes.data()) % 64, 0);
  }
}

TEST(AmdBytecodeTest, IdFollowsTheWeights) {
  auto id_of = [](const std::string& weight) {
    ModuleBuilder b;
    b.AddWeight(weight.data(), weight.size());
    b.AddProgram("p", "ref", 0, 1, {0}, "x");
    const std::string bytes = b.Build();
    DecodedModule m;
    EXPECT_TRUE(DecodeModule(bytes.data(), bytes.size(), &m));
    return std::make_pair(m.id[0], m.id[1]);
  };
  EXPECT_EQ(id_of(std::string(64, 'a')), id_of(std::string(64, 'a')));
  EXPECT_NE(id_of(std::string(64, 'a')), id_of(std::string(64, 'b')));
}

TEST(AmdBytecodeTest, RejectsMalformedModules) {
  ModuleBuilder builder;
  const std::string w(200, 'w');
  builder.AddWeight(w.data(), w.size());
  builder.AddProgram("partition_0", "gpu", 1, 1, {0}, "program");
  const std::string bytes = builder.Build();
  DecodedModule m;
  ASSERT_TRUE(DecodeModule(bytes.data(), bytes.size(), &m));
  EXPECT_FALSE(DecodeModule(nullptr, bytes.size(), &m));
  EXPECT_FALSE(DecodeModule(bytes.data(), bytes.size(), nullptr));
  for (size_t n = 0; n < bytes.size(); ++n) {
    EXPECT_FALSE(DecodeModule(bytes.data(), n, &m)) << "size " << n;
  }
  std::string bad_magic = bytes;
  bad_magic[7] = '1';
  EXPECT_FALSE(DecodeModule(bad_magic.data(), bad_magic.size(), &m));
  std::string huge_count = bytes;
  const uint32_t many = 0xFFFFFFFFu;
  std::memcpy(&huge_count[24], &many, sizeof(many));  // num_weights
  EXPECT_FALSE(DecodeModule(huge_count.data(), huge_count.size(), &m));
}

TEST(AmdBytecodeTest, RejectsOutOfRangeReferences) {
  ModuleBuilder bad_index;
  bad_index.AddProgram("p", "ref", 1, 1, {3}, "x");  // there is no weight 3
  const std::string bytes = bad_index.Build();
  DecodedModule m;
  EXPECT_FALSE(DecodeModule(bytes.data(), bytes.size(), &m));

  ModuleBuilder no_program;
  const std::string empty = no_program.Build();
  EXPECT_FALSE(DecodeModule(empty.data(), empty.size(), &m));

  ModuleBuilder long_target;
  long_target.AddProgram("p", std::string(65, 't'), 1, 1, {}, "x");
  const std::string long_bytes = long_target.Build();
  EXPECT_FALSE(DecodeModule(long_bytes.data(), long_bytes.size(), &m));
}

}  // namespace
}  // namespace amd
