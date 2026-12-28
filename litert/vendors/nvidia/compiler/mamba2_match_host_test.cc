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

#include "litert/vendors/nvidia/compiler/mamba2_match.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/mamba2_testdata.h"
#include "litert/vendors/nvidia/trtllm/mamba2_block_params.h"
#include "litert/vendors/nvidia/trtllm/mamba2_reference.h"
#include "third_party/openssl/sha2.h"

namespace litert::nvidia {
namespace {

using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;
using ::testing::ElementsAre;
using ::testing::UnorderedElementsAreArray;
using mamba2_testdata::LoadGolden;
using Order = std::unordered_map<LiteRtOp, size_t>;
using Vector = std::vector<float>;
using Values = std::unordered_map<LiteRtTensor, Vector>;

std::string Digest(std::string_view bytes) {
  uint8_t sha[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), sha);
  return absl::BytesToHexString(
      std::string_view(reinterpret_cast<const char*>(sha), sizeof(sha)));
}

TEST(Mamba2TestdataTest, EveryFileMatchesTheExporterChecksums) {
  std::string checksums;
  for (const auto& file : mamba2_testdata::kFiles) {
    const std::string hash = Digest(mamba2_testdata::GoldenBytes(file.name));
    EXPECT_EQ(hash, file.sha256) << file.name;
    checksums += hash + "  " + file.name + "\n";
  }
  // Pin the exporter's entire stdout list, including filenames and order, so
  // dropping a file or changing both the bytes and its digest is detected.
  EXPECT_EQ(Digest(checksums),
            "5cfd9f0534924ada1e0c8921c0d160c2f200e82a0d5dbd60adcfa11ccee31534");
}

Order OpOrder(const compiler::Subgraph& graph) {
  Order order;
  for (const auto& op : graph.Ops()) order.emplace(op.Get(), order.size());
  return order;
}

struct GoldenSpec {
  const char* label;
  const char* name;
  int rows;
  size_t mixers;
  size_t ops_per_mixer;
  int flags;
  std::vector<std::string> runs;
};

class Mamba2MatchTest : public ::testing::TestWithParam<GoldenSpec> {};

INSTANTIATE_TEST_SUITE_P(
    Exports, Mamba2MatchTest,
    ::testing::Values(
        GoldenSpec{"Decode", "decode_t1", 1, 1, 55, 0,
                   {"step0", "step1", "step2", "step3"}},
        GoldenSpec{"Prefill", "prefill_t16", 16, 1, 112,
                   kLiteRtNvidiaMamba2HasValid, {"valid16", "valid11"}},
        GoldenSpec{"Limited", "prefill_t24_limited", 24, 1, 114,
                   kLiteRtNvidiaMamba2HasValid | kLiteRtNvidiaMamba2ClampMin |
                       kLiteRtNvidiaMamba2ClampMax,
                   {"valid13"}},
        GoldenSpec{"TwoMixers", "chain2_decode_t1", 1, 2, 55, 0,
                   {"step0", "step1"}}),
    [](const ::testing::TestParamInfo<GoldenSpec>& info) {
      return info.param.label;
    });

TEST_P(Mamba2MatchTest, CutsExactlyBetweenEachPairOfProjections) {
  const auto& spec = GetParam();
  const auto golden = LoadGolden(spec.name);
  ASSERT_NE(golden, nullptr);
  const auto graph = golden->Graph();
  const auto ops = graph.Ops();
  const auto inputs = graph.Inputs();
  const auto outputs = graph.Outputs();
  std::vector<size_t> fc;
  for (size_t i = 0; i < ops.size(); ++i) {
    if (ops[i].Code() == kLiteRtOpCodeTflFullyConnected) fc.push_back(i);
  }
  std::string rejection;

  const auto matches = FindMamba2Matches(
      graph, OpOrder(graph), [](LiteRtOp) { return false; }, &rejection);

  ASSERT_EQ(matches.size(), spec.mixers) << rejection;
  ASSERT_EQ(fc.size(), 2 * spec.mixers);
  ASSERT_EQ(outputs.size(), 1 + 2 * spec.mixers);
  ASSERT_EQ(inputs.size(), outputs.size() + (spec.rows > 1));
  LiteRtTensor valid = nullptr;
  if (spec.rows > 1) {
    ASSERT_EQ(fc.front(), 3);
    EXPECT_EQ(ops[0].Code(), kLiteRtOpCodeTflCast);
    EXPECT_EQ(ops[1].Code(), kLiteRtOpCodeTflReshape);
    EXPECT_EQ(ops[2].Code(), kLiteRtOpCodeTflMul);
    valid = ops[0].Output(0)->Get();
  }
  std::unordered_set<LiteRtOp> claimed;
  for (size_t i = 0; i < spec.mixers; ++i) {
    SCOPED_TRACE(i);
    // These exports have contiguous regions. Use the two FCs as independent
    // landmarks, not the matcher's traversal or its reported anchor.
    const size_t begin = fc[2 * i] + 1;
    const size_t end = fc[2 * i + 1];
    ASSERT_EQ(end - begin, spec.ops_per_mixer);
    const LiteRtTensor projected = ops[begin - 1].Output(0)->Get();
    const auto found = std::find_if(matches.begin(), matches.end(),
                                    [projected](const Mamba2BlockMatch& m) {
                                      return m.projected == projected;
                                    });
    ASSERT_NE(found, matches.end());
    const auto& m = *found;
    std::vector<LiteRtOp> expected;
    for (size_t j = begin; j < end; ++j) expected.push_back(ops[j].Get());
    EXPECT_THAT(m.members, UnorderedElementsAreArray(expected));
    for (LiteRtOp member : m.members) {
      EXPECT_TRUE(claimed.insert(member).second) << "overlapping matches";
    }
    EXPECT_EQ(m.anchor, ops[end - 1].Get());
    EXPECT_EQ(m.output, ops[end].Input(0)->Get());
    EXPECT_EQ(m.valid, valid);
    EXPECT_EQ(m.conv_state_in, inputs[1 + 2 * i].Get());
    EXPECT_EQ(m.ssm_state_in, inputs[2 + 2 * i].Get());
    EXPECT_EQ(m.conv_state_out, outputs[1 + 2 * i].Get());
    EXPECT_EQ(m.ssm_state_out, outputs[2 + 2 * i].Get());
    EXPECT_THAT(inputs[1 + 2 * i].Get()->Users(), ElementsAre(m.conv_reader));
    EXPECT_THAT(inputs[2 + 2 * i].Get()->Users(), ElementsAre(m.ssm_reader));

    const auto& s = m.shape;
    EXPECT_EQ(s.rows, spec.rows);
    EXPECT_EQ(s.heads, 8);
    EXPECT_EQ(s.head_dim, 16);
    EXPECT_EQ(s.state_size, 16);
    EXPECT_EQ(s.groups, 2);
    EXPECT_EQ(s.norm_groups, 2);
    EXPECT_EQ(s.conv_kernel, 4);
    EXPECT_EQ(s.flags, spec.flags);
    EXPECT_FLOAT_EQ(s.eps, 1e-5f);
    EXPECT_FLOAT_EQ(s.softplus_threshold, 20.0f);
    if (spec.flags & kLiteRtNvidiaMamba2ClampMin) {
      EXPECT_FLOAT_EQ(s.dt_min, 1e-3f);
      EXPECT_FLOAT_EQ(s.dt_max, 0.5f);
    }
    EXPECT_EQ(m.conv_weight.size(), 4 * 192);
    EXPECT_EQ(m.params.size(), 192 + 3 * 8 + 128);
    for (int type : {0, 1}) {
      SCOPED_TRACE(type);
      const auto plan = PlanMamba2Lowering(m, type);
      ASSERT_TRUE(plan.has_value());
      EXPECT_EQ(plan->fields.activation_type, type);
      EXPECT_EQ(plan->fields.output_type, type);
      EXPECT_EQ(plan->fields.flags, spec.flags);
      EXPECT_EQ(plan->fields.NumInputs(), valid ? 6 : 5);
      EXPECT_THAT(plan->inputs,
                  ElementsAre(projected, m.conv_state_in, m.ssm_state_in,
                              nullptr, nullptr, valid));
      EXPECT_THAT(plan->outputs,
                  ElementsAre(m.output, m.conv_state_out, m.ssm_state_out));
    }
    EXPECT_FALSE(PlanMamba2Lowering(m, /*type=*/2).has_value());  // HALF
  }
}

// Evaluate only the unfused layers in the exports. A mask arrives as 0/1
// floats in the fixture, so both its cast and reshape preserve these values.
// No fallback for unabsorbed ops: returning an empty vector fails the test.
Vector OutsideOp(const compiler::Op& op, const Values& values) {
  const auto inputs = op.Inputs();
  if (inputs.empty()) return {};
  const auto lhs = values.find(inputs[0].Get());
  if (lhs == values.end()) return {};
  const Vector& x = lhs->second;
  if (op.Code() == kLiteRtOpCodeTflCast ||
      op.Code() == kLiteRtOpCodeTflReshape) {
    return x;
  }
  if (inputs.size() != 2) return {};
  if (op.Code() == kLiteRtOpCodeTflFullyConnected) {
    // Both projections are bias-free; weights are [out, in].
    const auto type = inputs[1].RankedTensorType();
    const auto weights = inputs[1].WeightsData<float>();
    if (!type || !weights) return {};
    const auto dims = type->Layout().Dimensions();
    if (dims.size() != 2 || dims[0] <= 0 || dims[1] <= 0) return {};
    const size_t out = dims[0], in = dims[1];
    if (x.size() % in != 0) return {};
    Vector y(x.size() / in * out);
    for (size_t t = 0; t < x.size() / in; ++t) {
      for (size_t j = 0; j < out; ++j) {
        double sum = 0;
        for (size_t k = 0; k < in; ++k) {
          sum += static_cast<double>(x[t * in + k]) * (*weights)[j * in + k];
        }
        y[t * out + j] = static_cast<float>(sum);
      }
    }
    return y;
  }
  const auto rhs = values.find(inputs[1].Get());
  if (rhs == values.end()) return {};
  const Vector& b = rhs->second;
  Vector y(x.size());
  if (op.Code() == kLiteRtOpCodeTflAdd && x.size() == b.size()) {
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] + b[i];
  } else if (op.Code() == kLiteRtOpCodeTflMul && x.size() == b.size() * 64) {
    // Hidden states [1,T,64] multiplied by the broadcast mask [1,T,1].
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * b[i / 64];
  } else {
    return {};
  }
  return y;
}

AssertionResult Evaluate(const compiler::Subgraph& graph,
                         const std::vector<Mamba2BlockMatch>& matches,
                         const std::vector<Vector>& inputs,
                         std::vector<Vector>* outputs) {
  Values values;
  const auto tensors = graph.Inputs();
  for (size_t i = 0; i < tensors.size(); ++i) {
    values[tensors[i].Get()] = inputs[i];
  }
  std::unordered_map<LiteRtOp, const Mamba2BlockMatch*> owner;
  for (const auto& match : matches) {
    for (LiteRtOp op : match.members) owner.emplace(op, &match);
  }
  for (const auto& op : graph.Ops()) {
    const auto it = owner.find(op.Get());
    if (it == owner.end()) {
      auto result = OutsideOp(op, values);
      if (result.empty()) {
        return AssertionFailure() << "Unexpected outside op: " << op.Code();
      }
      values[op.Output(0)->Get()] = std::move(result);
      continue;
    }
    const auto& m = *it->second;
    if (m.anchor != op.Get()) continue;
    const auto& s = m.shape;
    const auto plan = PlanMamba2Lowering(m, /*type=*/0);
    if (!plan) return AssertionFailure() << "Invalid FP32 plan";
    const size_t inner = plan->fields.Inner();
    const size_t channels = plan->fields.Channels();
    const size_t rows = s.rows;
    if (values[m.projected].size() != rows * (inner + channels + s.heads) ||
        values[m.conv_state_in].size() != (s.conv_kernel - 1) * channels ||
        values[m.ssm_state_in].size() != inner * s.state_size ||
        (m.valid && values[m.valid].size() != rows)) {
      return AssertionFailure() << "Missing or mis-sized block input";
    }
    auto result = mamba2_reference::Run<float>(
        s, m.Weights(), values.at(m.projected).data(),
        m.valid ? values.at(m.valid).data() : nullptr,
        values.at(m.conv_state_in).data(), values.at(m.ssm_state_in).data());
    values[m.output] = std::move(result.output);
    values[m.conv_state_out] = std::move(result.conv_state);
    values[m.ssm_state_out] = std::move(result.ssm_state);
  }
  outputs->clear();
  for (const auto& tensor : graph.Outputs()) {
    outputs->push_back(std::move(values[tensor.Get()]));
  }
  return AssertionSuccess();
}

AssertionResult MatchesGolden(const Vector& actual, const Vector& expected) {
  if (actual.size() != expected.size()) {
    return AssertionFailure() << actual.size() << " vs " << expected.size()
                              << " elements";
  }
  for (size_t i = 0; i < expected.size(); ++i) {
    if (!(std::abs(actual[i] - expected[i]) <= 1e-4f)) {
      return AssertionFailure() << "element " << i << ": " << actual[i]
                                << " vs " << expected[i];
    }
  }
  return AssertionSuccess();
}

TEST_P(Mamba2MatchTest, ReproducesEveryMixerAndNextStateVector) {
  const auto& spec = GetParam();
  const auto golden = LoadGolden(spec.name);
  ASSERT_NE(golden, nullptr);
  ASSERT_EQ(golden->runs.size(), spec.runs.size());
  const auto graph = golden->Graph();
  std::string rejection;
  const auto matches = FindMamba2Matches(
      graph, OpOrder(graph), [](LiteRtOp) { return false; }, &rejection);
  ASSERT_EQ(matches.size(), spec.mixers) << rejection;

  std::vector<Vector> actual;
  for (size_t i = 0; i < golden->runs.size(); ++i) {
    const auto& run = golden->runs[i];
    SCOPED_TRACE(run.name);
    EXPECT_EQ(run.name, spec.runs[i]);
    auto inputs = run.inputs;
    if (spec.rows == 1 && i != 0) {
      // Feed back the computed states, not the exported answers. The first
      // tensor is the new hidden input, and every other tensor is a state.
      ASSERT_EQ(inputs.size(), actual.size());
      for (size_t j = 1; j < inputs.size(); ++j) {
        EXPECT_EQ(inputs[j], golden->runs[i - 1].outputs[j]) << j;
        inputs[j] = std::move(actual[j]);
      }
    }
    ASSERT_TRUE(Evaluate(graph, matches, inputs, &actual));
    ASSERT_EQ(actual.size(), run.outputs.size());
    for (size_t j = 0; j < actual.size(); ++j) {
      EXPECT_TRUE(MatchesGolden(actual[j], run.outputs[j])) << "output " << j;
    }
  }
}

// Change one property of the real single-step export at a time. In that
// graph op 0 projects in, 8 is the convolution sigmoid, 9 finishes SiLU,
// 55 produces the normalized result, and 56 projects out.
using Claims = std::unordered_set<LiteRtOp>;
struct Mutation {
  const char* label;
  void (*apply)(LiteRtSubgraphT&, Order&, Claims&);
};

class Mamba2RejectionTest : public ::testing::TestWithParam<Mutation> {};

TEST_P(Mamba2RejectionTest, DeclinesWithReasonAndNoClaims) {
  const auto golden = LoadGolden("decode_t1");
  ASSERT_NE(golden, nullptr);
  const auto graph = golden->Graph();
  ASSERT_EQ(graph.Ops().size(), 57);
  auto order = OpOrder(graph);
  Claims prior;
  GetParam().apply(*graph.Get(), order, prior);
  std::string reason;

  // The predicate is read-only. The sole way the matcher asks the caller
  // to claim operations is by returning a block with its member list.
  const auto matches = FindMamba2Matches(
      graph, order, [&](LiteRtOp op) { return prior.count(op) != 0; }, &reason);

  EXPECT_TRUE(matches.empty());
  EXPECT_FALSE(reason.empty());
}

INSTANTIATE_TEST_SUITE_P(
    Invalid, Mamba2RejectionTest,
    ::testing::Values(
        Mutation{"ExtraExternalReader",
                 [](LiteRtSubgraphT& sg, Order& order, Claims&) {
                   auto& branch = sg.EmplaceOp();
                   branch.SetOpCode(kLiteRtOpCodeTflRelu);
                   auto& activation = sg.Op(9).Output(0);
                   auto& result = sg.EmplaceTensor();
                   result.SetType(activation.Type());
                   litert::internal::AttachInput(&activation, branch);
                   litert::internal::AttachOutput(&result, branch);
                   sg.Outputs().push_back(&result);
                   order.emplace(&branch, order.size());
                 }},
        Mutation{"MissingStateOutput", [](LiteRtSubgraphT& sg, Order&, Claims&) {
                   sg.ClearOutput(2);
                 }},
        Mutation{"HalfConvState", [](LiteRtSubgraphT& sg, Order&, Claims&) {
                   sg.Input(1).Type().second.ranked_tensor_type.element_type =
                       kLiteRtElementTypeFloat16;
                 }},
        Mutation{"HalfSsmState", [](LiteRtSubgraphT& sg, Order&, Claims&) {
                   sg.Input(2).Type().second.ranked_tensor_type.element_type =
                       kLiteRtElementTypeFloat16;
                 }},
        Mutation{"ChangedActivation", [](LiteRtSubgraphT& sg, Order&, Claims&) {
                   sg.Op(8).SetOpCode(kLiteRtOpCodeTflRelu);
                 }},
        Mutation{"AlreadyClaimed",
                 [](LiteRtSubgraphT& sg, Order&, Claims& prior) {
                   prior.insert(&sg.Op(21));
                 }},
        Mutation{"MissingOrderEntry",
                 [](LiteRtSubgraphT& sg, Order& order, Claims&) {
                   order.erase(&sg.Op(30));
                 }},
        Mutation{"EarlyOutputReader",
                 [](LiteRtSubgraphT& sg, Order& order, Claims&) {
                   std::swap(order.at(&sg.Op(56)), order.at(&sg.Op(55)));
                 }},
        Mutation{"LateInputProducer",
                 [](LiteRtSubgraphT& sg, Order& order, Claims&) {
                   std::swap(order.at(&sg.Op(0)), order.at(&sg.Op(55)));
                 }}),
    [](const ::testing::TestParamInfo<Mutation>& info) {
      return info.param.label;
    });

}  // namespace
}  // namespace litert::nvidia
