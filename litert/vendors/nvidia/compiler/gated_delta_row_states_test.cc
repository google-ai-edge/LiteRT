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

#include "litert/vendors/nvidia/compiler/gated_delta_row_states.h"

#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using ::litert::nvidia::quant_test::Graph;
using ::testing::ElementsAre;
using ::testing::SizeIs;

constexpr LiteRtElementType kF32 = kLiteRtElementTypeFloat32;
constexpr int32_t kKeyHeads = 2;
constexpr int32_t kValueHeads = 4;
constexpr int32_t kKeyDim = 64;
constexpr int32_t kValueDim = 64;
constexpr int32_t kChannels = 2 * kKeyHeads * kKeyDim + kValueHeads * kValueDim;
constexpr int32_t kZba = kValueHeads * (kValueDim + 2);
constexpr int32_t kTaps = 4;

litert::compiler::Op WrapOp(LiteRtOp op) {
  return litert::compiler::Op(LrtGetCompilerContext(), op);
}

struct FloatStore {
  std::deque<std::vector<float>> buffers;

  LiteRtTensorT& Add(Graph& graph, const char* name,
                     const std::vector<int32_t>& dims,
                     std::vector<float> values) {
    buffers.push_back(std::move(values));
    const auto& stored = buffers.back();
    auto& tensor = graph.Tensor(name, kF32, dims);
    SetWeightsFromUnownedBuffer(
        tensor.Weights(),
        litert::BufferRef<uint8_t>(stored.data(),
                                   stored.size() * sizeof(float)));
    return tensor;
  }
};

LiteRtOpT& AddMul(Graph& graph, LiteRtTensorT& lhs, LiteRtTensorT& rhs,
                  const std::vector<int32_t>& dims, const char* name,
                  tflite::ActivationFunctionType act =
                      tflite::ActivationFunctionType_NONE) {
  auto& out = graph.Tensor(name, kF32, dims);
  auto& op = graph.Op(kLiteRtOpCodeTflMul, {&lhs, &rhs}, {&out});
  tflite::MulOptionsT opts;
  opts.fused_activation_function = act;
  tflite::BuiltinOptionsUnion u;
  u.Set(std::move(opts));
  litert::internal::SetTflOptions(op, std::move(u));
  return op;
}

LiteRtOpT& AddGatedDeltaBlock(Graph& graph, LiteRtTensorT& conv_out,
                              LiteRtTensorT& zba, LiteRtTensorT& a_log,
                              LiteRtTensorT& dt_bias,
                              LiteRtTensorT& norm_weight, LiteRtTensorT& state,
                              LiteRtTensorT* mask, int32_t tokens,
                              const std::string& tag, bool output_y,
                              bool output_state = true) {
  auto& y = graph.Tensor(("y_" + tag).c_str(), kF32,
                         {1, tokens, kValueHeads * kValueDim});
  auto& state_out = graph.Tensor(("r_out_" + tag).c_str(), kF32,
                                 {1, kValueHeads, kKeyDim, kValueDim});
  std::vector<LiteRtTensorT*> ins = {&conv_out,    &zba,   &a_log,
                                     &dt_bias,     &norm_weight, &state};
  if (mask != nullptr) ins.push_back(mask);
  auto& op = graph.Composite(
      "odml.gated_delta_block",
      [](flexbuffers::Builder* b) {
        b->Float("eps", 1e-6f);
        b->Float("norm_eps", 1e-6f);
      },
      ins, {&y, &state_out});
  if (output_y) graph.Output(y);
  if (output_state) graph.Output(state_out);
  return op;
}

LiteRtOpT& AddShortConv(Graph& graph, LiteRtTensorT& x, LiteRtTensorT& state,
                        int32_t tokens) {
  auto& w = graph.Zeros("conv_w", kF32, {1, kTaps, kChannels},
                        static_cast<size_t>(kTaps) * kChannels * 4);
  auto& y = graph.Tensor("conv_out", kF32, {1, tokens, kChannels});
  auto& s_out = graph.Tensor("conv_state_out", kF32, {1, kTaps - 1, kChannels});
  auto& op = graph.Composite(
      "odml.short_conv_step",
      [](flexbuffers::Builder* b) {
        b->Int("conv_L_cache", kTaps);
        b->Bool("is_gated", false);
        b->Bool("use_silu", true);
        b->Bool("channels_last", true);
      },
      {&x, &state, &w}, {&y, &s_out});
  graph.Output(s_out);
  return op;
}

LiteRtOpT& AddWindowConcat(Graph& graph, LiteRtTensorT& state, LiteRtTensorT& x,
                           int32_t tokens) {
  auto& win =
      graph.Tensor("window", kF32, {1, (kTaps - 1) + tokens, kChannels});
  auto& op = graph.Op(kLiteRtOpCodeTflConcatenation, {&state, &x}, {&win});
  tflite::ConcatenationOptionsT opts;
  opts.axis = 1;
  opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
  tflite::BuiltinOptionsUnion u;
  u.Set(std::move(opts));
  litert::internal::SetTflOptions(op, std::move(u));
  return op;
}

LiteRtOpT& AddRowSlice(Graph& graph, LiteRtTensorT& src, int32_t begin_row,
                       const std::string& tag, bool is_output = true) {
  auto& out =
      graph.Tensor(("vstep_c_" + tag).c_str(), kF32, {1, kTaps - 1, kChannels});
  auto& op = graph.Op(
      kLiteRtOpCodeTflSlice,
      {&src, &graph.Constant(("beg_" + tag).c_str(), {0, begin_row, 0}),
       &graph.Constant(("sz_" + tag).c_str(), {1, kTaps - 1, kChannels})},
      {&out});
  if (is_output) graph.Output(out);
  return op;
}

TEST(GatedDeltaRowStatesTest, MatchesVerifyGatedDeltaBlockPrefixGroup) {
  for (int32_t tokens : {2, 3, 4}) {
    for (bool commute_mul : {false, true}) {
      Graph graph;
      FloatStore floats;
      auto& conv_out = graph.Input("conv_out", kF32, {1, tokens, kChannels});
      auto& zba = graph.Input("zba", kF32, {1, tokens, kZba});
      auto& a_log = floats.Add(graph, "a_log", {kValueHeads},
                               std::vector<float>(kValueHeads, -1.0f));
      auto& dt_bias = floats.Add(graph, "dt_bias", {kValueHeads},
                                 std::vector<float>(kValueHeads, 0.25f));
      auto& norm_w = floats.Add(graph, "norm_w", {kValueDim},
                                std::vector<float>(kValueDim, 1.0f));
      auto& state =
          graph.Input("r_state", kF32, {1, kValueHeads, kKeyDim, kValueDim});
      auto& base_mask = graph.Input("base_mask", kF32, {1, tokens});

      std::vector<LiteRtOp> want_ops;
      std::vector<int32_t> want_steps;
      for (int32_t t = 0; t + 1 < tokens; ++t) {
        std::vector<float> prefix(tokens, 0.0f);
        for (int32_t i = 0; i <= t; ++i) prefix[i] = 1.0f;
        auto& p_const = floats.Add(
            graph, ("p_" + std::to_string(t)).c_str(), {1, tokens}, prefix);
        auto& mul = commute_mul
                        ? AddMul(graph, p_const, base_mask, {1, tokens},
                                 ("pm_" + std::to_string(t)).c_str())
                        : AddMul(graph, base_mask, p_const, {1, tokens},
                                 ("pm_" + std::to_string(t)).c_str());
        auto& sib = AddGatedDeltaBlock(
            graph, conv_out, zba, a_log, dt_bias, norm_w, state,
            mul.Outputs().front(), tokens, "s" + std::to_string(t),
            /*output_y=*/false);
        want_ops.push_back(&sib);
        want_steps.push_back(t);
      }
      auto& primary = AddGatedDeltaBlock(
          graph, conv_out, zba, a_log, dt_bias, norm_w, state, &base_mask,
          tokens, "primary", /*output_y=*/true);

      const auto matched = MatchGatedDeltaRowStateGroup(
          WrapOp(&primary), tokens, /*max_row_states=*/8,
          [](const litert::compiler::Op&) { return true; });
      ASSERT_TRUE(matched.has_value()) << tokens << " " << commute_mul;
      ASSERT_EQ(matched->size(), static_cast<size_t>(tokens - 1));
      for (size_t i = 0; i < matched->size(); ++i) {
        EXPECT_EQ((*matched)[i].block_op, want_ops[i]);
        EXPECT_EQ((*matched)[i].step, want_steps[i]);
      }
    }
  }
}

TEST(GatedDeltaRowStatesTest, MatchesDirectConstantPrefixWhenPrimaryUnmasked) {
  Graph graph;
  FloatStore floats;
  auto& conv_out = graph.Input("conv_out", kF32, {1, 3, kChannels});
  auto& zba = graph.Input("zba", kF32, {1, 3, kZba});
  auto& a_log = floats.Add(graph, "a_log", {kValueHeads},
                           std::vector<float>(kValueHeads, -1.0f));
  auto& dt_bias = floats.Add(graph, "dt_bias", {kValueHeads},
                             std::vector<float>(kValueHeads, 0.25f));
  auto& norm_w = floats.Add(graph, "norm_w", {kValueDim},
                            std::vector<float>(kValueDim, 1.0f));
  auto& state =
      graph.Input("r_state", kF32, {1, kValueHeads, kKeyDim, kValueDim});
  auto& m0 = floats.Add(graph, "m0", {1, 3}, {1.0f, 0.0f, 0.0f});
  auto& m1 = floats.Add(graph, "m1", {1, 3}, {1.0f, 1.0f, 0.0f});
  AddGatedDeltaBlock(graph, conv_out, zba, a_log, dt_bias, norm_w, state, &m0,
                     3, "s0", /*output_y=*/false);
  AddGatedDeltaBlock(graph, conv_out, zba, a_log, dt_bias, norm_w, state, &m1,
                     3, "s1", /*output_y=*/false);
  auto& primary =
      AddGatedDeltaBlock(graph, conv_out, zba, a_log, dt_bias, norm_w, state,
                         /*mask=*/nullptr, 3, "primary", /*output_y=*/true);

  const auto matched = MatchGatedDeltaRowStateGroup(
      WrapOp(&primary), 3, /*max_row_states=*/8,
      [](const litert::compiler::Op&) { return true; });
  ASSERT_TRUE(matched.has_value());
  ASSERT_THAT(*matched, SizeIs(2));
  EXPECT_EQ((*matched)[0].step, 0);
  EXPECT_EQ((*matched)[1].step, 1);
}

TEST(GatedDeltaRowStatesTest, RejectsBadPrefixMasksAndMismatchedSiblings) {
  auto test_mask = [](const std::vector<float>& vals,
                      tflite::ActivationFunctionType act =
                          tflite::ActivationFunctionType_NONE,
                      bool live_sib_y = false, bool wrong_base = false,
                      bool extra_conv_out_reader = false) {
    Graph graph;
    FloatStore floats;
    const int32_t tokens = static_cast<int32_t>(vals.size());
    auto& conv_out = graph.Input("conv_out", kF32, {1, tokens, kChannels});
    auto& zba = graph.Input("zba", kF32, {1, tokens, kZba});
    auto& a_log = floats.Add(graph, "a_log", {kValueHeads},
                             std::vector<float>(kValueHeads, -1.0f));
    auto& dt_bias = floats.Add(graph, "dt_bias", {kValueHeads},
                               std::vector<float>(kValueHeads, 0.25f));
    auto& norm_w = floats.Add(graph, "norm_w", {kValueDim},
                              std::vector<float>(kValueDim, 1.0f));
    auto& state =
        graph.Input("r_state", kF32, {1, kValueHeads, kKeyDim, kValueDim});
    auto& base_mask = graph.Input("base_mask", kF32, {1, tokens});
    auto& other_mask = graph.Input("other_mask", kF32, {1, tokens});
    auto& p_const = floats.Add(graph, "p", {1, tokens}, vals);
    auto& mul = AddMul(graph, wrong_base ? other_mask : base_mask, p_const,
                       {1, tokens}, "pm", act);
    AddGatedDeltaBlock(graph, conv_out, zba, a_log, dt_bias, norm_w, state,
                       mul.Outputs().front(), tokens, "s0",
                       /*output_y=*/live_sib_y);
    auto& primary = AddGatedDeltaBlock(graph, conv_out, zba, a_log, dt_bias,
                                       norm_w, state, &base_mask, tokens,
                                       "primary", /*output_y=*/true);
    if (extra_conv_out_reader) {
      auto& extra = graph.Tensor("extra", kF32, {1, tokens, kChannels});
      graph.Op(kLiteRtOpCodeTflRelu, {&conv_out}, {&extra});
      graph.Output(extra);
    }
    return MatchGatedDeltaRowStateGroup(
               WrapOp(&primary), tokens, /*max_row_states=*/8,
               [](const litert::compiler::Op&) { return true; })
        .has_value();
  };
  EXPECT_TRUE(test_mask({1.0f, 0.0f, 0.0f}));
  EXPECT_FALSE(test_mask({0.0f, 1.0f, 0.0f}));  // non-prefix
  EXPECT_FALSE(test_mask({1.0f, 0.0f, 1.0f}));  // gap
  EXPECT_FALSE(test_mask({0.0f, 0.0f, 0.0f}));  // all zeros
  EXPECT_FALSE(test_mask({0.5f, 0.0f, 0.0f}));  // non-binary
  EXPECT_FALSE(test_mask({1.0f, 0.0f}, tflite::ActivationFunctionType_RELU));
  EXPECT_FALSE(test_mask({1.0f, 0.0f}, tflite::ActivationFunctionType_NONE,
                         /*live_sib_y=*/true));
  EXPECT_FALSE(test_mask({1.0f, 0.0f}, tflite::ActivationFunctionType_NONE,
                         /*live_sib_y=*/false, /*wrong_base=*/true));
  EXPECT_FALSE(test_mask({1.0f, 0.0f}, tflite::ActivationFunctionType_NONE,
                         /*live_sib_y=*/false, /*wrong_base=*/false,
                         /*extra_conv_out_reader=*/true));
}

TEST(GatedDeltaRowStatesTest, MatchesShortConvWindowsAndFoldedDirectSlice) {
  // W=4, taps=4 (history=3): vstep0 (begin=1) and vstep1 (begin=2) come from
  // CONCAT(state, x); vstep2 (begin=3) is constant-folded as SLICE(x, [0,0,0]).
  Graph graph;
  auto& x = graph.Input("conv_in", kF32, {1, 4, kChannels});
  auto& state = graph.Input("conv_state", kF32, {1, kTaps - 1, kChannels});
  auto& conv = AddShortConv(graph, x, state, /*tokens=*/4);
  auto& concat = AddWindowConcat(graph, state, x, /*tokens=*/4);
  auto& s0 = AddRowSlice(graph, *concat.Outputs().front(), 1, "0");
  auto& s1 = AddRowSlice(graph, *concat.Outputs().front(), 2, "1");
  auto& s2 = AddRowSlice(graph, x, 0, "2");

  const auto matched = MatchShortConvRowStateTaps(
      WrapOp(&conv), /*tokens=*/4, kTaps, kChannels, /*max_row_states=*/8);
  ASSERT_TRUE(matched.has_value());
  EXPECT_THAT(matched->window_ops, ElementsAre(&concat));
  ASSERT_THAT(matched->taps, SizeIs(3));
  EXPECT_EQ(matched->taps[0].slice_op, &s0);
  EXPECT_EQ(matched->taps[0].step, 1);
  EXPECT_EQ(matched->taps[1].slice_op, &s1);
  EXPECT_EQ(matched->taps[1].step, 2);
  EXPECT_EQ(matched->taps[2].slice_op, &s2);
  EXPECT_EQ(matched->taps[2].step, 3);

  // Respects max_row_states cap.
  EXPECT_FALSE(MatchShortConvRowStateTaps(WrapOp(&conv), /*tokens=*/4, kTaps,
                                          kChannels, /*max_row_states=*/2)
                   .has_value());

  // Malformed direct slice with begin near INT32_MAX must not overflow and is
  // ignored rather than absorbed.
  AddRowSlice(graph, x, std::numeric_limits<int32_t>::max(), "overflow");
  const auto with_overflow = MatchShortConvRowStateTaps(
      WrapOp(&conv), /*tokens=*/4, kTaps, kChannels, /*max_row_states=*/8);
  ASSERT_TRUE(with_overflow.has_value());
  EXPECT_THAT(with_overflow->taps, SizeIs(3));
}

TEST(GatedDeltaRowStatesTest, SoleReaderShortConvReturnsNullopt) {
  Graph graph;
  auto& x = graph.Input("conv_in", kF32, {1, 4, kChannels});
  auto& state = graph.Input("conv_state", kF32, {1, kTaps - 1, kChannels});
  auto& conv = AddShortConv(graph, x, state, /*tokens=*/4);
  EXPECT_FALSE(MatchShortConvRowStateTaps(WrapOp(&conv), /*tokens=*/4, kTaps,
                                          kChannels, /*max_row_states=*/8)
                   .has_value());
}

}  // namespace
}  // namespace litert::nvidia
