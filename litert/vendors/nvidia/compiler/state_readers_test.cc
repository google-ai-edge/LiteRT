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

#include "litert/vendors/nvidia/compiler/state_readers.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "tflite/schema/schema_generated.h"

namespace litert::nvidia {
namespace {

using quant_test::Graph;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;
using ::testing::UnorderedElementsAreArray;

constexpr auto kF32 = kLiteRtElementTypeFloat32;
constexpr auto kF16 = kLiteRtElementTypeFloat16;
constexpr auto kI32 = kLiteRtElementTypeInt32;

// A layer's sizes: the taps of its convolution, whose shift register holds
// one row less, its channels, and the heads of its block's state.
constexpr int kTaps = 4;
constexpr int kChannels = 6;
constexpr int kHeads = 2;
constexpr int kKeyDim = 3;
constexpr int kValueDim = 5;

litert::compiler::Tensor View(LiteRtTensorT& tensor) {
  return litert::compiler::Tensor(LrtGetCompilerContext(), &tensor);
}

StateReaders Classify(LiteRtTensorT& state,
                      std::vector<LiteRtOp>* windows = nullptr) {
  return ClassifyStateReaders(View(state), windows);
}

// The rows of a tensor [1, rows, channels].
int Rows(LiteRtTensorT& tensor) {
  const auto type = View(tensor).RankedTensorType();
  return type->Layout().Dimensions()[1];
}

// A name for one of several tensors of a kind.
std::string Numbered(const char* base, int number) {
  return base + std::to_string(number);
}

// The state of a block, an input of the graph.
LiteRtTensorT& BlockState(Graph& graph, LiteRtElementType type = kF32) {
  return graph.Input("kv_cache_r", type, {1, kHeads, kKeyDim, kValueDim});
}

// An odml.gated_delta_block over `rows` and `state`, the state at the operand
// `state_operand`; its updated state is the output `number` of the graph.
// Gives the op; its first output is read by nothing.
LiteRtOpT& Block(Graph& graph, LiteRtTensorT& rows, LiteRtTensorT& state,
                 int number, int state_operand = 5) {
  auto& constant = graph.Zeros(Numbered("a_log", number).c_str(), kF32,
                               {kHeads}, kHeads * sizeof(float));
  auto& mask = graph.Zeros(Numbered("mask", number).c_str(), kF32, {1, 1},
                           sizeof(float));
  std::vector<LiteRtTensorT*> inputs = {&rows,     &rows, &constant, &constant,
                                        &constant, &mask, &mask};
  inputs[state_operand] = &state;
  auto& out = graph.Tensor(Numbered("block_out", number).c_str(), kF32,
                           {1, 1, kHeads * kValueDim});
  auto& updated = graph.Tensor(Numbered("kv_cache_r_out", number).c_str(), kF32,
                               {1, kHeads, kKeyDim, kValueDim});
  auto& op =
      graph.Composite("odml.gated_delta_block", [](flexbuffers::Builder*) {},
                      inputs, {&out, &updated});
  graph.Output(updated);
  return op;
}

// A reader of `tensor` that is neither composite nor window.
LiteRtOpT& Reader(Graph& graph, LiteRtTensorT& tensor, int number = 0) {
  auto& out = graph.Tensor(Numbered("read", number).c_str(), kF32, {1});
  return graph.Op(kLiteRtOpCodeTflRelu, {&tensor}, {&out});
}

// A graph of `count` blocks on one state, over the same rows.
struct Blocks {
  Graph graph;
  LiteRtTensorT* rows = nullptr;
  LiteRtTensorT* state = nullptr;
  std::vector<LiteRtOpT*> blocks;

  explicit Blocks(int count) {
    rows = &graph.Input("rows", kF32, {1, 1, kChannels});
    state = &BlockState(graph);
    for (int i = 0; i < count; ++i) {
      blocks.push_back(&Block(graph, *rows, *state, i));
    }
  }
};

TEST(StateReadersTest, OneReaderIsSole) {
  // Whatever the reader and the state are: the plugins' parsers ask the rest,
  // as they did when one reader was all they took.
  Blocks one(1);
  EXPECT_EQ(Classify(*one.state), StateReaders::kSole);

  Graph plain;
  auto& state = plain.Input("state", kF16, {1, 4});
  Reader(plain, state);
  EXPECT_EQ(Classify(state), StateReaders::kSole);

  Graph unread;
  EXPECT_EQ(Classify(BlockState(unread)), StateReaders::kOther);
}

TEST(StateReadersTest, BlocksOfOneStateShareIt) {
  for (int count : {2, 3, 4}) {
    // The first output of the blocks after the first: read by nothing, or by
    // a sink.
    for (bool sink : {false, true}) {
      Blocks blocks(count);
      for (int i = 1; sink && i < count; ++i) {
        Reader(blocks.graph, *blocks.blocks[i]->Outputs().front(), i);
      }
      std::vector<LiteRtOp> windows = {blocks.blocks[0]};
      EXPECT_EQ(Classify(*blocks.state, &windows), StateReaders::kSharedBlocks)
          << count << " " << sink;
      // Only a convolution's state has windows to give.
      EXPECT_THAT(windows, ElementsAre(blocks.blocks[0]));
    }
  }
}

TEST(StateReadersTest, ABlocksStateWithAnotherReaderIsOther) {
  {
    // A reader that is no block.
    Blocks blocks(2);
    Reader(blocks.graph, *blocks.state);
    EXPECT_EQ(Classify(*blocks.state), StateReaders::kOther);
  }
  {
    // A block that reads the state as another operand.
    Blocks blocks(1);
    Block(blocks.graph, *blocks.rows, *blocks.state, 1, /*state_operand=*/4);
    EXPECT_EQ(Classify(*blocks.state), StateReaders::kOther);
  }
  {
    // A block whose updated state is read.
    Blocks blocks(2);
    Reader(blocks.graph, *blocks.blocks[1]->Outputs().back());
    EXPECT_EQ(Classify(*blocks.state), StateReaders::kOther);
  }
  {
    // A composite of another name.
    Blocks blocks(1);
    auto& out = blocks.graph.Tensor("other_out", kF32, {1});
    std::vector<LiteRtTensorT*> inputs(5, blocks.rows);
    inputs.push_back(blocks.state);
    blocks.graph.Composite(
        "odml.gated_delta_other", [](flexbuffers::Builder*) {}, inputs,
        {&out, &blocks.graph.Tensor("other_state", kF32, {1})});
    EXPECT_EQ(Classify(*blocks.state), StateReaders::kOther);
  }
}

TEST(StateReadersTest, ASharedStateIsAnFp32InputOfTheGraph) {
  {
    Graph graph;
    auto& rows = graph.Input("rows", kF32, {1, 1, kChannels});
    auto& state = BlockState(graph, kF16);
    Block(graph, rows, state, 0);
    Block(graph, rows, state, 1);
    EXPECT_EQ(Classify(state), StateReaders::kOther);
  }
  {
    Graph graph;
    auto& rows = graph.Input("rows", kF32, {1, 1, kChannels});
    auto& state = graph.Input("kv_cache_r", kF32,
                              {1, kHeads, kKeyDim, kValueDim}, /*scale=*/0.5f);
    Block(graph, rows, state, 0);
    Block(graph, rows, state, 1);
    EXPECT_EQ(Classify(state), StateReaders::kOther);
  }
  {
    // A state that an op of the graph computes.
    Graph graph;
    auto& rows = graph.Input("rows", kF32, {1, 1, kChannels});
    auto& state = graph.Reshape(BlockState(graph), "state", kF32,
                                {1, kHeads, kKeyDim, kValueDim}, 0.0f);
    Block(graph, rows, state, 0);
    Block(graph, rows, state, 1);
    EXPECT_EQ(Classify(state), StateReaders::kOther);
  }
}

// The state of a convolution, an input of the graph.
LiteRtTensorT& ConvState(Graph& graph, int number = 0,
                         LiteRtElementType type = kF32) {
  return graph.Input(Numbered("kv_cache_c", number).c_str(), type,
                     {1, kTaps - 1, kChannels});
}

// An odml.short_conv_step over the rows `x` and `state`, the state at the
// operand `state_operand`. Gives the op; its first output is the convolved
// rows and its updated state is an output of the graph.
LiteRtOpT& Conv(Graph& graph, LiteRtTensorT& x, LiteRtTensorT& state,
                int number = 0, int state_operand = 1) {
  const int rows = Rows(x);
  auto& weight =
      graph.Zeros(Numbered("taps", number).c_str(), kF32, {1, kTaps, kChannels},
                  kTaps * kChannels * sizeof(float));
  auto& valid = graph.Input(Numbered("valid", number).c_str(), kI32, {1});
  std::vector<LiteRtTensorT*> inputs = {&x, &weight, &weight, &valid};
  inputs[state_operand] = &state;
  auto& y = graph.Tensor(Numbered("conv_out", number).c_str(), kF32,
                         {1, rows, kChannels});
  auto& updated = graph.Tensor(Numbered("kv_cache_c_out", number).c_str(), kF32,
                               {1, kTaps - 1, kChannels});
  auto& op = graph.Composite("odml.short_conv_step",
                             [](flexbuffers::Builder* attributes) {
                               attributes->Int("conv_L_cache", kTaps);
                             },
                             inputs, {&y, &updated});
  graph.Output(updated);
  return op;
}

// What a window of a convolution's state may have that keeps it from being
// one.
struct WindowForm {
  // The operands: (state, x), (x, state), or (state, x, no rows).
  bool swapped = false;
  bool third = false;
  int axis = 1;
  tflite::ActivationFunctionType activation =
      tflite::ActivationFunctionType_NONE;
  LiteRtElementType type = kF32;
  bool is_output = false;
};

// CONCATENATION(state, x) along the rows, in `form`. Gives the op.
LiteRtOpT& Window(Graph& graph, LiteRtTensorT& state, LiteRtTensorT& x,
                  int number = 0, const WindowForm& form = {}) {
  const int rows = Rows(x);
  std::vector<LiteRtTensorT*> inputs = {&state, &x};
  if (form.swapped) {
    std::swap(inputs[0], inputs[1]);
  }
  if (form.third) {
    inputs.push_back(&graph.Input(Numbered("no_rows", number).c_str(),
                                  form.type, {1, 0, kChannels}));
  }
  auto& window = graph.Tensor(Numbered("window", number).c_str(), form.type,
                              {1, kTaps - 1 + rows, kChannels});
  auto& op = graph.Op(kLiteRtOpCodeTflConcatenation, inputs, {&window});
  tflite::ConcatenationOptionsT concatenation;
  concatenation.axis = form.axis;
  concatenation.fused_activation_function = form.activation;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(concatenation));
  litert::internal::SetTflOptions(op, std::move(options));
  if (form.is_output) {
    graph.Output(window);
  }
  return op;
}

// A SLICE of the window `window` from `begin`, into a tensor of `dims` that
// is an output of the graph unless told otherwise. Gives its result.
LiteRtTensorT& WindowState(
    Graph& graph, LiteRtOpT& window, std::vector<int32_t> begin, int number,
    std::vector<int32_t> dims = {1, kTaps - 1, kChannels},
    bool is_output = true, LiteRtElementType type = kF32) {
  auto& out =
      graph.Tensor(Numbered("kv_cache_vstep_c", number).c_str(), type, dims);
  graph.Op(
      kLiteRtOpCodeTflSlice,
      {window.Outputs().front(),
       &graph.Constant(Numbered("begin", number).c_str(), std::move(begin)),
       &graph.Constant(Numbered("size", number).c_str(), dims)},
      {&out});
  if (is_output) {
    graph.Output(out);
  }
  return out;
}

// A graph of a convolution over `rows` rows and a window of its state that
// gives the state after each row but the last.
struct Windowed {
  Graph graph;
  LiteRtTensorT* x = nullptr;
  LiteRtTensorT* state = nullptr;
  LiteRtOpT* conv = nullptr;
  LiteRtOpT* window = nullptr;

  explicit Windowed(int rows, const WindowForm& form = {},
                    bool window_first = false) {
    x = &graph.Input("x", kF32, {1, rows, kChannels});
    state = &ConvState(graph);
    if (window_first) {
      window = &Window(graph, *state, *x, 0, form);
    }
    conv = &Conv(graph, *x, *state);
    if (!window_first) {
      window = &Window(graph, *state, *x, 0, form);
    }
    for (int row = 0; row + 1 < rows; ++row) {
      WindowState(graph, *window, {0, row + 1, 0}, row);
    }
  }
};

TEST(StateReadersTest, AConvolutionAndTheWindowsOfItsStateShareIt) {
  for (int rows : {2, 3, 4}) {
    // A window may come before its convolution.
    for (bool window_first : {false, true}) {
      Windowed windowed(rows, {}, window_first);
      std::vector<LiteRtOp> windows;
      EXPECT_EQ(Classify(*windowed.state, &windows),
                StateReaders::kStateAndWindows)
          << rows << " " << window_first;
      EXPECT_THAT(windows, ElementsAre(windowed.window));
      EXPECT_TRUE(IsStateWindow(
          litert::compiler::Op(LrtGetCompilerContext(), windowed.window),
          View(*windowed.state), View(*windowed.x)));
    }
  }
}

TEST(StateReadersTest, AWindowMayCountItsAxisFromTheEnd) {
  WindowForm form;
  form.axis = -2;
  Windowed windowed(4, form);
  EXPECT_EQ(Classify(*windowed.state), StateReaders::kStateAndWindows);
}

TEST(StateReadersTest, AConvolutionOfAnothersRowsHasItsOwnWindows) {
  // The second convolution reads the rows the first gives; each state has
  // the window of its own convolution's rows.
  Graph graph;
  auto& x = graph.Input("x", kF32, {1, 4, kChannels});
  auto& first_state = ConvState(graph, 0);
  auto& second_state = ConvState(graph, 1);
  auto& first = Conv(graph, x, first_state, 0);
  LiteRtTensorT& first_rows = *first.Outputs().front();
  Conv(graph, first_rows, second_state, 1);
  std::vector<LiteRtOp> want[2];
  int number = 0;
  for (int copy = 0; copy < 2; ++copy) {
    auto& first_window = Window(graph, first_state, x, number);
    WindowState(graph, first_window, {0, 1 + copy, 0}, number++);
    want[0].push_back(&first_window);
    auto& second_window = Window(graph, second_state, first_rows, number);
    WindowState(graph, second_window, {0, 1 + copy, 0}, number++);
    want[1].push_back(&second_window);
  }
  std::vector<LiteRtOp> windows;
  EXPECT_EQ(Classify(first_state, &windows), StateReaders::kStateAndWindows);
  EXPECT_THAT(windows, UnorderedElementsAreArray(want[0]));
  EXPECT_EQ(Classify(second_state, &windows), StateReaders::kStateAndWindows);
  EXPECT_THAT(windows, UnorderedElementsAreArray(want[1]));

  // A window of the other convolution's rows is none of this state's.
  auto& crossed = Window(graph, second_state, x, number);
  WindowState(graph, crossed, {0, 1, 0}, number);
  windows = {&crossed};
  EXPECT_EQ(Classify(second_state, &windows), StateReaders::kOther);
  EXPECT_THAT(windows, ElementsAre(&crossed));
  EXPECT_EQ(Classify(first_state), StateReaders::kStateAndWindows);
}

TEST(StateReadersTest, AWindowOfAnotherFormIsOther) {
  std::vector<WindowForm> forms(6);
  forms[0].swapped = true;
  forms[1].third = true;
  forms[2].axis = 2;
  forms[3].axis = 0;
  forms[4].activation = tflite::ActivationFunctionType_RELU;
  forms[5].is_output = true;
  for (size_t i = 0; i < forms.size(); ++i) {
    Windowed windowed(4, forms[i]);
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther) << i;
  }
}

TEST(StateReadersTest, AWindowWithAReaderThatGivesNoStateIsOther) {
  const std::vector<int32_t> state = {1, kTaps - 1, kChannels};
  {
    // A reader that is no SLICE.
    Windowed windowed(4);
    Reader(windowed.graph, *windowed.window->Outputs().front());
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther);
  }
  {
    // A SLICE with a reader.
    Windowed windowed(4);
    Reader(windowed.graph,
           WindowState(windowed.graph, *windowed.window, {0, 1, 0}, 9));
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther);
  }
  {
    // A SLICE of another shape.
    Windowed windowed(4);
    WindowState(windowed.graph, *windowed.window, {0, 1, 0}, 9,
                {1, kTaps - 2, kChannels});
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther);
  }
  {
    // A SLICE that is no output of the graph.
    Windowed windowed(4);
    WindowState(windowed.graph, *windowed.window, {0, 1, 0}, 9, state,
                /*is_output=*/false);
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther);
  }
  // A SLICE that begins off the rows' axis, before the window or past the
  // state that follows the last row.
  for (const std::vector<int32_t>& begin :
       {std::vector<int32_t>{0, 1, 1}, std::vector<int32_t>{1, 1, 0},
        std::vector<int32_t>{0, -1, 0}, std::vector<int32_t>{0, 5, 0}}) {
    Windowed windowed(4);
    WindowState(windowed.graph, *windowed.window, begin, 9);
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther) << begin[1];
  }
  {
    // The state that follows the last row is a window's too.
    Windowed windowed(4);
    WindowState(windowed.graph, *windowed.window, {0, 4, 0}, 9);
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kStateAndWindows);
  }
  {
    // Standalone IsStateWindow rejects a non-FP32 state and a SLICE reading
    // the window at another operand.
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 4, kChannels});
    auto& state = ConvState(graph, 0, kF16);
    auto& window = Window(graph, state, x);
    EXPECT_FALSE(
        IsStateWindow(litert::compiler::Op(LrtGetCompilerContext(), &window),
                      View(state), View(x)));
  }
  {
    Windowed windowed(4);
    LiteRtTensorT* win = windowed.window->Outputs().front();
    auto& out = windowed.graph.Tensor("bad_size", kF32, state);
    windowed.graph.Op(
        kLiteRtOpCodeTflSlice,
        {win, &windowed.graph.Constant("bad_begin", {0, 1, 0}), win}, {&out});
    windowed.graph.Output(out);
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther);
  }
  {
    // A SLICE whose begin the graph computes.
    Windowed windowed(4);
    auto& out = windowed.graph.Tensor("computed", kF32, state);
    windowed.graph.Op(kLiteRtOpCodeTflSlice,
                      {windowed.window->Outputs().front(),
                       &windowed.graph.Input("begin", kI32, {3}),
                       &windowed.graph.Constant("size", state)},
                      {&out});
    windowed.graph.Output(out);
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther);
  }
}

TEST(StateReadersTest, AConvolutionsStateWithAnotherReaderIsOther) {
  {
    // A reader that is neither convolution nor window.
    Windowed windowed(4);
    Reader(windowed.graph, *windowed.state);
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther);
  }
  {
    // Two convolutions.
    Windowed windowed(4);
    Conv(windowed.graph, *windowed.x, *windowed.state, 1);
    EXPECT_EQ(Classify(*windowed.state), StateReaders::kOther);
  }
  {
    // A convolution that reads the state as another operand.
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 4, kChannels});
    auto& state = ConvState(graph);
    Conv(graph, x, state, 0, /*state_operand=*/2);
    WindowState(graph, Window(graph, state, x), {0, 1, 0}, 0);
    EXPECT_EQ(Classify(state), StateReaders::kOther);
  }
  {
    // Windows without a convolution.
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 4, kChannels});
    auto& state = ConvState(graph);
    WindowState(graph, Window(graph, state, x, 0), {0, 1, 0}, 0);
    WindowState(graph, Window(graph, state, x, 1), {0, 2, 0}, 1);
    EXPECT_EQ(Classify(state), StateReaders::kOther);
  }
  {
    // A window of rows that are not the convolution's.
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 4, kChannels});
    auto& other = graph.Input("other", kF32, {1, 4, kChannels});
    auto& state = ConvState(graph);
    Conv(graph, x, state);
    WindowState(graph, Window(graph, state, other), {0, 1, 0}, 0);
    EXPECT_EQ(Classify(state), StateReaders::kOther);
  }
  {
    // An FP16 state.
    Graph graph;
    auto& x = graph.Input("x", kF16, {1, 4, kChannels});
    auto& state = ConvState(graph, 0, kF16);
    Conv(graph, x, state);
    WindowForm form;
    form.type = kF16;
    WindowState(graph, Window(graph, state, x, 0, form), {0, 1, 0}, 0,
                {1, kTaps - 1, kChannels}, /*is_output=*/true, kF16);
    EXPECT_EQ(Classify(state), StateReaders::kOther);
  }
  {
    // A state that an op of the graph computes.
    Graph graph;
    auto& x = graph.Input("x", kF32, {1, 4, kChannels});
    auto& state = graph.Reshape(ConvState(graph), "state", kF32,
                                {1, kTaps - 1, kChannels}, 0.0f);
    Conv(graph, x, state);
    WindowState(graph, Window(graph, state, x), {0, 1, 0}, 0);
    EXPECT_EQ(Classify(state), StateReaders::kOther);
  }
}

TEST(StateReadersTest, AWindowWithoutAStateToGiveIsStillOne) {
  // Nothing reads the window: the convolution's state is still shared.
  Graph graph;
  auto& x = graph.Input("x", kF32, {1, 4, kChannels});
  auto& state = ConvState(graph);
  Conv(graph, x, state);
  Window(graph, state, x);
  std::vector<LiteRtOp> windows;
  EXPECT_EQ(Classify(state, &windows), StateReaders::kStateAndWindows);
  EXPECT_THAT(windows, SizeIs(1));
}

// The states of `graph` that the selection `island_of` splits.
std::vector<SplitSharedState> Split(
    Graph& graph, const std::unordered_map<LiteRtOp, size_t>& island_of) {
  return SplitSharedStates(
      litert::compiler::Subgraph(LrtGetCompilerContext(), &graph.Get()),
      island_of);
}

TEST(StateReadersTest, TheReadersOfAConvolutionsStateGoTogether) {
  Windowed windowed(4);
  LiteRtOp conv = windowed.conv;
  LiteRtOp window = windowed.window;
  // In one island: not split, wherever the SLICEs of the window are (here,
  // not selected).
  EXPECT_THAT(Split(windowed.graph, {{conv, 0}, {window, 0}}), IsEmpty());
  // An op that is not selected between the two puts them in two islands.
  auto apart = Split(windowed.graph, {{conv, 0}, {window, 1}});
  ASSERT_THAT(apart, SizeIs(1));
  EXPECT_EQ(apart[0].state, windowed.state);
  EXPECT_THAT(apart[0].composites, ElementsAre(conv));
  // A window that is not selected.
  auto alone = Split(windowed.graph, {{conv, 3}});
  ASSERT_THAT(alone, SizeIs(1));
  EXPECT_EQ(alone[0].state, windowed.state);
  EXPECT_THAT(alone[0].composites, ElementsAre(conv));
  // Without its convolution in the selection there is nothing to take out.
  EXPECT_THAT(Split(windowed.graph, {{window, 0}}), IsEmpty());
  EXPECT_THAT(Split(windowed.graph, {}), IsEmpty());
}

TEST(StateReadersTest, TheBlocksOfAStateGoTogether) {
  Blocks blocks(3);
  LiteRtOp first = blocks.blocks[0];
  LiteRtOp second = blocks.blocks[1];
  LiteRtOp third = blocks.blocks[2];
  EXPECT_THAT(Split(blocks.graph, {{first, 2}, {second, 2}, {third, 2}}),
              IsEmpty());
  // One of them not selected: every composite on the state is reported so a
  // later pass over candidates cannot bring it back.
  auto missing = Split(blocks.graph, {{first, 0}, {third, 0}});
  ASSERT_THAT(missing, SizeIs(1));
  EXPECT_EQ(missing[0].state, blocks.state);
  EXPECT_THAT(missing[0].composites,
              UnorderedElementsAre(first, second, third));
  // One of them in another island: all leave.
  auto apart = Split(blocks.graph, {{first, 0}, {second, 0}, {third, 1}});
  ASSERT_THAT(apart, SizeIs(1));
  EXPECT_THAT(apart[0].composites, UnorderedElementsAre(first, second, third));
  EXPECT_THAT(Split(blocks.graph, {}), IsEmpty());
}

TEST(StateReadersTest, OnlyTheSplitStateIsReported) {
  // Two convolutions, each with a window of its state; the second window is
  // in another island than its convolution.
  Graph graph;
  auto& x = graph.Input("x", kF32, {1, 4, kChannels});
  auto& first_state = ConvState(graph, 0);
  auto& second_state = ConvState(graph, 1);
  LiteRtOp first = &Conv(graph, x, first_state, 0);
  LiteRtOp second = &Conv(graph, x, second_state, 1);
  LiteRtOp first_window = &Window(graph, first_state, x, 0);
  LiteRtOp second_window = &Window(graph, second_state, x, 1);
  auto split = Split(
      graph, {{first, 0}, {second, 0}, {first_window, 0}, {second_window, 1}});
  ASSERT_THAT(split, SizeIs(1));
  EXPECT_EQ(split[0].state, &second_state);
  EXPECT_THAT(split[0].composites, ElementsAre(second));
}

TEST(StateReadersTest, AStateWithOneReaderIsNeverSplit) {
  // Nor one whose readers are of no shared form: the plugins do not take
  // their composites.
  Blocks one(1);
  EXPECT_THAT(Split(one.graph, {{one.blocks[0], 0}}), IsEmpty());
  Blocks other(2);
  Reader(other.graph, *other.state);
  EXPECT_THAT(Split(other.graph, {{other.blocks[0], 0}}), IsEmpty());
}

}  // namespace
}  // namespace litert::nvidia
