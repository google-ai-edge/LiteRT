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

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/cache_layout.h"
#include "litert/vendors/nvidia/compiler/quant_attention_test_graph.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace {

class ScopedTestEnv {
 public:
  ScopedTestEnv(const char* name, const char* value) : name_(name) {
    if (const char* prev = std::getenv(name_)) {
      had_previous_ = true;
      previous_ = prev;
    }
    if (value != nullptr) {
      setenv(name_, value, 1);
    } else {
      unsetenv(name_);
    }
  }
  ~ScopedTestEnv() {
    if (had_previous_) {
      setenv(name_, previous_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedTestEnv(const ScopedTestEnv&) = delete;
  ScopedTestEnv& operator=(const ScopedTestEnv&) = delete;

 private:
  const char* name_;
  bool had_previous_ = false;
  std::string previous_;
};

class CompilerAotTest : public testing::Test {
 protected:
  void SetUp() override {
    const char* root = std::getenv("TEST_TMPDIR");
    const std::filesystem::path base_dir =
        (root != nullptr && root[0] != '\0')
            ? std::filesystem::path(root)
            : std::filesystem::temp_directory_path();
    std::string pattern = (base_dir / "nvidia-aot-XXXXXX").string();
    ASSERT_NE(mkdtemp(pattern.data()), nullptr);
    directory_ = pattern;
    source_ = directory_ / "model.bin";
    std::ofstream(source_) << "test model identity";
    // string(): a path's own characters are wide on Windows.
    ASSERT_EQ(setenv("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR",
                     directory_.string().c_str(), 1),
              0);
    ASSERT_EQ(setenv("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH",
                     source_.string().c_str(), 1),
              0);
    LiteRtInterface raw_interface = nullptr;
    ASSERT_EQ(LiteRtCompilerPluginQueryInterface(
                  kLiteRtCompilerPluginInterfaceBasic,
                  {LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_PATCH},
                  &raw_interface),
              kLiteRtStatusOk);
    api_ = static_cast<const LiteRtCompilerPluginInterface_V1*>(raw_interface);
    ASSERT_NE(api_, nullptr);
    ASSERT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin_,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
  }

  void TearDown() override {
    if (plugin_ != nullptr) api_->destroy_compiler_plugin(plugin_);
    unsetenv("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR");
    unsetenv("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH");
    if (!directory_.empty()) std::filesystem::remove_all(directory_);
  }

  LiteRtSubgraphT& AddPartition(LiteRtModelT& model) {
    auto& graph = model.EmplaceSubgraph();
    auto& input = graph.EmplaceTensor();
    input.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {4}));
    graph.Inputs().push_back(&input);
    auto& constant = graph.EmplaceTensor();
    constant.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {4}));
    static const float weights[] = {1, -2, 3, -4};
    SetWeightsFromUnownedBuffer(
        constant.Weights(),
        litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(weights),
                                   sizeof(weights)));
    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {4}));
    graph.Outputs().push_back(&output);
    auto& add = graph.EmplaceOp();
    add.SetOpCode(kLiteRtOpCodeTflAdd);
    tflite::BuiltinOptionsUnion options;
    options.Set(tflite::AddOptionsT{});
    litert::internal::SetTflOptions(add, std::move(options));
    litert::internal::AttachInput(&input, add);
    litert::internal::AttachInput(&constant, add);
    litert::internal::AttachOutput(&output, add);
    return graph;
  }

  // Eight EXP ops in a row over a 64 KiB tensor: one island by size, of an op
  // that the Gated DeltaNet layers' gates use and the gemma4 and safe lists
  // leave out.
  LiteRtSubgraphT& AddExpChain(LiteRtModelT& model) {
    auto& graph = model.EmplaceSubgraph();
    auto* value = &graph.EmplaceTensor();
    value->SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {128, 128}));
    graph.Inputs().push_back(value);
    for (int i = 0; i < 8; ++i) {
      auto& output = graph.EmplaceTensor();
      output.SetType(
          MakeRankedTensorType(kLiteRtElementTypeFloat32, {128, 128}));
      auto& exp = graph.EmplaceOp();
      exp.SetOpCode(kLiteRtOpCodeTflExp);
      tflite::BuiltinOptionsUnion options;
      options.Set(tflite::ExpOptionsT{});
      litert::internal::SetTflOptions(exp, std::move(options));
      litert::internal::AttachInput(value, exp);
      litert::internal::AttachOutput(&output, exp);
      value = &output;
    }
    graph.Outputs().push_back(value);
    return graph;
  }

  // An op of `code` with `options` from `inputs` to a new [128, 128] FP32
  // tensor of `graph`, which it returns.
  LiteRtTensorT* AddOp(LiteRtSubgraphT& graph, LiteRtOpCode code,
                       std::vector<LiteRtTensorT*> inputs,
                       tflite::BuiltinOptionsUnion options) {
    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {128, 128}));
    auto& op = graph.EmplaceOp();
    op.SetOpCode(code);
    litert::internal::SetTflOptions(op, std::move(options));
    for (auto* input : inputs) litert::internal::AttachInput(input, op);
    litert::internal::AttachOutput(&output, op);
    return &output;
  }

  // Qwen 4's PLE gate over a 64 KiB tensor, sigmoid(sign(g) *
  // sqrt(max(abs(g), 1e-6))), then EXPs to eight ops; or with `lone_sign`, a
  // SIGN that is no part of it, then eight EXPs.
  LiteRtSubgraphT& AddSignedRootGate(LiteRtModelT& model, bool lone_sign) {
    auto& graph = model.EmplaceSubgraph();
    auto* g = &graph.EmplaceTensor();
    g->SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {128, 128}));
    graph.Inputs().push_back(g);
    const auto none = [] { return tflite::BuiltinOptionsUnion(); };
    LiteRtTensorT* value = nullptr;
    int exps = 8;
    if (lone_sign) {
      value = AddOp(graph, kLiteRtOpCodeTflSign, {g}, none());
    } else {
      auto& floor = graph.EmplaceTensor();
      floor.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
      static const float kFloor[] = {1e-6f};
      SetWeightsFromUnownedBuffer(
          floor.Weights(),
          litert::BufferRef<uint8_t>(reinterpret_cast<const uint8_t*>(kFloor),
                                     sizeof(kFloor)));
      auto* sign = AddOp(graph, kLiteRtOpCodeTflSign, {g}, none());
      auto* abs = AddOp(graph, kLiteRtOpCodeTflAbs, {g}, none());
      tflite::BuiltinOptionsUnion maximum;
      maximum.Set(tflite::MaximumMinimumOptionsT{});
      auto* floored = AddOp(graph, kLiteRtOpCodeTflMaximum, {abs, &floor},
                            std::move(maximum));
      auto* root = AddOp(graph, kLiteRtOpCodeTflSqrt, {floored}, none());
      tflite::BuiltinOptionsUnion mul;
      mul.Set(tflite::MulOptionsT{});
      auto* product =
          AddOp(graph, kLiteRtOpCodeTflMul, {sign, root}, std::move(mul));
      value = AddOp(graph, kLiteRtOpCodeTflLogistic, {product}, none());
      exps = 2;
    }
    for (int i = 0; i < exps; ++i) {
      tflite::BuiltinOptionsUnion exp;
      exp.Set(tflite::ExpOptionsT{});
      value = AddOp(graph, kLiteRtOpCodeTflExp, {value}, std::move(exp));
    }
    graph.Outputs().push_back(value);
    return graph;
  }

  // A position preamble as a graph with QSA composites holds it
  // (qsa_position_preamble.h), over 16 KiB of positions: their SIGN, a
  // comparison with it, the SELECT between INT32 tensors by that comparison,
  // a RESHAPE, the GATHER of the rows it names of a constant table, then
  // eight EXPs over the 128 KiB of rows. `composite` names a composite op at
  // the graph's start, nullptr for a graph without one.
  void AddPositionPreamble(litert::nvidia::quant_test::Graph& graph,
                           const char* composite) {
    constexpr int kSteps = 4096;
    constexpr int kRows = 64;
    constexpr int kWidth = 8;
    const auto f32 = kLiteRtElementTypeFloat32;
    const auto i32 = kLiteRtElementTypeInt32;
    auto& positions = graph.Input("positions", i32, {1, kSteps});
    auto& others = graph.Input("others", i32, {1, kSteps});
    if (composite != nullptr) {
      auto& x = graph.Input("x", f32, {1, kSteps});
      auto& y = graph.Tensor("y", f32, {1, kSteps});
      graph.Composite(composite, [](flexbuffers::Builder*) {}, {&x}, {&y});
      graph.Output(y);
    }
    auto& signs = graph.Tensor("signs", i32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflSign, {&positions}, {&signs});
    auto& not_positive =
        graph.Tensor("not_positive", kLiteRtElementTypeBool, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflNotEqual, {&signs, &graph.Constant("one", {1})},
             {&not_positive});
    auto& picked = graph.Tensor("picked", i32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflSelect, {&not_positive, &others, &positions},
             {&picked});
    auto& indices = graph.Tensor("indices", i32, {kSteps});
    graph.Op(kLiteRtOpCodeTflReshape, {&picked}, {&indices});
    auto& table = graph.Zeros("table", f32, {kRows, kWidth},
                              kRows * kWidth * sizeof(float));
    auto* value = &graph.Tensor("rows", f32, {kSteps, kWidth});
    auto& gather =
        graph.Op(kLiteRtOpCodeTflGather, {&table, &indices}, {value});
    tflite::GatherOptionsT gather_options;
    gather_options.axis = 0;
    gather_options.batch_dims = 0;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(gather_options));
    litert::internal::SetTflOptions(gather, std::move(options));
    for (int i = 0; i < 8; ++i) {
      auto& next = graph.Tensor("exp", f32, {kSteps, kWidth});
      auto& exp = graph.Op(kLiteRtOpCodeTflExp, {value}, {&next});
      tflite::BuiltinOptionsUnion exp_options;
      exp_options.Set(tflite::ExpOptionsT{});
      litert::internal::SetTflOptions(exp, std::move(exp_options));
      value = &next;
    }
    graph.Output(*value);
  }

  // Two convolutions whose states windows of their rows also read, as a graph
  // that gives the state after each of its rows holds them. Returns the two
  // convolution ops.
  //   kTogether:   both convolutions and their windows in one island.
  //   kSplitFirst: a policy-skipped SIGN separates the first convolution from
  //                its window, while the second sits with its window.
  //   kCascade:    the first convolution sits between the second convolution
  //                and the second window, so dropping the first splits the
  //                second on the next pass.
  enum class RowStatesLayout { kTogether, kSplitFirst, kCascade };
  std::pair<LiteRtOp, LiteRtOp> AddRowStates(
      litert::nvidia::quant_test::Graph& graph, RowStatesLayout layout) {
    constexpr int kRows = 16;
    constexpr int kChannels = 384;
    constexpr int kTaps = 4;
    const auto f32 = kLiteRtElementTypeFloat32;
    const std::vector<int32_t> rows_dims = {1, kRows, kChannels};
    const std::vector<int32_t> state_dims = {1, kTaps - 1, kChannels};
    const auto exps = [&](LiteRtTensorT* value, const std::string& tag) {
      for (int i = 0; i < 8; ++i) {
        auto& next = graph.Tensor(
            ("exp_" + tag + "_" + std::to_string(i)).c_str(), f32, rows_dims);
        auto& exp = graph.Op(kLiteRtOpCodeTflExp, {value}, {&next});
        tflite::BuiltinOptionsUnion exp_options;
        exp_options.Set(tflite::ExpOptionsT{});
        litert::internal::SetTflOptions(exp, std::move(exp_options));
        value = &next;
      }
      return value;
    };
    const auto add_conv = [&](LiteRtTensorT* rows, LiteRtTensorT& state,
                              const std::string& tag,
                              LiteRtTensorT** out_rows) -> LiteRtOp {
      auto& taps =
          graph.Zeros(("taps_" + tag).c_str(), f32, {1, kTaps, kChannels},
                      kTaps * kChannels * sizeof(float));
      auto& convolved =
          graph.Tensor(("convolved_" + tag).c_str(), f32, rows_dims);
      auto& state_out =
          graph.Tensor(("kv_cache_c_" + tag + "_out").c_str(), f32, state_dims);
      auto& op =
          graph.Composite("odml.short_conv_step",
                          [](flexbuffers::Builder* attributes) {
                            attributes->Int("conv_L_cache", kTaps);
                            attributes->Bool("is_gated", false);
                          },
                          {rows, &state, &taps}, {&convolved, &state_out});
      graph.Output(state_out);
      *out_rows = &convolved;
      return &op;
    };
    const auto add_window = [&](LiteRtTensorT& state, LiteRtTensorT* rows,
                                const std::string& tag) {
      auto& window = graph.Tensor(("window_" + tag).c_str(), f32,
                                  {1, kTaps - 1 + kRows, kChannels});
      auto& concatenate =
          graph.Op(kLiteRtOpCodeTflConcatenation, {&state, rows}, {&window});
      tflite::ConcatenationOptionsT concatenation;
      concatenation.axis = 1;
      tflite::BuiltinOptionsUnion options;
      options.Set(std::move(concatenation));
      litert::internal::SetTflOptions(concatenate, std::move(options));
      for (int row = 0; row < 2; ++row) {
        const std::string suffix = tag + "_" + std::to_string(row);
        auto& row_state =
            graph.Tensor(("kv_cache_vstep" + suffix).c_str(), f32, state_dims);
        graph.Op(kLiteRtOpCodeTflSlice,
                 {&window,
                  &graph.Constant(("begin_" + suffix).c_str(), {0, row + 1, 0}),
                  &graph.Constant(("size_" + suffix).c_str(), state_dims)},
                 {&row_state});
        graph.Output(row_state);
      }
    };
    const auto add_sign = [&]() {
      const auto i32 = kLiteRtElementTypeInt32;
      auto& positions = graph.Input("positions", i32, {1, kRows});
      auto& signs = graph.Tensor("signs", i32, {1, kRows});
      graph.Op(kLiteRtOpCodeTflSign, {&positions}, {&signs});
      graph.Output(signs);
    };

    LiteRtTensorT* rows = exps(&graph.Input("x", f32, rows_dims), "in");
    auto& state0 = graph.Input("kv_cache_c_0", f32, state_dims);
    auto& state1 = graph.Input("kv_cache_c_1", f32, state_dims);
    LiteRtTensorT* y0 = nullptr;
    LiteRtTensorT* y1 = nullptr;
    if (layout == RowStatesLayout::kCascade) {
      LiteRtOp conv1 = add_conv(rows, state1, "1", &y1);
      LiteRtOp conv0 = add_conv(rows, state0, "0", &y0);
      add_window(state1, rows, "1");
      graph.Output(*exps(y1, "mid"));
      add_sign();
      add_window(state0, rows, "0");
      graph.Output(*exps(y0, "out"));
      return {conv0, conv1};
    }
    LiteRtOp conv0 = add_conv(rows, state0, "0", &y0);
    if (layout == RowStatesLayout::kSplitFirst) {
      add_sign();
    }
    add_window(state0, rows, "0");
    LiteRtOp conv1 = add_conv(y0, state1, "1", &y1);
    add_window(state1, y0, "1");
    graph.Output(*exps(y1, "out"));
    return {conv0, conv1};
  }

  // The set of ops a partition of `graph` selects under `policy` (nullptr:
  // unset).
  std::unordered_set<LiteRtOp> SelectedOpSet(LiteRtSubgraphT& graph,
                                             const char* policy) {
    if (policy == nullptr) {
      unsetenv("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY");
    } else {
      setenv("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY", policy, 1);
    }
    LiteRtOpListT selected;
    EXPECT_EQ(api_->compiler_plugin_partition(plugin_, /*soc_model=*/nullptr,
                                              &graph, &selected),
              kLiteRtStatusOk);
    unsetenv("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY");
    std::unordered_set<LiteRtOp> ops;
    for (const auto& entry : selected.Values()) {
      ops.insert(entry.first);
    }
    return ops;
  }

  // The ops a partition of `graph` selects under `policy` (nullptr: unset).
  size_t SelectedOps(LiteRtSubgraphT& graph, const char* policy) {
    return SelectedOpSet(graph, policy).size();
  }

  size_t CountFilesWithPrefix(const std::string& prefix) const {
    size_t count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(directory_)) {
      if (entry.path().filename().string().find(prefix) == 0) ++count;
    }
    return count;
  }

  LiteRtCompilerPlugin CreateWithReadOnlyInputs(
      std::vector<std::string> names,
      LiteRtStatus expected_status = kLiteRtStatusOk) {
    std::vector<const char*> pointers;
    for (const auto& name : names) pointers.push_back(name.c_str());
    LiteRtNvidiaReadOnlyValueCacheOptions payload{
        static_cast<uint32_t>(pointers.size()), pointers.data()};
    LiteRtOptions options = nullptr;
    EXPECT_EQ(LiteRtCreateOptions(&options), kLiteRtStatusOk);
    if (options == nullptr) return nullptr;
    LiteRtOpaqueOptions opaque = nullptr;
    EXPECT_EQ(LiteRtCreateOpaqueOptions(
                  LITERT_NVIDIA_READ_ONLY_VALUE_CACHE_OPTIONS_ID, &payload,
                  /*payload_destructor=*/[](void*) {}, &opaque),
              kLiteRtStatusOk);
    if (opaque == nullptr) {
      LiteRtDestroyOptions(options);
      return nullptr;
    }
    EXPECT_EQ(LiteRtSetOpaqueOptionsHash(
                  opaque, litert::nvidia::HashReadOnlyValueCacheOptions),
              kLiteRtStatusOk);
    EXPECT_EQ(LiteRtAddOpaqueOptions(options, opaque), kLiteRtStatusOk);
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, options),
              expected_status);
    LiteRtDestroyOptions(options);
    // The returned plugin must own its copy after these names/pointers and
    // the opaque payload go out of scope.
    return plugin;
  }

  const LiteRtCompilerPluginInterface_V1* api_ = nullptr;
  LiteRtCompilerPlugin plugin_ = nullptr;
  std::filesystem::path directory_;
  std::filesystem::path source_;
};

TEST_F(CompilerAotTest, PersistsCompletedShardBeforeLaterCompilationFailure) {
  LiteRtModelT model;
  AddPartition(model);
  auto& invalid = model.EmplaceSubgraph();
  invalid.EmplaceOp().SetOpCode(kLiteRtOpCodeTflCustom);
  LiteRtCompiledResult result = nullptr;
  EXPECT_NE(api_->compiler_plugin_compile(plugin_, nullptr, &model, &result),
            kLiteRtStatusOk);
  EXPECT_EQ(result, nullptr);
  // Each shard is published before the next partition builds. A failure
  // must never publish a manifest claiming that the model is complete.
  EXPECT_EQ(CountFilesWithPrefix("tensorrt_aot_v"), 1);
  EXPECT_EQ(CountFilesWithPrefix("tensorrt_aot_index_"), 0);
}

TEST_F(CompilerAotTest, ProducesIndependentShardsAndReusesCompleteManifest) {
  LiteRtModelT model;
  AddPartition(model);
  AddPartition(model);
  std::vector<std::vector<uint8_t>> first_locators;
  for (int run = 0; run < 2; ++run) {
    LiteRtCompiledResult raw_result = nullptr;
    ASSERT_EQ(
        api_->compiler_plugin_compile(plugin_, nullptr, &model, &raw_result),
        kLiteRtStatusOk);
    std::unique_ptr<LiteRtCompiledResultT, LiteRtDestroyCompiledResultT> result(
        raw_result, api_->destroy_compiled_result);
    LiteRtParamIndex modules = 0;
    ASSERT_EQ(api_->get_compiled_result_num_byte_code(result.get(), &modules),
              kLiteRtStatusOk);
    ASSERT_EQ(modules, 2);
    for (LiteRtParamIndex i = 0; i < modules; ++i) {
      const void* data = nullptr;
      size_t size = 0;
      ASSERT_EQ(
          api_->get_compiled_result_byte_code(result.get(), i, &data, &size),
          kLiteRtStatusOk);
      const auto* bytes = static_cast<const uint8_t*>(data);
      std::vector<uint8_t> locator_bytes(bytes, bytes + size);
      // Padded, from the compilation as from the index, whatever the length
      // of the cache directory's path.
      EXPECT_EQ(size % litert::nvidia::kTensorRtAotLocatorAlignment, 0u);
      if (run == 0)
        first_locators.push_back(locator_bytes);
      else
        EXPECT_EQ(locator_bytes, first_locators[i]);
      auto locator = litert::nvidia::TryParseTensorRtAotLocator(bytes, size);
      ASSERT_TRUE(locator.HasValue());
      ASSERT_TRUE(locator->has_value());
      std::ifstream file((*locator)->path, std::ios::binary);
      std::vector<uint8_t> artifact((std::istreambuf_iterator<char>(file)), {});
      const std::string function = "tensorrt_partition_" + std::to_string(i);
      auto parsed = litert::nvidia::ParseTensorRtBytecode(
          artifact.data(), artifact.size(), function.c_str());
      ASSERT_TRUE(parsed.HasValue());
      EXPECT_EQ(parsed->function_name, function);
      EXPECT_FALSE(parsed->engine_size == 0);
      EXPECT_FALSE(parsed->refit_weights.empty());
      auto other = litert::nvidia::ParseTensorRtBytecode(
          artifact.data(), artifact.size(), "tensorrt_partition_999");
      EXPECT_FALSE(other.HasValue());
    }
    EXPECT_EQ(CountFilesWithPrefix("tensorrt_aot_index_"), 1);
  }
}

// The modules of `result`, in order.
std::vector<std::vector<uint8_t>> Modules(
    const LiteRtCompilerPluginInterface_V1& api, LiteRtCompiledResult result) {
  std::vector<std::vector<uint8_t>> modules;
  LiteRtParamIndex count = 0;
  EXPECT_EQ(api.get_compiled_result_num_byte_code(result, &count),
            kLiteRtStatusOk);
  for (LiteRtParamIndex i = 0; i < count; ++i) {
    const void* data = nullptr;
    size_t size = 0;
    EXPECT_EQ(api.get_compiled_result_byte_code(result, i, &data, &size),
              kLiteRtStatusOk);
    const auto* bytes = static_cast<const uint8_t*>(data);
    modules.emplace_back(bytes, bytes + size);
  }
  return modules;
}

// A subgraph no engine can be built from, as a helper behind the partitions.
void AddUncompilableHelper(LiteRtModelT& model) {
  model.EmplaceSubgraph().EmplaceOp().SetOpCode(kLiteRtOpCodeTflCustom);
}

TEST_F(CompilerAotTest, HelperAwareCompileBuildsOneCallPerEntryAndNoHelper) {
  ASSERT_NE(api_->compiler_plugin_compile_v2, nullptr);
  LiteRtModelT model;
  AddPartition(model);
  AddPartition(model);
  AddUncompilableHelper(model);
  AddUncompilableHelper(model);
  LiteRtCompiledResult raw_result = nullptr;
  ASSERT_EQ(
      api_->compiler_plugin_compile_v2(plugin_, /*soc_model=*/nullptr, &model,
                                       /*num_entry_subgraphs=*/2, &raw_result),
      kLiteRtStatusOk);
  std::unique_ptr<LiteRtCompiledResultT, LiteRtDestroyCompiledResultT> result(
      raw_result, api_->destroy_compiled_result);
  LiteRtParamIndex calls = 0;
  ASSERT_EQ(api_->get_num_compiled_result_calls(result.get(), &calls),
            kLiteRtStatusOk);
  ASSERT_EQ(calls, 2);
  for (LiteRtParamIndex i = 0; i < calls; ++i) {
    const void* call_info = nullptr;
    size_t call_info_size = 0;
    LiteRtParamIndex module = 0;
    ASSERT_EQ(api_->get_compiled_result_call_info(result.get(), i, &call_info,
                                                  &call_info_size, &module),
              kLiteRtStatusOk);
    // The call's name, with or without its terminator.
    const std::string name(static_cast<const char*>(call_info), call_info_size);
    EXPECT_STREQ(name.c_str(),
                 ("tensorrt_partition_" + std::to_string(i)).c_str());
    EXPECT_EQ(module, i);
  }
  EXPECT_EQ(Modules(*api_, result.get()).size(), 2u);
  // A shard per entry and an index for the model.
  EXPECT_EQ(CountFilesWithPrefix("tensorrt_aot_v"), 2);
  EXPECT_EQ(CountFilesWithPrefix("tensorrt_aot_index_"), 1);
}

TEST_F(CompilerAotTest, HelperAwareCompileKeysTheCacheByTheEntriesAlone) {
  // The entries compiled without helpers, then with helpers behind them: the
  // second compilation finds the first one's index and gives its modules.
  LiteRtModelT entries_only;
  AddPartition(entries_only);
  AddPartition(entries_only);
  LiteRtCompiledResult raw_first = nullptr;
  ASSERT_EQ(api_->compiler_plugin_compile(plugin_, /*soc_model=*/nullptr,
                                          &entries_only, &raw_first),
            kLiteRtStatusOk);
  std::unique_ptr<LiteRtCompiledResultT, LiteRtDestroyCompiledResultT> first(
      raw_first, api_->destroy_compiled_result);
  ASSERT_EQ(CountFilesWithPrefix("tensorrt_aot_index_"), 1);

  LiteRtModelT with_helpers;
  AddPartition(with_helpers);
  AddPartition(with_helpers);
  AddUncompilableHelper(with_helpers);
  LiteRtCompiledResult raw_second = nullptr;
  ASSERT_EQ(api_->compiler_plugin_compile_v2(
                plugin_, /*soc_model=*/nullptr, &with_helpers,
                /*num_entry_subgraphs=*/2, &raw_second),
            kLiteRtStatusOk);
  std::unique_ptr<LiteRtCompiledResultT, LiteRtDestroyCompiledResultT> second(
      raw_second, api_->destroy_compiled_result);
  EXPECT_EQ(CountFilesWithPrefix("tensorrt_aot_index_"), 1);
  EXPECT_EQ(Modules(*api_, second.get()), Modules(*api_, first.get()));
}

TEST_F(CompilerAotTest, HelperAwareCompileRejectsMoreEntriesThanSubgraphs) {
  LiteRtModelT model;
  AddPartition(model);
  LiteRtCompiledResult result = nullptr;
  EXPECT_EQ(
      api_->compiler_plugin_compile_v2(plugin_, /*soc_model=*/nullptr, &model,
                                       /*num_entry_subgraphs=*/2, &result),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(result, nullptr);
}

TEST_F(CompilerAotTest, TheHelperAwareCompileSwitchWithholdsTheEntryPoint) {
  const auto query = [] {
    LiteRtInterface raw_interface = nullptr;
    EXPECT_EQ(LiteRtCompilerPluginQueryInterface(
                  kLiteRtCompilerPluginInterfaceBasic,
                  {LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_PATCH},
                  &raw_interface),
              kLiteRtStatusOk);
    return static_cast<const LiteRtCompilerPluginInterface_V1*>(raw_interface);
  };
  const LiteRtCompilerPluginInterface_V1* with = query();
  ASSERT_NE(with, nullptr);
  EXPECT_NE(with->compiler_plugin_compile_v2, nullptr);
  EXPECT_NE(with->compiler_plugin_compile, nullptr);
  EXPECT_NE(with->compiler_plugin_partition_v2, nullptr);
  {
    const ScopedTestEnv off("LITERT_NVIDIA_TENSORRT_COMPILE_V2", "0");
    const LiteRtCompilerPluginInterface_V1* without = query();
    ASSERT_NE(without, nullptr);
    EXPECT_EQ(without->compiler_plugin_compile_v2, nullptr);
    // Everything else as with it.
    EXPECT_EQ(without->compiler_plugin_compile, with->compiler_plugin_compile);
    EXPECT_EQ(without->compiler_plugin_partition_v2,
              with->compiler_plugin_partition_v2);
    EXPECT_EQ(without->abi_header.struct_size, with->abi_header.struct_size);
  }
  EXPECT_NE(query()->compiler_plugin_compile_v2, nullptr);
}

// The patch embedding of a vision transformer (patch_embedding.h), a CONV_2D
// over non-overlapping patches of a graph input, joins the ops behind it in
// one island. Any other CONV_2D stays on the CPU, as all of them do under the
// named lists.
TEST_F(CompilerAotTest, DefaultPolicyTakesThePatchEmbeddingConvolution) {
  using litert::nvidia::quant_test::Graph;
  constexpr auto f32 = kLiteRtElementTypeFloat32;
  constexpr int kSide = 64;
  constexpr int kKernel = 8;
  constexpr int kChannels = 128;
  // image [1, 64, 64, 3] -> CONV_2D of 8 x 8 windows `stride` apart -> eight
  // EXPs (an island on their own).
  const auto build = [&](Graph& graph, int stride) {
    const int out_side = (kSide - kKernel) / stride + 1;
    auto& image = graph.Input("image", f32, {1, kSide, kSide, 3});
    auto& filter =
        graph.Zeros("filter", f32, {kChannels, kKernel, kKernel, 3},
                    kChannels * kKernel * kKernel * 3 * sizeof(float));
    auto& bias =
        graph.Zeros("bias", f32, {kChannels}, kChannels * sizeof(float));
    auto* value =
        &graph.Tensor("patches", f32, {1, out_side, out_side, kChannels});
    auto& conv =
        graph.Op(kLiteRtOpCodeTflConv2d, {&image, &filter, &bias}, {value});
    tflite::Conv2DOptionsT conv_options;
    conv_options.padding = tflite::Padding_VALID;
    conv_options.stride_h = stride;
    conv_options.stride_w = stride;
    conv_options.dilation_h_factor = 1;
    conv_options.dilation_w_factor = 1;
    conv_options.fused_activation_function =
        tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion conv_holder;
    conv_holder.Set(std::move(conv_options));
    litert::internal::SetTflOptions(conv, std::move(conv_holder));
    for (int i = 0; i < 8; ++i) {
      auto& next = graph.Tensor("exp", f32, {1, out_side, out_side, kChannels});
      auto& exp = graph.Op(kLiteRtOpCodeTflExp, {value}, {&next});
      tflite::BuiltinOptionsUnion exp_holder;
      exp_holder.Set(tflite::ExpOptionsT{});
      litert::internal::SetTflOptions(exp, std::move(exp_holder));
      value = &next;
    }
    graph.Output(*value);
  };
  {
    Graph graph;
    build(graph, /*stride=*/kKernel);
    // The CONV_2D and the eight EXPs.
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 9);
    EXPECT_EQ(SelectedOps(graph.Get(), "all"), 9);
    // Not under the named lists, nor when told to leave it on the CPU.
    EXPECT_EQ(SelectedOps(graph.Get(), "qwen3_5"), 8);
    EXPECT_EQ(SelectedOps(graph.Get(), "gemma4"), 0);
    const ScopedTestEnv disable_conv("LITERT_NVIDIA_TENSORRT_DISABLE_OPS",
                                     "conv_2d");
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8);
  }
  {
    // Overlapping windows: not a patch embedding.
    Graph graph;
    build(graph, /*stride=*/kKernel / 2);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8);
    EXPECT_EQ(SelectedOps(graph.Get(), "all"), 9);
  }
}

TEST_F(CompilerAotTest, DefaultPolicyTakesTheValidatedLlmOps) {
  LiteRtModelT model;
  auto& graph = AddExpChain(model);
  EXPECT_EQ(SelectedOps(graph, /*policy=*/nullptr), 8);
  EXPECT_EQ(SelectedOps(graph, "qwen3_5"), 8);
  EXPECT_EQ(SelectedOps(graph, "gemma4"), 0);
  EXPECT_EQ(SelectedOps(graph, "safe"), 0);
  EXPECT_EQ(SelectedOps(graph, "unknown"), 0);
}

// SIGN, ABS and SQRT only as Qwen 4's PLE gate: the Gemma 4 vision encoders'
// integer SIGN ops are covered separately below.
TEST_F(CompilerAotTest, DefaultPolicyTakesSignOnlyInThePleGate) {
  LiteRtModelT gate_model;
  EXPECT_EQ(SelectedOps(AddSignedRootGate(gate_model, /*lone_sign=*/false),
                        /*policy=*/nullptr),
            8);
  LiteRtModelT sign_model;
  EXPECT_EQ(SelectedOps(AddSignedRootGate(sign_model, /*lone_sign=*/true),
                        /*policy=*/nullptr),
            8);  // the EXPs, not the SIGN
}

// The ABS of a hat weight (hat_weights.h) joins the ops around it in one
// island: on the CPU it cuts the two ops between the weights of two axes off
// from the rest, an island too small to keep. Any other ABS stays on the CPU.
TEST_F(CompilerAotTest, DefaultPolicyTakesAbsInHatWeights) {
  const auto f32 = kLiteRtElementTypeFloat32;
  const auto none = [] { return tflite::BuiltinOptionsUnion(); };
  // Eight EXPs in a row from `value`: an island by size.
  const auto exps = [&](LiteRtSubgraphT& graph, LiteRtTensorT* value) {
    for (int i = 0; i < 8; ++i) {
      tflite::BuiltinOptionsUnion exp;
      exp.Set(tflite::ExpOptionsT{});
      value = AddOp(graph, kLiteRtOpCodeTflExp, {value}, std::move(exp));
    }
    return value;
  };
  // A constant of `dims`, of the bytes at `data`.
  const auto constant = [&](LiteRtSubgraphT& graph, std::vector<int32_t> dims,
                            const float* data, size_t bytes) {
    auto& tensor = graph.EmplaceTensor();
    tensor.SetType(MakeRankedTensorType(f32, std::move(dims)));
    SetWeightsFromUnownedBuffer(
        tensor.Weights(), litert::BufferRef<uint8_t>(
                              reinterpret_cast<const uint8_t*>(data), bytes));
    return &tensor;
  };

  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto* x = &graph.EmplaceTensor();
  x->SetType(MakeRankedTensorType(f32, {128, 128}));
  graph.Inputs().push_back(x);
  static const float kGrid[128] = {};
  static const float kOne[] = {1.0f};
  auto* grid = constant(graph, {1, 128}, kGrid, sizeof(kGrid));
  auto* one = constant(graph, {1}, kOne, sizeof(kOne));
  const auto sub = [&](LiteRtTensorT* lhs, LiteRtTensorT* rhs, bool relu) {
    tflite::SubOptionsT sub_options;
    sub_options.fused_activation_function =
        relu ? tflite::ActivationFunctionType_RELU
             : tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(sub_options));
    return AddOp(graph, kLiteRtOpCodeTflSub, {lhs, rhs}, std::move(options));
  };
  // The hat weights of one axis: relu(one - abs(sources - grid)).
  const auto hat = [&](LiteRtTensorT* sources) {
    auto* distance = sub(sources, grid, /*relu=*/false);
    auto* magnitude = AddOp(graph, kLiteRtOpCodeTflAbs, {distance}, none());
    return sub(one, magnitude, /*relu=*/true);
  };
  auto* sources = exps(graph, x);
  auto* weight_h = hat(sources);
  auto* weight_w = hat(sources);
  tflite::BuiltinOptionsUnion mul;
  mul.Set(tflite::MulOptionsT{});
  auto* weights =
      AddOp(graph, kLiteRtOpCodeTflMul, {weight_h, weight_w}, std::move(mul));
  graph.Outputs().push_back(exps(graph, weights));
  // 8 EXPs, 3 ops for each axis, the MUL and 8 EXPs in one island. Without
  // the two ABS ops 19 are left: the hat of the first axis and the difference
  // of the second are an island of two between them, which is dropped.
  EXPECT_EQ(SelectedOps(graph, /*policy=*/nullptr), 23);
  EXPECT_EQ(SelectedOps(graph, "qwen3_5"), 23);
  EXPECT_EQ(SelectedOps(graph, "gemma4"), 0);
  EXPECT_EQ(SelectedOps(graph, "safe"), 0);
  {
    ScopedTestEnv disable_abs("LITERT_NVIDIA_TENSORRT_DISABLE_OPS", "abs");
    EXPECT_EQ(SelectedOps(graph, /*policy=*/nullptr), 19);
  }

  // An ABS that is no part of a hat weight: the EXPs on its two sides.
  LiteRtModelT lone_model;
  auto& lone = lone_model.EmplaceSubgraph();
  auto* y = &lone.EmplaceTensor();
  y->SetType(MakeRankedTensorType(f32, {128, 128}));
  lone.Inputs().push_back(y);
  auto* magnitude = AddOp(lone, kLiteRtOpCodeTflAbs, {exps(lone, y)}, none());
  lone.Outputs().push_back(exps(lone, magnitude));
  EXPECT_EQ(SelectedOps(lone, /*policy=*/nullptr), 16);
}

// A patch-position signature with a feature output large enough to clear
// the small-island filter. Return the ops listed even without the vision gate.
std::unordered_set<LiteRtOp> AddVisionPooler(
    litert::nvidia::quant_test::Graph& graph, const char* images_name,
    const char* positions_name) {
  const auto f32 = kLiteRtElementTypeFloat32;
  const auto i32 = kLiteRtElementTypeInt32;
  const auto b = kLiteRtElementTypeBool;
  auto& images = graph.Input(images_name, f32, {1, 128, 32});
  auto& xy = graph.Input(positions_name, i32, {1, 128, 2});
  auto& signs = graph.Tensor("signs", i32, {1, 128, 2});
  graph.Op(kLiteRtOpCodeTflSign, {&xy}, {&signs});
  auto& negative = graph.Tensor("negative", b, {1, 128, 2});
  auto& compare =
      graph.Op(kLiteRtOpCodeTflEqual,
               {&signs, &graph.Constant("minus_one", {-1})}, {&negative});
  auto& chosen = graph.Tensor("chosen", i32, {1, 128, 2});
  graph.Op(kLiteRtOpCodeTflSelect, {&negative, &signs, &xy}, {&chosen});
  auto& padded = graph.Tensor("padded", b, {1, 128, 2});
  auto& equal = graph.Op(kLiteRtOpCodeTflEqual,
                         {&chosen, &graph.Constant("pad", {-1})}, {&padded});
  auto& valid = graph.Tensor("valid", b, {1, 128, 2});
  graph.Op(kLiteRtOpCodeTflLogicalNot, {&padded}, {&valid});
  auto& any = graph.Tensor("any", b, {1, 128, 1});
  auto& reduce = graph.Op(kLiteRtOpCodeTflReduceAny,
                          {&valid, &graph.Constant("axis", {-1})}, {&any});
  tflite::ReducerOptionsT reducer;
  reducer.keep_dims = true;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(reducer));
  litert::internal::SetTflOptions(reduce, std::move(options));
  auto& padding = graph.Tensor("padding", b, {1, 128, 1});
  graph.Op(kLiteRtOpCodeTflLogicalNot, {&any}, {&padding});
  auto& mask = graph.Tensor("mask", b, {1, 128, 1});
  graph.Op(kLiteRtOpCodeTflLogicalNot, {&padding}, {&mask});
  auto& features = graph.Tensor("features", f32, {1, 128, 32});
  auto& select =
      graph.Op(kLiteRtOpCodeTflSelectV2,
               {&mask, &images, &graph.Zeros("zero", f32, {}, 4)}, {&features});
  graph.Output(features);
  graph.Output(mask);
  return {&compare, &equal, &select};
}

TEST_F(CompilerAotTest, DefaultPolicyTakesTheVisionPoolerInOneIsland) {
  ScopedTestEnv policy("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY", nullptr);
  litert::nvidia::quant_test::Graph graph;
  AddVisionPooler(graph, "vision_8_images", "vision_8_positions_xy");
  LiteRtOpListT selected;
  ASSERT_EQ(api_->compiler_plugin_partition(plugin_, /*soc_model=*/nullptr,
                                            &graph.Get(), &selected),
            kLiteRtStatusOk);
  const auto entries = selected.Values();
  const auto ops = graph.Get().Ops();
  ASSERT_EQ(entries.size(), ops.size());
  ASSERT_FALSE(entries.empty());
  for (size_t i = 0; i < ops.size(); ++i) {
    EXPECT_EQ(entries[i].first, ops[i]) << i;
    EXPECT_EQ(entries[i].second, entries.front().second) << i;
  }
}

TEST_F(CompilerAotTest, VisionPoolerRequiresTheSignatureAndDefaultPolicy) {
  // Inspect the policy itself: do not let a tiny island hide an extra op.
  ScopedTestEnv filter("LITERT_NVIDIA_TENSORRT_FILTER_SMALL_PARTITIONS", "0");
  litert::nvidia::quant_test::Graph other;
  const auto ordinary = AddVisionPooler(other, "x", "ids");
  EXPECT_EQ(SelectedOpSet(other.Get(), nullptr), ordinary);

  litert::nvidia::quant_test::Graph vision;
  const auto listed = AddVisionPooler(vision, "images", "positions_xy");
  EXPECT_EQ(SelectedOpSet(vision.Get(), "gemma4"), listed);
  EXPECT_EQ(SelectedOpSet(vision.Get(), "qwen3_5"), listed);
  {
    ScopedTestEnv disable("LITERT_NVIDIA_TENSORRT_DISABLE_OPS",
                          "logical_not,reduce_any,select,sign");
    EXPECT_EQ(SelectedOpSet(vision.Get(), nullptr), listed);
  }
  {
    ScopedTestEnv enable("LITERT_NVIDIA_TENSORRT_ENABLE_OPS", "select_v2");
    const std::unordered_set<LiteRtOp> only_select = {
        vision.Get().Ops().back()};
    EXPECT_EQ(SelectedOpSet(vision.Get(), nullptr), only_select);
  }
  vision.Input("vit_positions", kLiteRtElementTypeInt32, {1, 128});
  EXPECT_EQ(SelectedOpSet(vision.Get(), nullptr), listed);
}

// The position preamble of a graph with QSA composites runs in the engine:
// the table lookup and the SELECT and SIGN of its integer arithmetic join the
// ops around them in one island.
TEST_F(CompilerAotTest, DefaultPolicyTakesThePositionPreambleOfQsaGraphs) {
  using litert::nvidia::quant_test::Graph;
  for (const char* composite :
       {"odml.qsa_indexer_update", "odml.sparse_sdpa_transposed"}) {
    Graph graph;
    AddPositionPreamble(graph, composite);
    // SIGN, NOT_EQUAL, SELECT, RESHAPE, GATHER and the eight EXPs.
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 13) << composite;
    // Not under the named lists, nor when told to leave it on the CPU: the
    // EXPs alone, the comparison and the RESHAPE being islands of one op.
    EXPECT_EQ(SelectedOps(graph.Get(), "qwen3_5"), 8) << composite;
    EXPECT_EQ(SelectedOps(graph.Get(), "gemma4"), 0) << composite;
    ASSERT_EQ(setenv("LITERT_NVIDIA_TENSORRT_ENGINE_POSITION_PREAMBLE", "0", 1),
              0);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8) << composite;
    ASSERT_EQ(unsetenv("LITERT_NVIDIA_TENSORRT_ENGINE_POSITION_PREAMBLE"), 0);
  }
  // Graphs without a QSA composite: none at all, and another model's, which
  // the plugin takes but which is an island of one op before the SIGN.
  for (const char* composite :
       {static_cast<const char*>(nullptr), "odml.rms_norm"}) {
    Graph graph;
    AddPositionPreamble(graph, composite);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8)
        << (composite != nullptr ? composite : "no composite");
  }
}

// A step graph without QSA composites (INT32 input_pos + float embeddings)
// takes the position-cone SIGN, SELECT and GATHER ops into the engine, while
// graphs lacking embeddings (or carrying only per_layer_embeddings) keep them
// on the CPU.
TEST_F(CompilerAotTest, DefaultPolicyTakesThePositionPreambleOfStepGraphs) {
  using litert::nvidia::quant_test::Graph;
  const auto build = [](Graph& graph, const char* emb_name) {
    constexpr int kSteps = 4096;
    constexpr int kRows = 64;
    constexpr int kWidth = 8;
    const auto f32 = kLiteRtElementTypeFloat32;
    const auto i32 = kLiteRtElementTypeInt32;
    if (emb_name != nullptr) {
      graph.Input(emb_name, f32, {1, 1, kWidth});
    }
    auto& positions = graph.Input("mtp_step_input_pos", i32, {1, kSteps});
    auto& signs = graph.Tensor("signs", i32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflSign, {&positions}, {&signs});
    auto& not_positive =
        graph.Tensor("not_positive", kLiteRtElementTypeBool, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflNotEqual, {&signs, &graph.Constant("one", {1})},
             {&not_positive});
    auto& sub = graph.Tensor("sub", i32, {1, kSteps});
    auto& sub_op = graph.Op(kLiteRtOpCodeTflSub,
                            {&positions, &graph.Constant("sub1", {1})}, {&sub});
    tflite::BuiltinOptionsUnion sub_options;
    sub_options.Set(tflite::SubOptionsT{});
    litert::internal::SetTflOptions(sub_op, std::move(sub_options));
    auto& picked = graph.Tensor("picked", i32, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflSelect, {&not_positive, &sub, &positions},
             {&picked});
    auto& indices = graph.Tensor("indices", i32, {kSteps});
    graph.Op(kLiteRtOpCodeTflReshape, {&picked}, {&indices});
    auto& table = graph.Zeros("table", f32, {kRows, kWidth},
                              kRows * kWidth * sizeof(float));
    auto* value = &graph.Tensor("rows", f32, {kSteps, kWidth});
    auto& gather =
        graph.Op(kLiteRtOpCodeTflGather, {&table, &indices}, {value});
    tflite::GatherOptionsT gather_options;
    gather_options.axis = 0;
    gather_options.batch_dims = 0;
    tflite::BuiltinOptionsUnion options;
    options.Set(std::move(gather_options));
    litert::internal::SetTflOptions(gather, std::move(options));
    for (int i = 0; i < 8; ++i) {
      auto& next = graph.Tensor("exp", f32, {kSteps, kWidth});
      auto& exp = graph.Op(kLiteRtOpCodeTflExp, {value}, {&next});
      tflite::BuiltinOptionsUnion exp_options;
      exp_options.Set(tflite::ExpOptionsT{});
      litert::internal::SetTflOptions(exp, std::move(exp_options));
      value = &next;
    }
    graph.Output(*value);
  };
  {
    Graph graph;
    build(graph, "mtp_step_embeddings");
    // SIGN, NOT_EQUAL, SUB, SELECT, RESHAPE, GATHER and the eight EXPs.
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 14);
    EXPECT_EQ(SelectedOps(graph.Get(), "qwen3_5"), 8);
    EXPECT_EQ(SelectedOps(graph.Get(), "gemma4"), 0);
    ASSERT_EQ(setenv("LITERT_NVIDIA_TENSORRT_ENGINE_POSITION_PREAMBLE", "0", 1),
              0);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8);
    ASSERT_EQ(unsetenv("LITERT_NVIDIA_TENSORRT_ENGINE_POSITION_PREAMBLE"), 0);
  }
  for (const char* emb_name :
       {static_cast<const char*>(nullptr), "decode_per_layer_embeddings"}) {
    Graph graph;
    build(graph, emb_name);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8)
        << (emb_name != nullptr ? emb_name : "none");
  }
}

// ARG_MAX is admitted under the default policy only in its vocabulary-head
// role (last axis over 1..8 rows of a FULLY_CONNECTED head's logits reaching
// only graph outputs); non-head ARG_MAX and named policies leave it on CPU.
TEST_F(CompilerAotTest, DefaultPolicyAdmitsArgMaxOnlyOnVocabularyHeads) {
  using litert::nvidia::quant_test::Graph;
  constexpr int kRows = 4;
  constexpr int kDim = 64;
  constexpr int kVocab = 512;
  const auto f32 = kLiteRtElementTypeFloat32;
  const auto i32 = kLiteRtElementTypeInt32;
  const auto i4 = kLiteRtElementTypeInt4;
  auto attach_argmax_opts = [](LiteRtOpT& op) {
    tflite::ArgMaxOptionsT opts;
    opts.output_type = tflite::TensorType_INT32;
    tflite::BuiltinOptionsUnion u;
    u.Set(std::move(opts));
    litert::internal::SetTflOptions(op, std::move(u));
  };
  {
    // 8 EXPs + INT4 per-channel FULLY_CONNECTED head + ARG_MAX = 10 ops.
    Graph graph;
    auto* value = &graph.Input("hidden", f32, {1, kRows, kDim});
    for (int i = 0; i < 8; ++i) {
      auto& next = graph.Tensor("exp", f32, {1, kRows, kDim});
      auto& exp = graph.Op(kLiteRtOpCodeTflExp, {value}, {&next});
      tflite::BuiltinOptionsUnion exp_u;
      exp_u.Set(tflite::ExpOptionsT{});
      litert::internal::SetTflOptions(exp, std::move(exp_u));
      value = &next;
    }
    auto& weights = graph.Zeros("lm_head_w", i4, {kVocab, kDim},
                                static_cast<size_t>(kVocab) * kDim / 2);
    std::vector<float> scales(kVocab, 0.25f);
    std::vector<int64_t> zps(kVocab, 0);
    weights.SetQarams(
        MakePerChannelQuantization(scales, zps, /*quantized_dim=*/0, weights));
    auto& logits = graph.Tensor("logits", f32, {1, kRows, kVocab});
    auto& fc =
        graph.Op(kLiteRtOpCodeTflFullyConnected, {value, &weights}, {&logits});
    tflite::FullyConnectedOptionsT fc_opts;
    fc_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    fc_opts.weights_format =
        tflite::FullyConnectedOptionsWeightsFormat_DEFAULT;
    fc_opts.keep_num_dims = true;
    fc_opts.asymmetric_quantize_inputs = false;
    tflite::BuiltinOptionsUnion fc_u;
    fc_u.Set(std::move(fc_opts));
    litert::internal::SetTflOptions(fc, std::move(fc_u));
    auto& draft_ids = graph.Tensor("draft_ids", i32, {1, kRows});
    auto& argmax = graph.Op(kLiteRtOpCodeTflArgMax,
                            {&logits, &graph.Constant("axis", {-1})},
                            {&draft_ids});
    attach_argmax_opts(argmax);
    graph.Output(draft_ids);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 10);
    EXPECT_EQ(SelectedOps(graph.Get(), "qwen3_5"), 9);
    EXPECT_EQ(SelectedOps(graph.Get(), "gemma4"), 1);
    ASSERT_EQ(setenv("LITERT_NVIDIA_TENSORRT_DISABLE_OPS", "arg_max", 1), 0);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 9);
    ASSERT_EQ(unsetenv("LITERT_NVIDIA_TENSORRT_DISABLE_OPS"), 0);
  }
  {
    // 8 EXPs (large enough to form an island) + ARG_MAX without FC head:
    // default policy leaves ARG_MAX on CPU; policy=all takes it.
    Graph graph;
    constexpr int kWidth = 4096;
    auto* value = &graph.Input("scores", f32, {1, kRows, kWidth});
    for (int i = 0; i < 8; ++i) {
      auto& next = graph.Tensor("exp", f32, {1, kRows, kWidth});
      auto& exp = graph.Op(kLiteRtOpCodeTflExp, {value}, {&next});
      tflite::BuiltinOptionsUnion exp_u;
      exp_u.Set(tflite::ExpOptionsT{});
      litert::internal::SetTflOptions(exp, std::move(exp_u));
      value = &next;
    }
    auto& indices = graph.Tensor("indices", i32, {1, kRows});
    auto& argmax = graph.Op(kLiteRtOpCodeTflArgMax,
                            {value, &graph.Constant("axis", {-1})}, {&indices});
    attach_argmax_opts(argmax);
    graph.Output(indices);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8);
    EXPECT_EQ(SelectedOps(graph.Get(), "all"), 9);
  }
}

// A QSA indexer ring shared with per-row SELECT_V2 step states is selected
// when all direct readers land in one island, and the indexer composite leaves
// the selection if a direct reader is disabled or separated by an unselected
// op (KeepSharedStatesTogether).
TEST_F(CompilerAotTest, DefaultPolicyKeepsSharedQsaRingAndStepsTogether) {
  using litert::nvidia::quant_test::Graph;
  constexpr int kHeads = 4;
  constexpr int kDim = 64;
  constexpr int kRotary = 32;
  constexpr int kBlocks = 256;
  constexpr int kTopk = 8;
  constexpr int kMaskLen = 1024;
  const auto f32 = kLiteRtElementTypeFloat32;
  const auto f16 = kLiteRtElementTypeFloat16;
  const auto i32 = kLiteRtElementTypeInt32;
  const auto i1 = kLiteRtElementTypeBool;

  auto build = [&](Graph& graph, int rows, bool barrier) {
    auto& q_idx = graph.Input("q_idx", f16, {1, rows, kHeads, kDim});
    auto& k_new = graph.Input("k_idx_new", f16, {1, rows, kDim});
    auto& ring = graph.Input("kv_cache_idx_ring_k_0", f16, {1, 4, kDim});
    auto& pool = graph.Input("kv_cache_idx_block_k_0", f16, {1, kBlocks, kDim});
    auto& start_pos = graph.Input("start_pos", i32, {1});
    auto& mask = graph.Input("mask", i1, {1, 1, rows, kMaskLen});
    auto& exp_in = graph.Input("exp_in", f32, {1, rows, 2048});
    auto& norm = graph.Zeros("k_norm", f32, {kDim}, kDim * sizeof(float));
    auto& cos = graph.Zeros("b_cos", f32, {1, kBlocks, kRotary},
                            static_cast<size_t>(kBlocks) * kRotary * 4);
    auto& sin = graph.Zeros("b_sin", f32, {1, kBlocks, kRotary},
                            static_cast<size_t>(kBlocks) * kRotary * 4);
    auto& four = graph.Constant("four", {4});
    auto& slots = graph.Constant("slots", {0, 1, 2, 3});

    LiteRtTensorT* cur = &ring;
    for (int t = 0; t + 1 < rows; ++t) {
      const std::string tag = std::to_string(t);
      LiteRtTensorT* pos_t = &start_pos;
      if (t > 0) {
        auto& added = graph.Tensor(("pos_" + tag).c_str(), i32, {1});
        auto& add_op = graph.Op(
            kLiteRtOpCodeTflAdd,
            {&start_pos, &graph.Constant(("inc_" + tag).c_str(), {t})},
            {&added});
        tflite::AddOptionsT add_opts;
        add_opts.fused_activation_function =
            tflite::ActivationFunctionType_NONE;
        tflite::BuiltinOptionsUnion u;
        u.Set(std::move(add_opts));
        litert::internal::SetTflOptions(add_op, std::move(u));
        pos_t = &added;
      }
      auto& mod_t = graph.Tensor(("mod_" + tag).c_str(), i32, {1});
      graph.Op(kLiteRtOpCodeTflFloorMod, {pos_t, &four}, {&mod_t});
      auto& eq_t = graph.Tensor(("eq_" + tag).c_str(), i1, {4});
      graph.Op(kLiteRtOpCodeTflEqual, {&mod_t, &slots}, {&eq_t});
      auto& m_t = graph.Reshape(eq_t, ("mask_" + tag).c_str(), i1, {1, 4, 1},
                                0.0f);
      auto& k_row = graph.Tensor(("k_row_" + tag).c_str(), f16, {1, 1, kDim});
      graph.Op(kLiteRtOpCodeTflSlice,
               {&k_new, &graph.Constant(("beg_" + tag).c_str(), {0, t, 0}),
                &graph.Constant(("sz_" + tag).c_str(), {1, 1, kDim})},
               {&k_row});
      auto& vstep = graph.Tensor(
          ("kv_cache_vstep" + tag + "_idx_ring_k_0").c_str(), f16, {1, 4, kDim});
      graph.Op(kLiteRtOpCodeTflSelectV2, {&m_t, &k_row, cur}, {&vstep});
      graph.Output(vstep);
      cur = &vstep;
    }

    if (barrier) {
      auto& b_in = graph.Input("barrier_in", i1, {1});
      auto& b_out = graph.Tensor("barrier_out", i1, {1});
      graph.Op(kLiteRtOpCodeTflLogicalOr, {&b_in, &b_in}, {&b_out});
      graph.Output(b_out);
    }

    auto& topk = graph.Tensor("topk", i32, {1, rows, kTopk});
    auto& ring_out = graph.Tensor("ring_out", f16, {1, 4, kDim});
    auto& pool_out = graph.Tensor("pool_out", f16, {1, kBlocks, kDim});
    graph.Composite(
        "odml.qsa_indexer_update",
        [](flexbuffers::Builder* attributes) {
          attributes->Int("compress_ratio", 4);
          attributes->Int("block_topk", kTopk);
          attributes->Float("rms_norm_eps", 1e-6f);
          attributes->Float("scale", 0.125f);
        },
        {&q_idx, &k_new, &ring, &pool, &norm, &cos, &sin, &start_pos, &mask},
        {&topk, &ring_out, &pool_out});
    graph.Output(topk);
    graph.Output(ring_out);
    graph.Output(pool_out);

    LiteRtTensorT* value = &exp_in;
    for (int i = 0; i < 8; ++i) {
      auto& next = graph.Tensor("exp", f32, {1, rows, 2048});
      auto& exp = graph.Op(kLiteRtOpCodeTflExp, {value}, {&next});
      tflite::BuiltinOptionsUnion exp_u;
      exp_u.Set(tflite::ExpOptionsT{});
      litert::internal::SetTflOptions(exp, std::move(exp_u));
      value = &next;
    }
    graph.Output(*value);
  };

  {
    Graph graph;
    build(graph, /*rows=*/3, /*barrier=*/false);
    // 5 (step 0) + 6 (step 1) + 1 (indexer) + 8 (EXPs) = 20 ops in one island.
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 20);
    // Disabling select_v2 splits the ring readers: KeepSharedStatesTogether
    // drops odml.qsa_indexer_update, leaving only the 8 EXPs.
    ScopedTestEnv disable_select("LITERT_NVIDIA_TENSORRT_DISABLE_OPS",
                                 "select_v2");
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8);
  }
  {
    // With rows=2, disabling slice places SLICE outside the island while
    // SELECT_V2 and odml.qsa_indexer_update stay together in one island:
    // IsQsaRingKeyRow does not walk producers, so the 10-op island stays valid.
    Graph graph;
    build(graph, /*rows=*/2, /*barrier=*/false);
    // 5 (step 0) + 1 (indexer) + 8 (EXPs) = 14 ops in one island.
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 14);
    ScopedTestEnv disable_slice("LITERT_NVIDIA_TENSORRT_DISABLE_OPS", "slice");
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 10);
  }
  {
    // Unselected LOGICAL_OR between the step chain and the indexer puts them
    // in different islands: KeepSharedStatesTogether drops the indexer.
    Graph graph;
    build(graph, /*rows=*/3, /*barrier=*/true);
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 8);
  }
}

// The readers of a linear-attention state with several readers go to one
// engine, or its composite stays on the CPU: an engine with a part of them
// would update the state in place under the others.
TEST_F(CompilerAotTest, DefaultPolicyKeepsTheReadersOfASharedStateTogether) {
  using litert::nvidia::quant_test::Graph;
  {
    // One island: both convolutions and their windows are taken.
    Graph graph;
    const auto [conv0, conv1] = AddRowStates(graph, RowStatesLayout::kTogether);
    const auto selected = SelectedOpSet(graph.Get(), /*policy=*/nullptr);
    EXPECT_EQ(selected.size(), 24);
    EXPECT_EQ(selected.count(conv0), 1);
    EXPECT_EQ(selected.count(conv1), 1);
  }
  {
    // The SIGN separates conv0 from its window: conv0 leaves, conv1 stays.
    Graph graph;
    const auto [conv0, conv1] =
        AddRowStates(graph, RowStatesLayout::kSplitFirst);
    const auto selected = SelectedOpSet(graph.Get(), /*policy=*/nullptr);
    EXPECT_EQ(selected.size(), 23);
    EXPECT_EQ(selected.count(conv0), 0);
    EXPECT_EQ(selected.count(conv1), 1);
  }
  {
    // Dropping conv0 splits conv1 from its window on the next pass: both leave.
    Graph graph;
    const auto [conv0, conv1] = AddRowStates(graph, RowStatesLayout::kCascade);
    const auto selected = SelectedOpSet(graph.Get(), /*policy=*/nullptr);
    EXPECT_EQ(selected.size(), 30);
    EXPECT_EQ(selected.count(conv0), 0);
    EXPECT_EQ(selected.count(conv1), 0);
  }
  {
    // Disabling slice leaves conv0 and its window together without the
    // window's SLICEs: KeepSharedStatesTogether drops conv0 (and conv1).
    Graph graph;
    const auto [conv0, conv1] = AddRowStates(graph, RowStatesLayout::kTogether);
    ScopedTestEnv disable_slice("LITERT_NVIDIA_TENSORRT_DISABLE_OPS", "slice");
    const auto selected = SelectedOpSet(graph.Get(), /*policy=*/nullptr);
    EXPECT_EQ(selected.size(), 16);
    EXPECT_EQ(selected.count(conv0), 0);
    EXPECT_EQ(selected.count(conv1), 0);
  }
}

// Subgraphs carrying odml.l2_clip admit GATHER, LOGICAL_OR, and
// EMBEDDING_LOOKUP under the default policy; graphs without odml.l2_clip keep
// leaving them on CPU so existing models' partitions do not change.
TEST_F(CompilerAotTest, DefaultPolicyGatesL2ClipGraphOpsOnL2ClipComposite) {
  using litert::nvidia::quant_test::Graph;
  auto build = [](bool with_l2_clip) {
    Graph graph;
    constexpr int kRows = 16;
    constexpr int kCols = 64;
    constexpr int kSteps = 64;
    const auto f32 = kLiteRtElementTypeFloat32;
    const auto i32 = kLiteRtElementTypeInt32;
    const auto b1 = kLiteRtElementTypeBool;
    if (with_l2_clip) {
      auto& x = graph.Input("l2_x", f32, {1, 1, 8, 128});
      auto& y = graph.Tensor("l2_y", f32, {1, 1, 8, 128});
      graph.Composite(
          "odml.l2_clip",
          [](flexbuffers::Builder* b) { b->Float("threshold", 8.0f); }, {&x},
          {&y});
      graph.Output(y);
    }
    auto& ids = graph.Input("ids", i32, {kSteps});
    auto& emb_table =
        graph.Zeros("emb_table", kLiteRtElementTypeInt8, {kRows, kCols},
                    static_cast<size_t>(kRows) * kCols);
    std::vector<float> scales(kRows, 0.25f);
    std::vector<int64_t> zps(kRows, 0);
    emb_table.SetQarams(MakePerChannelQuantization(
        scales, zps, /*quantized_dim=*/0, emb_table));
    auto& emb_out = graph.Tensor("emb_out", f32, {kSteps, kCols});
    graph.Op(kLiteRtOpCodeTflEmbeddingLookup, {&ids, &emb_table}, {&emb_out});

    auto& b_a = graph.Input("b_a", b1, {1, kSteps});
    auto& b_b = graph.Input("b_b", b1, {1, kSteps});
    auto& b_or = graph.Tensor("b_or", b1, {1, kSteps});
    graph.Op(kLiteRtOpCodeTflLogicalOr, {&b_a, &b_b}, {&b_or});
    graph.Output(b_or);

    auto& g_table = graph.Zeros("g_table", f32, {kRows, kCols},
                                static_cast<size_t>(kRows) * kCols * 4);
    auto* cur = &graph.Tensor("g_out", f32, {kSteps, kCols});
    auto& gather = graph.Op(kLiteRtOpCodeTflGather, {&g_table, &ids}, {cur});
    tflite::GatherOptionsT g_opts;
    g_opts.axis = 0;
    g_opts.batch_dims = 0;
    tflite::BuiltinOptionsUnion g_union;
    g_union.Set(std::move(g_opts));
    litert::internal::SetTflOptions(gather, std::move(g_union));

    // Anchor with 8 EXPs (>= MinPartitionOps and >= MinPartitionOutputBytes).
    auto& sum0 = graph.Tensor("sum0", f32, {kSteps, kCols});
    auto& add = graph.Op(kLiteRtOpCodeTflAdd, {&emb_out, cur}, {&sum0});
    tflite::AddOptionsT add_opts;
    add_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    tflite::BuiltinOptionsUnion add_union;
    add_union.Set(std::move(add_opts));
    litert::internal::SetTflOptions(add, std::move(add_union));
    cur = &sum0;
    for (int i = 0; i < 8; ++i) {
      auto& next = graph.Tensor("exp", f32, {kSteps, kCols});
      auto& exp = graph.Op(kLiteRtOpCodeTflExp, {cur}, {&next});
      tflite::BuiltinOptionsUnion exp_opts;
      exp_opts.Set(tflite::ExpOptionsT{});
      litert::internal::SetTflOptions(exp, std::move(exp_opts));
      cur = &next;
    }
    graph.Output(*cur);
    return graph;
  };

  Graph without_clip = build(/*with_l2_clip=*/false);
  // Only ADD + 8 EXPs (9 ops); EMBEDDING_LOOKUP, LOGICAL_OR, GATHER stay out.
  EXPECT_EQ(SelectedOps(without_clip.Get(), /*policy=*/nullptr), 9);

  Graph with_clip = build(/*with_l2_clip=*/true);
  // odml.l2_clip + EMBEDDING_LOOKUP + LOGICAL_OR + GATHER + ADD + 8 EXPs = 13.
  EXPECT_EQ(SelectedOps(with_clip.Get(), /*policy=*/nullptr), 13u);
  // Named policies remain unaffected (l2_clip alone is below the small-island
  // threshold, leaving ADD + 8 EXPs = 9).
  EXPECT_EQ(SelectedOps(with_clip.Get(), "qwen3_5"), 9);
}

TEST_F(CompilerAotTest, NonAotStillSharesOneWeightStoreAcrossEngines) {
  ScopedTestEnv aot_cache_dir("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR", nullptr);
  ScopedTestEnv shared_weights("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS", "1");
  LiteRtModelT model;
  AddPartition(model);
  AddPartition(model);
  LiteRtCompiledResult raw_result = nullptr;
  ASSERT_EQ(
      api_->compiler_plugin_compile(plugin_, nullptr, &model, &raw_result),
      kLiteRtStatusOk);
  std::unique_ptr<LiteRtCompiledResultT, LiteRtDestroyCompiledResultT> result(
      raw_result, api_->destroy_compiled_result);
  LiteRtParamIndex modules = 0;
  ASSERT_EQ(api_->get_compiled_result_num_byte_code(result.get(), &modules),
            kLiteRtStatusOk);
  ASSERT_EQ(modules, 1);
  const void* data = nullptr;
  size_t size = 0;
  ASSERT_EQ(api_->get_compiled_result_byte_code(result.get(), 0, &data, &size),
            kLiteRtStatusOk);
  auto first =
      litert::nvidia::ParseTensorRtBytecode(data, size, "tensorrt_partition_0");
  auto second =
      litert::nvidia::ParseTensorRtBytecode(data, size, "tensorrt_partition_1");
  ASSERT_TRUE(first.HasValue());
  ASSERT_TRUE(second.HasValue());
  ASSERT_EQ(first->refit_weights.size(), 1);
  ASSERT_EQ(second->refit_weights.size(), 1);
  EXPECT_EQ(first->refit_weights[0].data, second->refit_weights[0].data);
  EXPECT_EQ(CountFilesWithPrefix("tensorrt_aot_"), 0);
}

TEST_F(CompilerAotTest, ReadOnlyValueCacheLayoutSeparatesDirectAotCache) {
  LiteRtModelT model;
  auto& graph = model.EmplaceSubgraph();
  auto& cache = graph.EmplaceTensor();
  cache.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 2, 8, 16}));
  cache.SetName("cache");
  graph.Inputs().push_back(&cache);
  auto& lhs = graph.EmplaceTensor();
  lhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 2, 1, 16}));
  graph.Inputs().push_back(&lhs);
  auto& output = graph.EmplaceTensor();
  output.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat16, {1, 2, 1, 8}));
  graph.Outputs().push_back(&output);
  auto& matmul = graph.EmplaceOp();
  matmul.SetOpCode(kLiteRtOpCodeTflBatchMatmul);
  tflite::BatchMatMulOptionsT matmul_options;
  matmul_options.adj_y = true;
  tflite::BuiltinOptionsUnion options;
  options.Set(std::move(matmul_options));
  litert::internal::SetTflOptions(matmul, std::move(options));
  litert::internal::AttachInput(&lhs, matmul);
  litert::internal::AttachInput(&cache, matmul);
  litert::internal::AttachOutput(&output, matmul);

  std::unique_ptr<LiteRtCompilerPluginT, LiteRtDestroyCompilerPluginT>
      transposed_plugin(CreateWithReadOnlyInputs({"cache"}),
                        api_->destroy_compiler_plugin);
  ASSERT_NE(transposed_plugin, nullptr);
  std::vector<std::vector<uint8_t>> first_locators(2);
  for (int run = 0; run < 4; ++run) {
    const bool transposed = run % 2 != 0;
    SCOPED_TRACE(run);
    LiteRtCompiledResult raw_result = nullptr;
    ASSERT_EQ(api_->compiler_plugin_compile(
                  transposed ? transposed_plugin.get() : plugin_, nullptr,
                  &model, &raw_result),
              kLiteRtStatusOk);
    std::unique_ptr<LiteRtCompiledResultT, LiteRtDestroyCompiledResultT> result(
        raw_result, api_->destroy_compiled_result);
    const void* data = nullptr;
    size_t size = 0;
    ASSERT_EQ(
        api_->get_compiled_result_byte_code(result.get(), 0, &data, &size),
        kLiteRtStatusOk);
    const auto* bytes = static_cast<const uint8_t*>(data);
    const std::vector<uint8_t> locator_bytes(bytes, bytes + size);
    if (run < 2)
      first_locators[transposed] = locator_bytes;
    else
      EXPECT_EQ(locator_bytes, first_locators[transposed]);
    auto locator = litert::nvidia::TryParseTensorRtAotLocator(bytes, size);
    ASSERT_TRUE(locator.HasValue());
    ASSERT_TRUE(locator->has_value());
    std::ifstream file((*locator)->path, std::ios::binary);
    const std::vector<uint8_t> artifact((std::istreambuf_iterator<char>(file)),
                                        {});
    auto parsed = litert::nvidia::ParseTensorRtBytecode(
        artifact.data(), artifact.size(), "tensorrt_partition_0");
    ASSERT_TRUE(parsed.HasValue());
    ASSERT_FALSE(parsed->input_names.empty());
    EXPECT_EQ(
        litert::nvidia::IsTransposedValueCacheTensor(parsed->input_names[0]),
        transposed);
    EXPECT_EQ(CountFilesWithPrefix("tensorrt_aot_index_"), run == 0 ? 1 : 2);
  }
  EXPECT_NE(first_locators[0], first_locators[1]);
}

TEST_F(CompilerAotTest, TheNormThroughCastsSwitchIsPartOfTheCacheKey) {
  // LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS changes the 12B's engines: an
  // engine compiled under one value must not be found under another.
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  ASSERT_EQ(unsetenv("LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS"), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv("LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS", "1", 1), 0);
  const std::string through = sdk_version();
  ASSERT_EQ(unsetenv("LITERT_NVIDIA_TENSORRT_NORM_THROUGH_CASTS"), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, through);
}

TEST_F(CompilerAotTest, TheDecodeAttentionFastRowSwitchIsPartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const char* const name = "LITERT_NVIDIA_DECODE_ATTENTION_FAST_ROW";
  ASSERT_EQ(unsetenv(name), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv(name, "0", 1), 0);
  const std::string disabled = sdk_version();
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, disabled);
}

TEST_F(CompilerAotTest, TheInt8ValueCacheRowsSwitchIsPartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  ASSERT_EQ(unsetenv("LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS"), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv("LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS", "0", 1), 0);
  const std::string disabled = sdk_version();
  ASSERT_EQ(unsetenv("LITERT_NVIDIA_TENSORRT_INT8_VALUE_CACHE_ROWS"), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, disabled);
}

TEST_F(CompilerAotTest,
       TheQsaInt8TiledAndCacheWriteSwitchesArePartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  for (const char* name : {"LITERT_NVIDIA_QSA_INT8_TILED",
                           "LITERT_NVIDIA_TENSORRT_INT8_CACHE_WRITE"}) {
    SCOPED_TRACE(name);
    ASSERT_EQ(unsetenv(name), 0);
    const std::string unset = sdk_version();
    ASSERT_EQ(setenv(name, "0", 1), 0);
    const std::string disabled = sdk_version();
    ASSERT_EQ(unsetenv(name), 0);
    EXPECT_FALSE(unset.empty());
    EXPECT_NE(unset, disabled);
  }
  // LITERT_NVIDIA_QSA_INT8_TILED supports 0 (off), 1 (single-pass FP16), and
  // 2 / unset (high-precision split-weight); each explicit setting produces a
  // distinct AOT cache key.
  ASSERT_EQ(unsetenv("LITERT_NVIDIA_QSA_INT8_TILED"), 0);
  const std::string tiled_unset = sdk_version();
  ASSERT_EQ(setenv("LITERT_NVIDIA_QSA_INT8_TILED", "0", 1), 0);
  const std::string tiled_off = sdk_version();
  ASSERT_EQ(setenv("LITERT_NVIDIA_QSA_INT8_TILED", "1", 1), 0);
  const std::string tiled_fast = sdk_version();
  ASSERT_EQ(setenv("LITERT_NVIDIA_QSA_INT8_TILED", "2", 1), 0);
  const std::string tiled_high_prec = sdk_version();
  ASSERT_EQ(unsetenv("LITERT_NVIDIA_QSA_INT8_TILED"), 0);
  const std::vector<std::string> tiled_keys = {tiled_unset, tiled_off,
                                               tiled_fast, tiled_high_prec};
  for (size_t i = 0; i < tiled_keys.size(); ++i) {
    EXPECT_FALSE(tiled_keys[i].empty());
    for (size_t j = i + 1; j < tiled_keys.size(); ++j) {
      EXPECT_NE(tiled_keys[i], tiled_keys[j]) << i << " vs " << j;
    }
  }
}

TEST_F(CompilerAotTest, TheMoePrefillUniqueRowsSwitchIsPartOfTheCacheKey) {
  // LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS=0 changes what the mixture-of-
  // experts plugins of an engine serialize and the workspace they ask for:
  // an engine compiled with it must not be found without it.
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const char* const name = "LITERT_NVIDIA_MOE_PREFILL_UNIQUE_ROWS";
  ASSERT_EQ(unsetenv(name), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv(name, "0", 1), 0);
  const std::string rows_gathered_ahead = sdk_version();
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, rows_gathered_ahead);
}

TEST_F(CompilerAotTest, TheFuseGatedDeltaBlockSwitchIsPartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const char* const name = "LITERT_NVIDIA_TENSORRT_FUSE_GATED_DELTA_BLOCK";
  ASSERT_EQ(unsetenv(name), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv(name, "0", 1), 0);
  const std::string disabled = sdk_version();
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, disabled);
}

TEST_F(CompilerAotTest, TheInt8CudaGemmSwitchIsPartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const char* const name = "LITERT_NVIDIA_TENSORRT_INT8_CUDA_GEMM";
  ASSERT_EQ(unsetenv(name), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv(name, "0", 1), 0);
  const std::string disabled = sdk_version();
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, disabled);
}

TEST_F(CompilerAotTest, TheFuseMoeLogitsRoutingSwitchIsPartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const char* const name = "LITERT_NVIDIA_TENSORRT_FUSE_MOE_LOGITS_ROUTING";
  ASSERT_EQ(unsetenv(name), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv(name, "0", 1), 0);
  const std::string disabled = sdk_version();
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, disabled);
}

TEST_F(CompilerAotTest, TheLocalKvFastWriteSwitchIsPartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const char* const name = "LITERT_NVIDIA_TENSORRT_LOCAL_KV_FAST_WRITE";
  ASSERT_EQ(unsetenv(name), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv(name, "0", 1), 0);
  const std::string disabled = sdk_version();
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, disabled);
}

TEST_F(CompilerAotTest, TheFuseKvWriteSwitchIsPartOfTheCacheKey) {
  // LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE=0 keeps the cache updates of decode
  // and verify engines as layers of their own: an engine compiled under one
  // setting must not be found under the other.
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const char* const name = "LITERT_NVIDIA_TENSORRT_FUSE_KV_WRITE";
  ASSERT_EQ(unsetenv(name), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv(name, "0", 1), 0);
  const std::string disabled = sdk_version();
  ASSERT_EQ(setenv(name, "1", 1), 0);
  const std::string enabled = sdk_version();
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, disabled);
  EXPECT_NE(enabled, disabled);
}

TEST_F(CompilerAotTest, ThePerEngineAuxStreamSwitchesArePartOfTheCacheKey) {
  // Each variable changes the engines of its kind (aux_stream_policy.h), by
  // its value: an engine compiled under one value must not be found under
  // another, nor under another variable's.
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const std::vector<const char*> names = {
      "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS",
      "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_PREFILL",
      "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DECODE",
      "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_VERIFY",
      "LITERT_NVIDIA_TENSORRT_MAX_AUX_STREAMS_DRAFTER",
      "LITERT_NVIDIA_TENSORRT_ADAPTIVE_AUX_STREAMS",
  };
  for (const char* name : names) {
    ASSERT_EQ(unsetenv(name), 0);
  }
  const std::string unset = sdk_version();
  EXPECT_FALSE(unset.empty());
  // Nothing set: the key does not depend on when it is computed.
  EXPECT_EQ(unset, sdk_version());

  // Every (variable, value) has a key of its own.
  std::vector<std::string> keys = {unset};
  std::vector<std::string> labels = {"unset"};
  for (const char* name : names) {
    for (const char* value : {"0", "1", "3", "auto", "-1"}) {
      ASSERT_EQ(setenv(name, value, 1), 0);
      keys.push_back(sdk_version());
      labels.push_back(std::string(name) + "=" + value);
    }
    ASSERT_EQ(unsetenv(name), 0);
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    EXPECT_FALSE(keys[i].empty()) << labels[i];
    for (size_t j = i + 1; j < keys.size(); ++j) {
      EXPECT_NE(keys[i], keys[j]) << labels[i] << " vs " << labels[j];
    }
  }
  // And with them unset again, the key is the one from before.
  EXPECT_EQ(unset, sdk_version());
}

TEST_F(CompilerAotTest,
       TheAttentionAndMoePostArenaHintSwitchesArePartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  for (const char* name : {
           "LITERT_NVIDIA_MOE_POST_ARENA_HINT_NARROW",
           "LITERT_NVIDIA_TENSORRT_FUSE_ATTENTION_TOKENS",
           "LITERT_NVIDIA_TENSORRT_GLOBAL_DECODE_TOKENS",
       }) {
    SCOPED_TRACE(name);
    ScopedTestEnv unset_guard(name, nullptr);
    const std::string unset = sdk_version();
    ScopedTestEnv disabled_guard(name, "0");
    const std::string disabled = sdk_version();
    EXPECT_FALSE(unset.empty());
    EXPECT_NE(unset, disabled);
  }
}

TEST_F(CompilerAotTest, TheLazySliceFanoutBmmSwitchIsPartOfTheCacheKey) {
  const auto sdk_version = [&]() -> std::string {
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) return "";
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  };
  const char* const name = "LITERT_NVIDIA_TENSORRT_LAZY_SLICE_FANOUT_BMM";
  ASSERT_EQ(unsetenv(name), 0);
  const std::string unset = sdk_version();
  ASSERT_EQ(setenv(name, "0", 1), 0);
  const std::string disabled = sdk_version();
  ASSERT_EQ(unsetenv(name), 0);
  EXPECT_FALSE(unset.empty());
  EXPECT_NE(unset, disabled);
}
TEST_F(CompilerAotTest, ReadOnlyValueCacheOptionsAreCanonicalAndValidated) {
  std::vector<std::string> sdk_versions;
  for (const auto& names : std::vector<std::vector<std::string>>{
           {}, {"a"}, {"b"}, {"a", "b"}, {"b", "a"}}) {
    std::unique_ptr<LiteRtCompilerPluginT, LiteRtDestroyCompilerPluginT> plugin(
        CreateWithReadOnlyInputs(names), api_->destroy_compiler_plugin);
    ASSERT_NE(plugin, nullptr);
    const char* sdk = nullptr;
    ASSERT_EQ(api_->get_compiler_plugin_sdk_version(plugin.get(), &sdk),
              kLiteRtStatusOk);
    sdk_versions.emplace_back(sdk);
  }
  EXPECT_NE(sdk_versions[0], sdk_versions[1]);
  EXPECT_NE(sdk_versions[1], sdk_versions[2]);
  EXPECT_NE(sdk_versions[1], sdk_versions[3]);
  EXPECT_EQ(sdk_versions[3], sdk_versions[4]);
  EXPECT_EQ(
      CreateWithReadOnlyInputs({"a", "a"}, kLiteRtStatusErrorInvalidArgument),
      nullptr);
  EXPECT_EQ(CreateWithReadOnlyInputs({""}, kLiteRtStatusErrorInvalidArgument),
            nullptr);
}

TEST_F(CompilerAotTest, TinyDenseIslandDroppedUnlessThresholdZero) {
  // A small 9-op island containing one tiny BATCH_MATMUL (cost 512 < 65536)
  // over tiny tensors (< min_output_bytes): dropped by default, kept when
  // LITERT_NVIDIA_TENSORRT_MIN_DENSE_MULTIPLY_ADDS=0.
  litert::nvidia::quant_test::Graph graph;
  auto& lhs = graph.Input("lhs", kLiteRtElementTypeFloat32, {1, 4, 16});
  auto& rhs = graph.Input("rhs", kLiteRtElementTypeFloat32, {1, 16, 8});
  auto& prod = graph.Tensor("prod", kLiteRtElementTypeFloat32, {1, 4, 8});
  auto& bmm = graph.Op(kLiteRtOpCodeTflBatchMatmul, {&lhs, &rhs}, {&prod});
  tflite::BatchMatMulOptionsT bmm_options;
  tflite::BuiltinOptionsUnion bmm_holder;
  bmm_holder.Set(std::move(bmm_options));
  litert::internal::SetTflOptions(bmm, std::move(bmm_holder));
  LiteRtTensorT* cur = &prod;
  for (int i = 0; i < 8; ++i) {
    auto& next = graph.Tensor(("exp_" + std::to_string(i)).c_str(),
                              kLiteRtElementTypeFloat32, {1, 4, 8});
    auto& exp_op = graph.Op(kLiteRtOpCodeTflExp, {cur}, {&next});
    tflite::BuiltinOptionsUnion exp_holder;
    exp_holder.Set(tflite::ExpOptionsT{});
    litert::internal::SetTflOptions(exp_op, std::move(exp_holder));
    cur = &next;
  }
  graph.Output(*cur);

  EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 0u);
  {
    const ScopedTestEnv zero("LITERT_NVIDIA_TENSORRT_MIN_DENSE_MULTIPLY_ADDS",
                             "0");
    EXPECT_EQ(SelectedOps(graph.Get(), /*policy=*/nullptr), 9u);
  }
}

}  // namespace
