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

// What LiteRtCompilerPluginPartition selects, without TensorRT-RTX and without
// a GPU. Like tfl_round_lowering_host_test, this binary provides TensorRT's
// entry points itself (a registry that takes the plugins' registrations and
// nothing else, and the version of the headers), so it starts where
// libtensorrt_rtx.so is not.
//
// PartitionReport.Models partitions the models named in
// LITERT_NVIDIA_PARTITION_REPORT_MODELS, a comma-separated list of .tflite
// files, under the partition policy of the environment
// (LITERT_NVIDIA_TENSORRT_PARTITION_POLICY), and prints for each model one line
//   PARTITION_REPORT {"model": ..., "total_ops": ..., "selected_ops": ...,
//                     "islands": ..., "island_ranges": ..., "unselected": ...}
// of JSON: the ops of the model, how many the plugin selects, the islands they
// form ([subgraph, first op, last op] each) and the ops left on the CPU by op
// code. With LITERT_NVIDIA_PARTITION_REPORT_EXPECT_FULL=1 it fails unless
// every model is selected whole, one island per subgraph. Without the list the
// case is skipped.
//
// A constant kept outside the flatbuffer has no bytes until a runtime maps its
// slice, unless the file of its group lies beside the model, and the plugin
// reads the byte counts of constants. The report gives each constant without
// bytes zeros of its length ("external_stand_ins" counts them): right for a
// check of a constant's size, and zeros to a check of its values.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_c_types_printing.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/buffer_manager.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

namespace {

// Takes the registrations of REGISTER_TENSORRT_PLUGIN and keeps none.
class NoOpPluginRegistry final : public nvinfer1::IPluginRegistry {
 public:
  void setErrorRecorder(nvinfer1::IErrorRecorder* const) noexcept override {}
  nvinfer1::IErrorRecorder* getErrorRecorder() const noexcept override {
    return nullptr;
  }
  bool isParentSearchEnabled() const override { return false; }
  void setParentSearchEnabled(bool const) override {}
  PluginLibraryHandle loadLibrary(
      nvinfer1::AsciiChar const*) noexcept override {
    return nullptr;
  }
  void deregisterLibrary(PluginLibraryHandle) noexcept override {}
  bool registerCreator(nvinfer1::IPluginCreatorInterface&,
                       nvinfer1::AsciiChar const* const) noexcept override {
    return true;
  }
  nvinfer1::IPluginCreatorInterface* const* getAllCreators(
      int32_t* const numCreators) const noexcept override {
    if (numCreators != nullptr) *numCreators = 0;
    return nullptr;
  }
  nvinfer1::IPluginCreatorInterface* getCreator(
      nvinfer1::AsciiChar const* const, nvinfer1::AsciiChar const* const,
      nvinfer1::AsciiChar const* const) noexcept override {
    return nullptr;
  }
  bool deregisterCreator(
      nvinfer1::IPluginCreatorInterface const&) noexcept override {
    return false;
  }
  nvinfer1::IPluginResource* acquirePluginResource(
      nvinfer1::AsciiChar const*,
      nvinfer1::IPluginResource*) noexcept override {
    return nullptr;
  }
  int32_t releasePluginResource(nvinfer1::AsciiChar const*) noexcept override {
    return 0;
  }
  nvinfer1::IPluginCreatorInterface* const* getAllCreatorsRecursive(
      int32_t* const numCreators) noexcept override {
    if (numCreators != nullptr) *numCreators = 0;
    return nullptr;
  }
};

// A case that reaches TensorRT fails here, by name.
[[noreturn]] void TensorRtReached(const char* entry_point) {
  std::fprintf(stderr,
               "diffusion_partition_report_host_test: %s called, and this "
               "target links no TensorRT-RTX\n",
               entry_point);
  std::abort();
}

}  // namespace

// The entry points tensorrt_rtx/stub/nvinfer_rtx.cc forwards to
// libtensorrt_rtx.so, which this target does not link.
extern "C" {

TENSORRTAPI nvinfer1::IPluginRegistry* getPluginRegistry() noexcept {
  static auto* const registry = new NoOpPluginRegistry();
  return registry;
}

TENSORRTAPI void* getPrivateApi_INTERNAL(uint64_t, int32_t) noexcept {
  TensorRtReached("getPrivateApi_INTERNAL");
}

TENSORRTAPI void* createInferBuilder_INTERNAL(void*, int32_t) noexcept {
  TensorRtReached("createInferBuilder_INTERNAL");
}

TENSORRTAPI nvinfer1::IPluginRegistry* getBuilderPluginRegistry(
    nvinfer1::EngineCapability) noexcept {
  TensorRtReached("getBuilderPluginRegistry");
}

TENSORRTAPI bool setInternalLibraryPath(nvinfer1::AsciiChar const*) noexcept {
  TensorRtReached("setInternalLibraryPath");
}

TENSORRTAPI void* createInferRuntime_INTERNAL(void*, int32_t) noexcept {
  TensorRtReached("createInferRuntime_INTERNAL");
}

TENSORRTAPI void* createInferRefitter_INTERNAL(void*, void*, int32_t) noexcept {
  TensorRtReached("createInferRefitter_INTERNAL");
}

TENSORRTAPI nvinfer1::ILogger* getLogger() noexcept {
  TensorRtReached("getLogger");
}

// The version queries answer with the version of the headers: the plugin
// refuses a runtime of another version when it is created, and no case
// depends on the number.
TENSORRTAPI int32_t getInferLibMajorVersion() noexcept {
  return NV_TENSORRT_MAJOR;
}

TENSORRTAPI int32_t getInferLibMinorVersion() noexcept {
  return NV_TENSORRT_MINOR;
}

TENSORRTAPI int32_t getInferLibPatchVersion() noexcept {
  return NV_TENSORRT_PATCH;
}

TENSORRTAPI int32_t getInferLibBuildVersion() noexcept {
  return NV_TENSORRT_BUILD;
}

TENSORRTAPI int32_t getInferLibVersion() noexcept {
  return NV_TENSORRT_VERSION;
}

}  // extern "C"

namespace {

constexpr char kPolicyVariable[] = "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY";
constexpr char kDisableOpsVariable[] = "LITERT_NVIDIA_TENSORRT_DISABLE_OPS";
constexpr char kModelsVariable[] = "LITERT_NVIDIA_PARTITION_REPORT_MODELS";
constexpr char kExpectFullVariable[] =
    "LITERT_NVIDIA_PARTITION_REPORT_EXPECT_FULL";

// Sets (or with nullptr, unsets) a variable for a scope.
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

bool EnvIsOne(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && std::strcmp(value, "1") == 0;
}

// The selected ops of an island: a run of ops, consecutive in the subgraph's
// op order, that the plugin selected with one partition index. LiteRT makes
// one dispatch op, and the plugin one engine, of each.
struct Island {
  size_t first_op = 0;
  size_t last_op = 0;
};

// What a partition of one subgraph selected.
struct SubgraphSelection {
  std::string name;
  size_t total_ops = 0;
  size_t selected_ops = 0;
  std::vector<Island> islands;
  // The ops left on the CPU, counted by op code name.
  std::map<std::string, size_t> unselected;
};

SubgraphSelection Summarize(
    LiteRtSubgraphT& subgraph,
    const std::vector<LiteRtOpWithPartitionIndex>& selected) {
  std::map<LiteRtOp, LiteRtParamIndex> partition_of;
  for (const auto& entry : selected) partition_of[entry.first] = entry.second;
  const litert::compiler::Subgraph graph(LrtGetCompilerContext(), &subgraph);
  SubgraphSelection selection;
  selection.name = std::string(graph.Name());
  // The partition index of the island being walked, if the walk is in one.
  std::optional<LiteRtParamIndex> island_partition;
  size_t index = 0;
  for (const auto& op : graph.Ops()) {
    std::optional<LiteRtParamIndex> partition;
    if (const auto it = partition_of.find(op.Get()); it != partition_of.end()) {
      partition = it->second;
    }
    if (partition.has_value()) {
      ++selection.selected_ops;
      if (partition != island_partition) {
        selection.islands.push_back({index, index});
      } else {
        selection.islands.back().last_op = index;
      }
    } else {
      const std::string code(litert::GetOpCodeStringView(op.Code()));
      ++selection.unselected[code];
    }
    island_partition = partition;
    ++index;
  }
  selection.total_ops = index;
  return selection;
}

// Gives each constant of `model` that is kept outside the flatbuffer and has
// no bytes a view of `zeros`, which the caller keeps alive as long as the
// model. Returns how many constants got one.
size_t AttachExternalStandIns(LiteRtModelT& model,
                              std::vector<uint8_t>& zeros) {
  using BufferId = litert::internal::BufferManager::BufferId;
  litert::internal::BufferManager* buffers = model.Buffers();
  std::vector<std::pair<BufferId, size_t>> missing;
  size_t largest = 0;
  for (BufferId id = 1; id < buffers->NumBuffers(); ++id) {
    auto context = buffers->GetContext(id);
    if (!context || !context->get().external.has_value()) continue;
    auto bytes = buffers->GetBuffer(id);
    if (bytes && bytes->Size() != 0) continue;
    const size_t length = static_cast<size_t>(context->get().external->length);
    missing.push_back({id, length});
    if (length > largest) largest = length;
  }
  zeros.assign(largest, 0);
  size_t attached = 0;
  for (const auto& [id, length] : missing) {
    if (buffers->SetNonOwnedBuffer(
            id, litert::BufferRef<uint8_t>(zeros.data(), length))) {
      ++attached;
    }
  }
  return attached;
}

std::vector<std::string> SplitCommaList(const char* list) {
  std::vector<std::string> items;
  if (list == nullptr) return items;
  const std::string text(list);
  size_t begin = 0;
  while (begin <= text.size()) {
    size_t end = text.find(',', begin);
    if (end == std::string::npos) end = text.size();
    if (end > begin) items.push_back(text.substr(begin, end - begin));
    begin = end + 1;
  }
  return items;
}

std::string BaseName(const std::string& path) {
  const size_t separator = path.find_last_of("/\\");
  return separator == std::string::npos ? path : path.substr(separator + 1);
}

// `text` as a JSON string literal.
std::string JsonString(const std::string& text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      char escaped[8];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x",
                    static_cast<unsigned>(static_cast<unsigned char>(c)));
      out += escaped;
    } else {
      out += c;
    }
  }
  out += '"';
  return out;
}

// A chain of unary ops of `codes` over tensors of `type` and `dims`, from the
// subgraph's input to its output.
LiteRtSubgraphT& AddUnaryChain(LiteRtModelT& model,
                               const std::vector<LiteRtOpCode>& codes,
                               LiteRtElementType type,
                               const std::vector<int32_t>& dims) {
  auto& graph = model.EmplaceSubgraph();
  auto* value = &graph.EmplaceTensor();
  value->SetType(MakeRankedTensorType(type, dims));
  graph.Inputs().push_back(value);
  for (const LiteRtOpCode code : codes) {
    auto& output = graph.EmplaceTensor();
    output.SetType(MakeRankedTensorType(type, dims));
    auto& op = graph.EmplaceOp();
    op.SetOpCode(code);
    // ROUND has no builtin options.
    tflite::BuiltinOptionsUnion options;
    if (code == kLiteRtOpCodeTflExp) options.Set(tflite::ExpOptionsT{});
    litert::internal::SetTflOptions(op, std::move(options));
    litert::internal::AttachInput(value, op);
    litert::internal::AttachOutput(&output, op);
    value = &output;
  }
  graph.Outputs().push_back(value);
  return graph;
}

class PartitionHostTest : public testing::Test {
 protected:
  void SetUp() override {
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
  }

  // What a partition of `graph` selects under the environment as it is.
  SubgraphSelection Partition(LiteRtSubgraphT& graph) {
    LiteRtOpListT selected;
    EXPECT_EQ(api_->compiler_plugin_partition(plugin_, /*soc_model=*/nullptr,
                                              &graph, &selected),
              kLiteRtStatusOk);
    return Summarize(graph, selected.Values());
  }

  const LiteRtCompilerPluginInterface_V1* api_ = nullptr;
  LiteRtCompilerPlugin plugin_ = nullptr;

 private:
  // No case makes a TensorRT call: without an AOT cache directory the plugin
  // names no configuration.
  ScopedTestEnv no_aot_cache_{"LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR", nullptr};
};

// The counts of the report over a graph whose selection is known: seventeen
// unary ops over a 64 KiB tensor, the ninth of another op code.
class PartitionCounts : public PartitionHostTest {
 private:
  ScopedTestEnv no_policy_{kPolicyVariable, nullptr};
  ScopedTestEnv no_enabled_ops_{"LITERT_NVIDIA_TENSORRT_ENABLE_OPS", nullptr};
};

TEST_F(PartitionCounts, SelectedWholeIsOneIsland) {
  LiteRtModelT model;
  std::vector<LiteRtOpCode> codes(17, kLiteRtOpCodeTflExp);
  codes[8] = kLiteRtOpCodeTflRound;
  auto& graph =
      AddUnaryChain(model, codes, kLiteRtElementTypeFloat32, {128, 128});
  ScopedTestEnv no_disabled_ops(kDisableOpsVariable, nullptr);
  const SubgraphSelection selection = Partition(graph);
  EXPECT_EQ(selection.total_ops, 17u);
  EXPECT_EQ(selection.selected_ops, 17u);
  ASSERT_EQ(selection.islands.size(), 1u);
  EXPECT_EQ(selection.islands[0].first_op, 0u);
  EXPECT_EQ(selection.islands[0].last_op, 16u);
  EXPECT_TRUE(selection.unselected.empty());
}

TEST_F(PartitionCounts, AnOpLeftOnTheCpuSplitsTheIslands) {
  LiteRtModelT model;
  std::vector<LiteRtOpCode> codes(17, kLiteRtOpCodeTflExp);
  codes[8] = kLiteRtOpCodeTflRound;
  auto& graph =
      AddUnaryChain(model, codes, kLiteRtElementTypeFloat32, {128, 128});
  ScopedTestEnv disabled_ops(kDisableOpsVariable, "round");
  const SubgraphSelection selection = Partition(graph);
  EXPECT_EQ(selection.total_ops, 17u);
  EXPECT_EQ(selection.selected_ops, 16u);
  ASSERT_EQ(selection.islands.size(), 2u);
  EXPECT_EQ(selection.islands[0].first_op, 0u);
  EXPECT_EQ(selection.islands[0].last_op, 7u);
  EXPECT_EQ(selection.islands[1].first_op, 9u);
  EXPECT_EQ(selection.islands[1].last_op, 16u);
  const std::map<std::string, size_t> expected = {
      {std::string(litert::GetOpCodeStringView(kLiteRtOpCodeTflRound)), 1}};
  EXPECT_EQ(selection.unselected, expected);
}

using PartitionReport = PartitionHostTest;

TEST_F(PartitionReport, Models) {
  const std::vector<std::string> paths =
      SplitCommaList(std::getenv(kModelsVariable));
  if (paths.empty()) {
    GTEST_SKIP() << kModelsVariable << " names no model";
  }
  const bool expect_full = EnvIsOne(kExpectFullVariable);
  const char* policy_value = std::getenv(kPolicyVariable);
  const std::string policy = policy_value != nullptr && policy_value[0] != '\0'
                                 ? policy_value
                                 : "default";
  for (const std::string& path : paths) {
    SCOPED_TRACE(BaseName(path));
    auto loaded = litert::internal::LoadModelFromFile(path);
    ASSERT_TRUE(loaded.HasValue()) << loaded.Error().Message();
    LiteRtModelT& model = **loaded;
    std::vector<uint8_t> zeros;
    const size_t stand_ins = AttachExternalStandIns(model, zeros);

    size_t total_ops = 0;
    size_t selected_ops = 0;
    size_t islands = 0;
    std::string island_ranges;
    std::map<std::string, size_t> unselected;
    const size_t num_subgraphs = model.NumSubgraphs();
    for (size_t s = 0; s < num_subgraphs; ++s) {
      const SubgraphSelection selection = Partition(model.Subgraph(s));
      total_ops += selection.total_ops;
      selected_ops += selection.selected_ops;
      islands += selection.islands.size();
      for (const Island& island : selection.islands) {
        if (!island_ranges.empty()) island_ranges += ",";
        island_ranges += "[" + std::to_string(s) + "," +
                         std::to_string(island.first_op) + "," +
                         std::to_string(island.last_op) + "]";
      }
      for (const auto& [code, count] : selection.unselected) {
        unselected[code] += count;
      }
      if (expect_full) {
        EXPECT_EQ(selection.selected_ops, selection.total_ops)
            << "subgraph " << s << " `" << selection.name << "`";
        EXPECT_EQ(selection.islands.size(), 1u)
            << "subgraph " << s << " `" << selection.name << "`";
      }
    }
    std::string unselected_json;
    for (const auto& [code, count] : unselected) {
      if (!unselected_json.empty()) unselected_json += ",";
      unselected_json += JsonString(code) + ":" + std::to_string(count);
    }
    std::printf(
        "PARTITION_REPORT {\"model\":%s,\"policy\":%s,\"subgraphs\":%zu,"
        "\"total_ops\":%zu,\"selected_ops\":%zu,\"islands\":%zu,"
        "\"external_stand_ins\":%zu,\"island_ranges\":[%s],"
        "\"unselected\":{%s}}\n",
        JsonString(BaseName(path)).c_str(), JsonString(policy).c_str(),
        num_subgraphs, total_ops, selected_ops, islands, stand_ins,
        island_ranges.c_str(), unselected_json.c_str());
    std::fflush(stdout);
  }
}

}  // namespace
