// Copyright 2024 Google LLC.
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

#include "litert/compiler/plugin/compiler_plugin.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <initializer_list>
#include <ios>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_builder.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/options/litert_compiler_options.h"
#include "litert/cc/internal/litert_handle.h"
#include "litert/cc/internal/litert_op_options.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_opaque_options.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_compiler_options.h"
#include "litert/core/build_stamp.h"
#include "litert/core/filesystem.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/model/model_serialize.h"
#include "litert/core/model/subgraph_refs.h"
#include "litert/core/options.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/common.h"
#include "litert/test/load_test_model.h"
#include "litert/test/matchers.h"
#include "litert/tools/dump.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "tflite/converter/schema/schema_generated.h"
#include "tflite/interpreter.h"

namespace litert::internal {
namespace {

using ::testing::ElementsAre;
using testing::UniqueTestDirectory;

constexpr absl::string_view kTestPluginSearchPath = "vendors/examples";

constexpr absl::string_view kTestManufacturer = "ExampleSocManufacturer";
constexpr absl::string_view kTestModels = "ExampleSocModel";

using testing::GetLiteRtPath;

TEST(CompilerPluginTest, LoadTestPlugin) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  ASSERT_EQ(plugins->size(), 1);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);
  ASSERT_EQ(plugins->front().SocModels().size(), 1);
  EXPECT_EQ(plugins->front().SocModels().front(), kTestModels);
}

TEST(CompilerPluginTest, FindTestPluginOk) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin,
      CompilerPlugin::FindPlugin(kTestManufacturer,
                                 {GetLiteRtPath(kTestPluginSearchPath)}));
  EXPECT_EQ(plugin.SocManufacturer(), kTestManufacturer);
}

TEST(CompilerPluginTest, FindTestPluginWithOptionsOk) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  auto litert_options = Options::Create();
  auto compiler_options = CompilerOptions::Create();
  compiler_options->SetPartitionStrategy(
      kLiteRtCompilerOptionsPartitionStrategyDefault);
  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(
      compiler_options->Get(), &identifier, &payload, &payload_deleter));
  LiteRtOpaqueOptions opaque_opts = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_opts));
  auto opaque_compiler_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  litert_options->AddOpaqueOptions(std::move(opaque_compiler_options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_built_options,
                              litert::internal::LiteRtOptionsPtrBuilder::Build(
                                  *litert_options, env.GetHolder()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin,
      CompilerPlugin::FindPlugin(kTestManufacturer,
                                 {GetLiteRtPath(kTestPluginSearchPath)},
                                 /*env=*/nullptr, litert_built_options.get()));
  EXPECT_EQ(plugin.SocManufacturer(), kTestManufacturer);
}

TEST(CompilerPluginTest, GetOptionsFromTestPluginOk) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  auto litert_options = Options::Create();
  auto compiler_options = CompilerOptions::Create();
  compiler_options->SetPartitionStrategy(
      kLiteRtCompilerOptionsPartitionStrategyWeaklyConnected);
  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(
      compiler_options->Get(), &identifier, &payload, &payload_deleter));
  LiteRtOpaqueOptions opaque_opts = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_opts));
  auto opaque_compiler_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  litert_options->AddOpaqueOptions(std::move(opaque_compiler_options));
  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_built_options,
                              litert::internal::LiteRtOptionsPtrBuilder::Build(
                                  *litert_options, env.GetHolder()));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin,
      CompilerPlugin::FindPlugin(kTestManufacturer,
                                 {GetLiteRtPath(kTestPluginSearchPath)},
                                 /*env=*/nullptr, litert_built_options.get()));

  auto compiler_options_from_plugin = plugin.CompilerOptions();
  ASSERT_TRUE(compiler_options_from_plugin);
  EXPECT_EQ(compiler_options_from_plugin->partition_strategy,
            kLiteRtCompilerOptionsPartitionStrategyWeaklyConnected);
}

TEST(CompilerPluginTest, FindTestPluginNotFound) {
  auto plugin =
      CompilerPlugin::FindPlugin("not_a_soc", {kTestPluginSearchPath});
  EXPECT_FALSE(plugin);
}

TEST(CompilerPluginTest, LoadTestPluginWithMalformed) {
  const auto dir = UniqueTestDirectory::Create();
  ASSERT_TRUE(dir);
  Touch(Join({dir->Str(), "notLibLiteRt.so"}));

  auto plugins = CompilerPlugin::LoadPlugins({dir->Str()});

  ASSERT_EQ(plugins->size(), 0);
}

TEST(CompilerPluginTest, MultipleValidPlugins) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath),
                                   GetLiteRtPath(kTestPluginSearchPath)});

  ASSERT_EQ(plugins->size(), 2);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);
  EXPECT_EQ(plugins->back().SocManufacturer(), kTestManufacturer);
}

TEST(CompilerPluginTest, MoveAssign) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  ASSERT_EQ(plugins->size(), 1);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);

  CompilerPlugin other = std::move(plugins->front());

  EXPECT_EQ(other.SocManufacturer(), kTestManufacturer);
}

TEST(CompilerPluginTest, MoveConstruct) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  ASSERT_EQ(plugins->size(), 1);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);

  CompilerPlugin other(std::move(plugins->front()));

  EXPECT_EQ(other.SocManufacturer(), kTestManufacturer);
}

TEST(CompilerPluginTest, SocModels) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);

  EXPECT_THAT(plugins->front().SocModels(),
              ::testing::ElementsAreArray({kTestModels}));
}

TEST(CompilerPluginTest, SdkVersion) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);

  auto sdk_version = plugins->front().SdkVersion();
  ASSERT_TRUE(sdk_version);
  EXPECT_EQ(*sdk_version, "1.0.0-example");
}

TEST(CompilerPluginTest, Partition) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);

  auto model = testing::LoadTestFileModel("mul_simple.tflite");
  auto subgraph = model.MainSubgraph();
  auto ops = plugins->front().Partition(subgraph->Get());
  ASSERT_TRUE(ops);

  EXPECT_EQ(ops->size(), 2);
}

TEST(CompilerPluginTest, Compile) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);

  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  auto& model = *model_wrap.Get();

  auto result = plugins->front().Compile(&model, "JustInTime");
  ASSERT_TRUE(result);

  auto byte_code = result->ByteCode();
  ASSERT_TRUE(byte_code && byte_code->Size() > 0);

  auto num_calls = result->NumCalls();
  ASSERT_TRUE(num_calls);
  ASSERT_EQ(*num_calls, 1);

  auto call_info = result->CallInfo(0);
  ASSERT_TRUE(call_info);

  auto handle_or = result->GetHandle(0);
  ASSERT_TRUE(handle_or.HasValue());
  EXPECT_NE(handle_or.Value(), nullptr);
}

TEST(CompilerPluginTest, CompileNonPartitionedModel) {
  LiteRtModelT model;
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  EXPECT_EQ(plugins->front().SocManufacturer(), kTestManufacturer);
  auto result = plugins->front().Compile(&model, kTestModels);
  ASSERT_TRUE(result);
}

TEST(CompilerPluginTest, Dump) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);

  std::stringstream dump;
  Dump(plugins->front(), dump);

  ASSERT_EQ(dump.str(),
            "SocManufacturer: ExampleSocManufacturer\nSocModels: { "
            "ExampleSocModel }\n");
}

TEST(PartitionModelTest, Simple) {
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  auto& model = *model_wrap.Get();

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();

  auto partition_result = PartitionModel(plugin, model);
  ASSERT_TRUE(partition_result);
  ASSERT_EQ(model.NumSubgraphs(), 1);

  const auto& [ops, new_model] = *partition_result;

  EXPECT_EQ(ops.size(), 1);
  EXPECT_EQ(ops.front()->OpCode(), kLiteRtOpCodeTflCustom);

  EXPECT_EQ(new_model.NumSubgraphs(), 1);
  EXPECT_EQ(new_model.Subgraphs().front()->Ops().size(), 2);
}

TEST(PartitionModelTest, PartitionDirect) {
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  auto& model = *model_wrap.Get();

  std::vector<LiteRtOpWithPartitionIndex> selected_ops = {
      {model.MainSubgraph()->Ops().front(), 0},
      {model.MainSubgraph()->Ops().back(), 0}};

  auto partition_result = PartitionModelDirect(std::move(selected_ops), model);
  ASSERT_TRUE(partition_result);
  ASSERT_EQ(model.NumSubgraphs(), 1);

  const auto& [ops, new_model] = *partition_result;

  EXPECT_EQ(ops.size(), 1);
  EXPECT_EQ(ops.front()->OpCode(), kLiteRtOpCodeTflCustom);

  EXPECT_EQ(new_model.NumSubgraphs(), 1);
  EXPECT_EQ(new_model.Subgraphs().front()->Ops().size(), 2);
}

TEST(PartitionModelTest, MultiSubgraph) {
  auto model_wrap = testing::LoadTestFileModel("multi_subgraph_mul.tflite");
  auto& model = *model_wrap.Get();

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();

  auto partition_result = PartitionModel(plugin, model);
  ASSERT_TRUE(partition_result);
  ASSERT_EQ(model.NumSubgraphs(), 2);

  const auto& [ops, new_model] = *partition_result;

  EXPECT_EQ(ops.size(), 2);
  EXPECT_EQ(ops.front()->OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_EQ(ops.back()->OpCode(), kLiteRtOpCodeTflCustom);

  EXPECT_EQ(model.NumSubgraphs(), 2);
  EXPECT_EQ(new_model.Subgraphs().front()->Ops().size(), 1);
  EXPECT_EQ(new_model.Subgraphs().back()->Ops().size(), 1);
}

TEST(PartitionModelTest, MultiSubgraphWithSelectedSubgraphs) {
  auto model_wrap = testing::LoadTestFileModel("multi_subgraph_mul.tflite");
  auto& model = *model_wrap.Get();

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();

  auto partition_result = PartitionModel(plugin, model, kTestModels, {1});
  ASSERT_TRUE(partition_result);
  ASSERT_EQ(model.NumSubgraphs(), 2);

  const auto& [ops, new_model] = *partition_result;

  EXPECT_EQ(ops.size(), 1);
  EXPECT_EQ(ops.front()->OpCode(), kLiteRtOpCodeTflCustom);

  EXPECT_EQ(new_model.NumSubgraphs(), 1);
  EXPECT_EQ(new_model.Subgraphs().front()->Ops().size(), 1);
}

TEST(PartitionModelTest, ProtectedCpuCall) {
  // Construct a model with a mul op inside a cpu_call.
  // The plugin should NOT take the cpu_call, and it should be inlined.
  LiteRtModelT model;
  auto& main_subgraph = model.EmplaceSubgraph();
  auto& decomp_subgraph = model.EmplaceSubgraph();

  // Create tensors for mul in decomp.
  auto& t1 = decomp_subgraph.EmplaceTensor();
  t1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
  auto& t2 = decomp_subgraph.EmplaceTensor();
  t2.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
  auto& t3 = decomp_subgraph.EmplaceTensor();
  t3.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));

  decomp_subgraph.Inputs().push_back(&t1);
  decomp_subgraph.Inputs().push_back(&t2);
  decomp_subgraph.Outputs().push_back(&t3);

  auto& mul_op = decomp_subgraph.EmplaceOp();
  mul_op.SetOpCode(kLiteRtOpCodeTflMul);
  AttachInput(&t1, mul_op);
  AttachInput(&t2, mul_op);
  AttachOutput(&t3, mul_op);

  // Create tensors for composite in main.
  auto& main_t1 = main_subgraph.EmplaceTensor();
  main_t1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
  auto& main_t2 = main_subgraph.EmplaceTensor();
  main_t2.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
  auto& main_t3 = main_subgraph.EmplaceTensor();
  main_t3.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));

  main_subgraph.Inputs().push_back(&main_t1);
  main_subgraph.Inputs().push_back(&main_t2);
  main_subgraph.Outputs().push_back(&main_t3);

  auto& cpu_call_op = main_subgraph.EmplaceOp();
  cpu_call_op.SetOpCode(kLiteRtOpCodeShloComposite);
  AttachInput(&main_t1, cpu_call_op);
  AttachInput(&main_t2, cpu_call_op);
  AttachOutput(&main_t3, cpu_call_op);

  // Set composite options.
  // Use index 1 as decomp_subgraph is the second subgraph created.
  tflite::StableHLOCompositeOptionsT options;
  options.name = std::string(CompositeOptions::kCpuCall);
  options.decomposition_subgraph_index = 1;

  internal::TflOptions2 tfl_options;
  tfl_options.type = ::tflite::BuiltinOptions2_StableHLOCompositeOptions;
  tfl_options.Set(std::move(options));
  litert::internal::SetTflOptions2(cpu_call_op, std::move(tfl_options));

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();

  auto partition_result = PartitionModel(plugin, model);
  ASSERT_TRUE(partition_result);

  // The cpu_call should be inlined, so the main subgraph should have the mul op
  // instead of a custom op.
  ASSERT_EQ(model.NumSubgraphs(), 1);
  auto& final_subgraph = *model.MainSubgraph();

  // The mul op should be there.
  ASSERT_EQ(final_subgraph.Ops().size(), 1);
  EXPECT_EQ(final_subgraph.Ops().front()->OpCode(), kLiteRtOpCodeTflMul);

  // No custom ops should be in the partition result.
  const auto& [ops, new_model] = *partition_result;
  EXPECT_TRUE(ops.empty());
  EXPECT_EQ(new_model.NumSubgraphs(), 0);
}

void BuildMulAddMulModel(LiteRtModelT& model) {
  auto& subgraph = model.EmplaceSubgraph();

  auto& t_in = subgraph.EmplaceTensor();
  t_in.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
  auto& t_tmp1 = subgraph.EmplaceTensor();
  t_tmp1.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
  auto& t_tmp2 = subgraph.EmplaceTensor();
  t_tmp2.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
  auto& t_out = subgraph.EmplaceTensor();
  t_out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));

  subgraph.Inputs().push_back(&t_in);
  subgraph.Outputs().push_back(&t_out);

  auto& mul1 = subgraph.EmplaceOp();
  mul1.SetOpCode(kLiteRtOpCodeTflMul);
  AttachInput(&t_in, mul1);
  AttachInput(&t_in, mul1);
  AttachOutput(&t_tmp1, mul1);

  auto& add = subgraph.EmplaceOp();
  add.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&t_tmp1, add);
  AttachInput(&t_tmp1, add);
  AttachOutput(&t_tmp2, add);

  auto& mul2 = subgraph.EmplaceOp();
  mul2.SetOpCode(kLiteRtOpCodeTflMul);
  AttachInput(&t_tmp2, mul2);
  AttachInput(&t_tmp2, mul2);
  AttachOutput(&t_out, mul2);
}

TEST(PartitionModelTest, MaxPartitionsSuccess) {
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  auto& model = *model_wrap.Get();

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  auto litert_options = Options::Create();
  ASSERT_TRUE(litert_options);
  auto compiler_options = CompilerOptions::Create();
  ASSERT_TRUE(compiler_options);
  LITERT_ASSERT_OK(compiler_options->SetMaxPartitions(1));

  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(
      compiler_options->Get(), &identifier, &payload, &payload_deleter));
  LiteRtOpaqueOptions opaque_opts = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_opts));
  auto opaque_compiler_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  litert_options->AddOpaqueOptions(std::move(opaque_compiler_options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_built_options,
                              litert::internal::LiteRtOptionsPtrBuilder::Build(
                                  *litert_options, env.GetHolder()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin,
      CompilerPlugin::FindPlugin(kTestManufacturer,
                                 {GetLiteRtPath(kTestPluginSearchPath)},
                                 /*env=*/nullptr, litert_built_options.get()));

  auto partition_result = PartitionModel(plugin, model);
  ASSERT_TRUE(partition_result);
  ASSERT_EQ(model.NumSubgraphs(), 1);

  const auto& [ops, new_model] = *partition_result;
  EXPECT_EQ(ops.size(), 1);
  EXPECT_EQ(new_model.NumSubgraphs(), 1);
}

TEST(PartitionModelTest, MaxPartitionsFail) {
  LiteRtModelT model;
  BuildMulAddMulModel(model);

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  auto litert_options = Options::Create();
  ASSERT_TRUE(litert_options);
  auto compiler_options = CompilerOptions::Create();
  ASSERT_TRUE(compiler_options);
  LITERT_ASSERT_OK(compiler_options->SetMaxPartitions(1));

  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(
      compiler_options->Get(), &identifier, &payload, &payload_deleter));
  LiteRtOpaqueOptions opaque_opts = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_opts));
  auto opaque_compiler_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  litert_options->AddOpaqueOptions(std::move(opaque_compiler_options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_built_options,
                              litert::internal::LiteRtOptionsPtrBuilder::Build(
                                  *litert_options, env.GetHolder()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin,
      CompilerPlugin::FindPlugin(kTestManufacturer,
                                 {GetLiteRtPath(kTestPluginSearchPath)},
                                 /*env=*/nullptr, litert_built_options.get()));

  auto partition_result = PartitionModel(plugin, model);
  EXPECT_FALSE(partition_result);
  EXPECT_EQ(partition_result.Error().Status(),
            kLiteRtStatusErrorRuntimeFailure);
}

TEST(PartitionModelTest, MaxPartitionsSuccessLimit2) {
  LiteRtModelT model;
  BuildMulAddMulModel(model);

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  auto litert_options = Options::Create();
  ASSERT_TRUE(litert_options);
  auto compiler_options = CompilerOptions::Create();
  ASSERT_TRUE(compiler_options);
  LITERT_ASSERT_OK(compiler_options->SetMaxPartitions(2));

  const char* identifier;
  void* payload = nullptr;
  void (*payload_deleter)(void*) = nullptr;
  LITERT_ASSERT_OK(LrtGetOpaqueCompilerOptionsData(
      compiler_options->Get(), &identifier, &payload, &payload_deleter));
  LiteRtOpaqueOptions opaque_opts = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(identifier, payload,
                                             payload_deleter, &opaque_opts));
  auto opaque_compiler_options =
      litert::OpaqueOptions::WrapCObject(opaque_opts, litert::OwnHandle::kYes);
  litert_options->AddOpaqueOptions(std::move(opaque_compiler_options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_built_options,
                              litert::internal::LiteRtOptionsPtrBuilder::Build(
                                  *litert_options, env.GetHolder()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin,
      CompilerPlugin::FindPlugin(kTestManufacturer,
                                 {GetLiteRtPath(kTestPluginSearchPath)},
                                 /*env=*/nullptr, litert_built_options.get()));

  auto partition_result = PartitionModel(plugin, model);
  ASSERT_TRUE(partition_result);
  ASSERT_EQ(model.NumSubgraphs(), 1);

  const auto& [ops, new_model] = *partition_result;
  EXPECT_EQ(ops.size(), 2);
  EXPECT_EQ(new_model.NumSubgraphs(), 2);
}

Expected<PartitionResult> PartitionModelWithOptions(
    LiteRtModelT& model, const Options& options,
    const absl::flat_hash_set<uint32_t>& subgraphs_to_partition = {}) {
  LITERT_ASSIGN_OR_RETURN(auto env, litert::Environment::Create({}));
  LITERT_ASSIGN_OR_RETURN(auto built_options,
                          litert::internal::LiteRtOptionsPtrBuilder::Build(
                              options, env.GetHolder()));
  LITERT_ASSIGN_OR_RETURN(
      auto plugin,
      CompilerPlugin::FindPlugin(kTestManufacturer,
                                 {GetLiteRtPath(kTestPluginSearchPath)},
                                 /*env=*/nullptr, built_options.get()));
  return PartitionModel(plugin, model, /*soc_model=*/"",
                        subgraphs_to_partition);
}

TEST(PartitionModelTest, AcyclicStrategySplitsSkipConnectionCycleTrap) {
  // `mul1(selected) -> add(CPU) -> mul2(selected)` with skip edge `mul1 ->
  // mul2` must split into 2 acyclic partitions rather than merging across
  // `add`.
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  const auto type = MakeRankedTensorType(kLiteRtElementTypeFloat32, {1});
  auto make_tensor = [&]() -> LiteRtTensorT* {
    auto& t = subgraph.EmplaceTensor();
    t.SetType(type);
    return &t;
  };
  auto* t_in = make_tensor();
  auto* t_m1 = make_tensor();
  auto* t_add = make_tensor();
  auto* t_out = make_tensor();
  subgraph.Inputs().push_back(t_in);
  subgraph.Outputs().push_back(t_out);

  auto add_op = [&](LiteRtOpCode code, LiteRtTensorT* lhs, LiteRtTensorT* rhs,
                    LiteRtTensorT* out) {
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(code);
    AttachInput(lhs, op);
    AttachInput(rhs, op);
    AttachOutput(out, op);
  };
  add_op(kLiteRtOpCodeTflMul, t_in, t_in, t_m1);
  add_op(kLiteRtOpCodeTflAdd, t_m1, t_m1, t_add);
  add_op(kLiteRtOpCodeTflMul, t_m1, t_add, t_out);

  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& compiler_options,
                              litert_options.GetCompilerOptions());
  LITERT_ASSERT_OK(compiler_options.SetPartitionStrategy(
      kLiteRtCompilerOptionsPartitionStrategyAcyclic));

  LITERT_ASSERT_OK_AND_ASSIGN(auto partition_result,
                              PartitionModelWithOptions(model, litert_options));
  const auto& [dispatch_ops, sliced_model] = partition_result;
  EXPECT_EQ(dispatch_ops.size(), 2);
  EXPECT_EQ(sliced_model.NumSubgraphs(), 2);

  const auto& main_ops = model.MainSubgraph()->Ops();
  ASSERT_EQ(main_ops.size(), 3);
  EXPECT_EQ(main_ops[0]->OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_EQ(main_ops[1]->OpCode(), kLiteRtOpCodeTflAdd);
  EXPECT_EQ(main_ops[2]->OpCode(), kLiteRtOpCodeTflCustom);
}

TEST(PartitionModelTest, InvalidPartitionStrategyInOpaqueOptionsFails) {
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto litert_options, Options::Create());

  static constexpr char kBadToml[] = "partition_strategy = 99\n";
  LiteRtOpaqueOptions opaque_opts = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateOpaqueOptions(
      LrtGetCompilerOptionsIdentifier(), const_cast<char*>(kBadToml),
      +[](void*) {}, &opaque_opts));
  LITERT_ASSERT_OK(
      litert_options.AddOpaqueOptions(litert::OpaqueOptions::WrapCObject(
          opaque_opts, litert::OwnHandle::kYes)));

  auto partition_result =
      PartitionModelWithOptions(*model_wrap.Get(), litert_options);
  EXPECT_FALSE(partition_result);
  EXPECT_EQ(partition_result.Error().Status(),
            kLiteRtStatusErrorInvalidArgument);
}

void BuildChainSubgraph(LiteRtSubgraphT& subgraph,
                        const std::vector<LiteRtOpCode>& op_codes) {
  const auto type = MakeRankedTensorType(kLiteRtElementTypeFloat32, {1});
  auto& t_in = subgraph.EmplaceTensor();
  t_in.SetType(type);
  subgraph.Inputs().push_back(&t_in);

  LiteRtTensorT* prev = &t_in;
  for (LiteRtOpCode op_code : op_codes) {
    auto& t_out = subgraph.EmplaceTensor();
    t_out.SetType(type);
    auto& op = subgraph.EmplaceOp();
    op.SetOpCode(op_code);
    AttachInput(prev, op);
    AttachInput(prev, op);
    AttachOutput(&t_out, op);
    prev = &t_out;
  }
  subgraph.Outputs().push_back(prev);
}

void BuildChainModel(LiteRtModelT& model,
                     const std::vector<LiteRtOpCode>& op_codes) {
  BuildChainSubgraph(model.EmplaceSubgraph(), op_codes);
}

// Builds a 2-subgraph model whose main subgraph calls a composite `name`
// backed by `decomp_ops`, followed by any `trailing_main_ops`. When
// `mismatch_io` is true, an extra unused input is added to the decomp subgraph
// so `InlineSubgraph` fails.
void BuildCompositeModel(LiteRtModelT& model, absl::string_view name,
                         const std::vector<LiteRtOpCode>& decomp_ops,
                         const std::vector<LiteRtOpCode>& trailing_main_ops =
                             {},
                         bool mismatch_io = false) {
  auto& main_sg = model.EmplaceSubgraph();
  auto& decomp_sg = model.EmplaceSubgraph();
  BuildChainSubgraph(decomp_sg, decomp_ops);
  const auto type = MakeRankedTensorType(kLiteRtElementTypeFloat32, {1});
  if (mismatch_io) {
    auto& extra_in = decomp_sg.EmplaceTensor();
    extra_in.SetType(type);
    decomp_sg.Inputs().push_back(&extra_in);
  }

  auto& m_in = main_sg.EmplaceTensor();
  m_in.SetType(type);
  auto& m_comp_out = main_sg.EmplaceTensor();
  m_comp_out.SetType(type);
  main_sg.Inputs().push_back(&m_in);

  auto& comp_op = main_sg.EmplaceOp();
  comp_op.SetOpCode(kLiteRtOpCodeShloComposite);
  AttachInput(&m_in, comp_op);
  AttachOutput(&m_comp_out, comp_op);

  tflite::StableHLOCompositeOptionsT comp_opts;
  comp_opts.name = std::string(name);
  comp_opts.decomposition_subgraph_index = 1;
  internal::TflOptions2 tfl_options;
  tfl_options.type = ::tflite::BuiltinOptions2_StableHLOCompositeOptions;
  tfl_options.Set(std::move(comp_opts));
  litert::internal::SetTflOptions2(comp_op, std::move(tfl_options));

  LiteRtTensorT* prev = &m_comp_out;
  for (LiteRtOpCode op_code : trailing_main_ops) {
    auto& t_out = main_sg.EmplaceTensor();
    t_out.SetType(type);
    auto& op = main_sg.EmplaceOp();
    op.SetOpCode(op_code);
    AttachInput(prev, op);
    AttachInput(prev, op);
    AttachOutput(&t_out, op);
    prev = &t_out;
  }
  main_sg.Outputs().push_back(prev);
}

Expected<Options> MakeRejectPartialOptions(bool reject_partial,
                                           size_t max_partitions = 0) {
  LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
  LITERT_ASSIGN_OR_RETURN(auto& compiler_options, options.GetCompilerOptions());
  LITERT_RETURN_IF_ERROR(
      compiler_options.SetRejectPartialCompilation(reject_partial));
  if (max_partitions > 0) {
    LITERT_RETURN_IF_ERROR(compiler_options.SetMaxPartitions(max_partitions));
  }
  return options;
}

template <typename T>
void ExpectPartialCompilationRejected(const Expected<T>& result,
                                      absl::string_view expected_substr) {
  ASSERT_FALSE(result.HasValue());
  EXPECT_EQ(result.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
  EXPECT_THAT(result.Error().Message(), ::testing::HasSubstr(expected_substr));
}

TEST(PartitionModelTest, RejectPartialCompilationAllOpsSelectedSucceeds) {
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  auto& model = *model_wrap.Get();

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options, MakeRejectPartialOptions(/*reject_partial=*/true,
                                             /*max_partitions=*/1));
  LITERT_ASSERT_OK_AND_ASSIGN(auto partition_result,
                              PartitionModelWithOptions(model, options));
  EXPECT_EQ(partition_result.first.size(), 1);
  EXPECT_EQ(partition_result.second.NumSubgraphs(), 1);
  ASSERT_EQ(model.MainSubgraph()->Ops().size(), 1);
  EXPECT_EQ(model.MainSubgraph()->Ops().front()->OpCode(),
            kLiteRtOpCodeTflCustom);
}

TEST(PartitionModelTest, RejectPartialCompilationFailsOnUnselectedOps) {
  struct Case {
    const char* name;
    std::vector<LiteRtOpCode> ops;
    size_t max_partitions;
    const char* expected_msg;
  };
  const Case kCases[] = {
      // Head/tail unsupported ops still yield 1 partition with
      // max_partitions=1, so reject_partial_compilation is needed to fail.
      {"head_unsupported",
       {kLiteRtOpCodeTflAdd, kLiteRtOpCodeTflMul},
       1,
       "Partial compilation rejected: 1 of 2 ops"},
      {"tail_unsupported",
       {kLiteRtOpCodeTflMul, kLiteRtOpCodeTflAdd},
       1,
       "Partial compilation rejected: 1 of 2 ops"},
      {"middle_unsupported",
       {kLiteRtOpCodeTflMul, kLiteRtOpCodeTflAdd, kLiteRtOpCodeTflMul},
       0,
       "Partial compilation rejected: 1 of 3 ops"},
      {"zero_ops_selected",
       {kLiteRtOpCodeTflAdd},
       0,
       "Partial compilation rejected: 1 of 1 ops"},
  };

  for (const auto& tc : kCases) {
    SCOPED_TRACE(tc.name);
    LiteRtModelT model;
    BuildChainModel(model, tc.ops);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto options,
        MakeRejectPartialOptions(/*reject_partial=*/true, tc.max_partitions));
    ExpectPartialCompilationRejected(PartitionModelWithOptions(model, options),
                                     tc.expected_msg);
  }
}

TEST(PartitionModelTest, RejectPartialCompilationFalseAllowsPartial) {
  LiteRtModelT model;
  BuildChainModel(model, {kLiteRtOpCodeTflAdd, kLiteRtOpCodeTflMul});

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options, MakeRejectPartialOptions(/*reject_partial=*/false,
                                             /*max_partitions=*/1));
  LITERT_ASSERT_OK_AND_ASSIGN(auto partition_result,
                              PartitionModelWithOptions(model, options));
  EXPECT_EQ(partition_result.first.size(), 1);
  EXPECT_EQ(partition_result.second.NumSubgraphs(), 1);
  EXPECT_EQ(model.MainSubgraph()->Ops().size(), 2);
}

TEST(PartitionModelTest, RejectPartialCompilationMultiPartitionAllSelected) {
  // example_plugin assigns partition index 0 to Mul and 1 to Sub, so Mul -> Sub
  // selects every op across 2 NPU partitions (zero CPU ops).
  LiteRtModelT model_ok;
  BuildChainModel(model_ok, {kLiteRtOpCodeTflMul, kLiteRtOpCodeTflSub});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto reject_only, MakeRejectPartialOptions(/*reject_partial=*/true));
  LITERT_ASSERT_OK_AND_ASSIGN(auto partition_result,
                              PartitionModelWithOptions(model_ok, reject_only));
  EXPECT_EQ(partition_result.first.size(), 2);
  EXPECT_EQ(partition_result.second.NumSubgraphs(), 2);

  // Combining reject_partial_compilation with max_partitions=1 rejects >1
  // NPU partition.
  LiteRtModelT model_capped;
  BuildChainModel(model_capped, {kLiteRtOpCodeTflMul, kLiteRtOpCodeTflSub});
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto reject_and_cap, MakeRejectPartialOptions(/*reject_partial=*/true,
                                                    /*max_partitions=*/1));
  auto capped_result = PartitionModelWithOptions(model_capped, reject_and_cap);
  ASSERT_FALSE(capped_result.HasValue());
  EXPECT_EQ(capped_result.Error().Status(), kLiteRtStatusErrorRuntimeFailure);
}

TEST(PartitionModelTest, RejectPartialCompilationSucceedsOnEmptySubgraph) {
  LiteRtModelT model;
  model.EmplaceSubgraph();

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options, MakeRejectPartialOptions(/*reject_partial=*/true));
  LITERT_ASSERT_OK_AND_ASSIGN(auto partition_result,
                              PartitionModelWithOptions(model, options));
  EXPECT_TRUE(partition_result.first.empty());
  EXPECT_EQ(partition_result.second.NumSubgraphs(), 0);
}

TEST(PartitionModelTest, RejectPartialCompilationComposites) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options, MakeRejectPartialOptions(/*reject_partial=*/true));

  // Directly supported composite op succeeds.
  {
    auto model_wrap = testing::LoadTestFileModel("rms_norm_composite.tflite");
    ASSERT_TRUE(model_wrap);
    LITERT_ASSERT_OK(PartitionModelWithOptions(*model_wrap.Get(), options));
  }
  // Unsupported composite whose inlined ops are all supported succeeds.
  {
    LiteRtModelT model;
    BuildCompositeModel(model, "custom.unsupported",
                        {kLiteRtOpCodeTflMul, kLiteRtOpCodeTflMul});
    LITERT_ASSERT_OK_AND_ASSIGN(auto res,
                                PartitionModelWithOptions(model, options));
    EXPECT_EQ(res.first.size(), 1);
  }
  // Unsupported composite whose inlined ops are only partially supported fails.
  {
    LiteRtModelT model;
    BuildCompositeModel(model, "custom.unsupported",
                        {kLiteRtOpCodeTflAdd, kLiteRtOpCodeTflMul});
    ExpectPartialCompilationRejected(
        PartitionModelWithOptions(model, options),
        "Partial compilation rejected: 1 of 2 ops");
  }
  // Unsupported composite that fails to inline remains unselected and fails.
  {
    LiteRtModelT model;
    BuildCompositeModel(model, "custom.unsupported", {kLiteRtOpCodeTflMul},
                        /*trailing_main_ops=*/{}, /*mismatch_io=*/true);
    ExpectPartialCompilationRejected(
        PartitionModelWithOptions(model, options),
        "Partial compilation rejected: 1 of 1 ops");
  }
}

TEST(PartitionModelTest, RejectPartialCompilationNpuAndCpuCalls) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options, MakeRejectPartialOptions(/*reject_partial=*/true));

  // Pure odml.npu_call succeeds.
  {
    auto model_wrap = testing::LoadTestFileModel("simple_composite.tflite");
    ASSERT_TRUE(model_wrap);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto res, PartitionModelWithOptions(*model_wrap.Get(), options));
    EXPECT_EQ(res.first.size(), 1);
    EXPECT_EQ(res.second.NumSubgraphs(), 1);
  }
  // odml.npu_call followed by an unselected CPU op fails.
  {
    LiteRtModelT model;
    BuildCompositeModel(model, CompositeOptions::kNpuCall,
                        {kLiteRtOpCodeTflMul}, {kLiteRtOpCodeTflAdd});
    ExpectPartialCompilationRejected(
        PartitionModelWithOptions(model, options),
        "Partial compilation rejected: 1 of 2 ops");
  }
  // odml.cpu_call is shielded from selection and fails.
  {
    LiteRtModelT model;
    BuildCompositeModel(model, CompositeOptions::kCpuCall,
                        {kLiteRtOpCodeTflMul});
    ExpectPartialCompilationRejected(
        PartitionModelWithOptions(model, options),
        "Partial compilation rejected: 1 of 1 ops");
  }
}

TEST(PartitionModelTest, RejectPartialCompilationRespectsSelectedSubgraphs) {
  auto build_mixed_multi_sg = []() {
    LiteRtModelT model;
    BuildChainModel(model, {kLiteRtOpCodeTflMul});
    BuildChainModel(model, {kLiteRtOpCodeTflAdd});
    return model;
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options, MakeRejectPartialOptions(/*reject_partial=*/true));

  // Partitioning all subgraphs fails because subgraph 1 has an unselected Add.
  LiteRtModelT model_all = build_mixed_multi_sg();
  ExpectPartialCompilationRejected(
      PartitionModelWithOptions(model_all, options),
      "Partial compilation rejected: 1 of 1 ops");

  // Partitioning only subgraph 0 succeeds because all ops in subgraph 0 are
  // selected.
  LiteRtModelT model_sg0 = build_mixed_multi_sg();
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto sg0_result, PartitionModelWithOptions(model_sg0, options, {0}));
  EXPECT_EQ(sg0_result.first.size(), 1);
  EXPECT_EQ(sg0_result.second.NumSubgraphs(), 1);
}

TEST(ApplyTest, RejectPartialCompilationAotAndJit) {
  const std::string plugin_search_path = GetLiteRtPath(kTestPluginSearchPath);
  const std::array env_options = {
      litert::EnvironmentOptions::Option{
          /*.tag=*/litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          /*.value=*/plugin_search_path.c_str(),
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(
                    litert::EnvironmentOptions(env_options)));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto options, MakeRejectPartialOptions(/*reject_partial=*/true));
  LITERT_ASSERT_OK_AND_ASSIGN(auto built_options,
                              litert::internal::LiteRtOptionsPtrBuilder::Build(
                                  options, env.GetHolder()));

  // AOT ApplyPlugin fails directly with runtime failure.
  {
    LiteRtModelT model;
    BuildChainModel(model, {kLiteRtOpCodeTflAdd, kLiteRtOpCodeTflMul});
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto plugin, CompilerPlugin::FindPlugin(
                         kTestManufacturer, {plugin_search_path},
                         /*env=*/nullptr, built_options.get()));
    ApplyPluginsResult apply_result;
    ExpectPartialCompilationRejected(
        ApplyPlugin(plugin, model, /*soc_model=*/"", {}, apply_result),
        "Partial compilation rejected: 1 of 2 ops");
  }

  // JIT ApplyPlugins rejects the plugin cleanly and records the error.
  {
    LiteRtModelT model;
    BuildChainModel(model, {kLiteRtOpCodeTflAdd, kLiteRtOpCodeTflMul});
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto jit_result,
        ApplyPlugins(env.GetHolder().handle, built_options.get(), &model,
                     kLiteRtHwAcceleratorNpu));
    EXPECT_EQ(jit_result.num_applied_plugins, 0);
    EXPECT_TRUE(jit_result.model_invalidated);
    EXPECT_THAT(jit_result.error_message,
                ::testing::HasSubstr("Partial compilation rejected: 1 of 2"));
  }
}

TEST(PartitionModelTest, CstMultiSubgraph) {
  auto model_wrap = testing::LoadTestFileModel("multi_use_cst.tflite");
  auto& model = *model_wrap.Get();
  ASSERT_EQ(model.MainSubgraph()->Ops().size(), 3);

  std::vector<LiteRtOpWithPartitionIndex> selected_ops = {
      {model.MainSubgraph()->Ops().front(), 0},
      {model.MainSubgraph()->Ops().back(), 0},
  };
  auto partition_result = PartitionModelDirect(std::move(selected_ops), model);
  ASSERT_TRUE(partition_result);

  const auto& [ops, new_model] = *partition_result;

  EXPECT_EQ(ops.size(), 2);
  EXPECT_EQ(ops.front()->OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_EQ(ops.back()->OpCode(), kLiteRtOpCodeTflCustom);

  EXPECT_EQ(new_model.NumSubgraphs(), 2);
  EXPECT_EQ(new_model.Subgraphs().front()->Ops().size(), 1);
  EXPECT_EQ(new_model.Subgraphs().back()->Ops().size(), 1);

  const auto& cst_1 =
      new_model.Subgraphs().front()->Ops().front()->Input(1).Weights();
  const auto& cst_2 =
      new_model.Subgraphs().back()->Ops().front()->Input(1).Weights();

  // Both weights should have the same object managed by the same buffer
  // manager.
  ASSERT_EQ(cst_1.GetBufferManager(), model.Buffers());
  ASSERT_EQ(cst_2.GetBufferManager(), model.Buffers());
  ASSERT_GT(cst_1.Buffer().Size(), 0);
  ASSERT_GT(cst_2.Buffer().Size(), 0);
  EXPECT_EQ(cst_1.GetBufferId(), cst_2.GetBufferId());
  ASSERT_EQ(cst_1.Buffer().Data(), cst_2.Buffer().Data());
}

TEST(ApplyTest, Simple) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(ApplyPlugin(plugins->front(), model, "", {}, apply_result));
  ASSERT_EQ(model.NumSubgraphs(), 1);

  auto& subgraph = *model.MainSubgraph();
  ASSERT_EQ(subgraph.Ops().size(), 1);

  auto* op = subgraph.Ops().front();

  EXPECT_EQ(op->OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_TRUE(model.FindOpAsset(op));

  EXPECT_TRUE(model.FindMetadata(kLiteRtBuildStampKey));
  EXPECT_TRUE(apply_result.compiled_results.empty());
}

TEST(ApplyTest, RetainsCompiledResultForJitHandle) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(
      ApplyPlugin(plugins->front(), model, "JustInTime", {}, apply_result));

  EXPECT_EQ(apply_result.compiled_results.size(), 1);
  EXPECT_FALSE(apply_result.jit_executable_handles.empty());
}

TEST(ApplyTest, WithPartition) {
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  auto& model = *model_wrap.Get();

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();

  auto partition_result = PartitionModel(plugin, model);
  ASSERT_TRUE(partition_result);
  ASSERT_EQ(model.NumSubgraphs(), 1);

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(ApplyPluginWithPartition(
      plugins->front(), model, std::move(*partition_result), "", apply_result));

  auto& subgraph = model.Subgraph(0);
  ASSERT_EQ(subgraph.Ops().size(), 1);

  auto* op = subgraph.Ops().front();

  EXPECT_EQ(op->OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_TRUE(model.FindOpAsset(op));
}

TEST(ApplyTest, MultiSubgraph) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto model_wrap = testing::LoadTestFileModel("multi_subgraph_mul.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(ApplyPlugin(plugins->front(), model, "", {}, apply_result));
  ASSERT_EQ(model.NumSubgraphs(), 2);

  {
    auto& subgraph = model.Subgraph(0);
    ASSERT_EQ(subgraph.Ops().size(), 1);

    auto* op = subgraph.Ops().front();

    EXPECT_EQ(op->OpCode(), kLiteRtOpCodeTflCustom);
    EXPECT_TRUE(model.FindOpAsset(op));
  }

  {
    auto& subgraph = model.Subgraph(1);
    ASSERT_EQ(subgraph.Ops().size(), 1);

    auto* op = subgraph.Ops().front();

    EXPECT_EQ(op->OpCode(), kLiteRtOpCodeTflCustom);
    EXPECT_TRUE(model.FindOpAsset(op));
  }

  EXPECT_TRUE(model.FindMetadata(kLiteRtBuildStampKey));
}

TEST(ApplyTest, ApplyPlugins) {
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();

  const std::string plugin_search_path = GetLiteRtPath(kTestPluginSearchPath);
  const std::array environment_options = {
      litert::EnvironmentOptions::Option{
          /*.tag=*/litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          /*.value=*/plugin_search_path.c_str(),
      },
  };
  auto env = litert::Environment::Create(
      litert::EnvironmentOptions(environment_options));
  ASSERT_TRUE(env);

  LiteRtHwAccelerators compilation_options = static_cast<LiteRtHwAccelerators>(
      kLiteRtHwAcceleratorCpu | kLiteRtHwAcceleratorGpu |
      kLiteRtHwAcceleratorNpu);
  auto result = litert::internal::ApplyPlugins(env->GetHolder().handle,
                                               /*options=*/nullptr, &model,
                                               compilation_options);
  ASSERT_TRUE(result);

  ASSERT_EQ(model.NumSubgraphs(), 1);

  auto& subgraph = *model.MainSubgraph();
  ASSERT_EQ(subgraph.Ops().size(), 1);

  auto* op = subgraph.Ops().front();

  EXPECT_EQ(op->OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_TRUE(model.FindOpAsset(op));

  EXPECT_TRUE(model.FindMetadata(kLiteRtBuildStampKey));
}

TEST(ApplyTest, ApplyLoadedPlugins) {
  auto model_wrap = testing::LoadTestFileModel("mul_simple.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  LiteRtHwAccelerators compilation_options = static_cast<LiteRtHwAccelerators>(
      kLiteRtHwAcceleratorCpu | kLiteRtHwAcceleratorGpu |
      kLiteRtHwAcceleratorNpu);
  auto result = litert::internal::ApplyPlugins(&model, compilation_options,
                                               *plugins, /*mutated=*/nullptr);
  ASSERT_TRUE(result);

  ASSERT_EQ(model.NumSubgraphs(), 1);

  auto& subgraph = *model.MainSubgraph();
  ASSERT_EQ(subgraph.Ops().size(), 1);

  auto* op = subgraph.Ops().front();

  EXPECT_EQ(op->OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_TRUE(model.FindOpAsset(op));

  EXPECT_TRUE(model.FindMetadata(kLiteRtBuildStampKey));
}

// Test helpers for input shape refinement tests.
struct MulGraph {
  LiteRtTensorT* in0;
  LiteRtTensorT* in1;
  LiteRtTensorT* out;
};

// Appends `in0 * in1 -> out` with shape {-1, inner_dim} to `subgraph`.
MulGraph BuildMulSubgraph(LiteRtSubgraphT& subgraph, int32_t inner_dim,
                          LiteRtOpCode op_code = kLiteRtOpCodeTflMul) {
  auto make = [&](int32_t d) {
    auto& t = subgraph.EmplaceTensor();
    t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {-1, d}));
    return &t;
  };
  MulGraph g{make(inner_dim), make(inner_dim), make(inner_dim)};
  subgraph.Inputs() = {g.in0, g.in1};
  subgraph.Outputs() = {g.out};
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(op_code);
  AttachInput(g.in0, op);
  AttachInput(g.in1, op);
  AttachOutput(g.out, op);
  return g;
}

int32_t Dim0(const LiteRtTensorT& t) {
  return t.Type().second.ranked_tensor_type.layout.dimensions[0];
}
int32_t Dim1(const LiteRtTensorT& t) {
  return t.Type().second.ranked_tensor_type.layout.dimensions[1];
}

// Builds LiteRtOptions carrying CompilerOptions configured by `configure`
// through the public C++ `Options::GetCompilerOptions()` path.
template <typename Configure>
Expected<litert::internal::LiteRtOptionsPtr> BuildOptionsWith(
    litert::Environment& env, Configure configure) {
  LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
  auto compiler_options = options.GetCompilerOptions();
  if (!compiler_options) return compiler_options.Error();
  LITERT_RETURN_IF_ERROR(configure(*compiler_options));
  return litert::internal::LiteRtOptionsPtrBuilder::Build(options,
                                                          env.GetHolder());
}

TEST(ApplyTest, ApplyPluginsWithOptionsInputShapes) {
  LiteRtModelT model;
  MulGraph g = BuildMulSubgraph(model.EmplaceSubgraph(), /*inner_dim=*/8);

  const std::string plugin_search_path = GetLiteRtPath(kTestPluginSearchPath);
  const std::array environment_options = {
      litert::EnvironmentOptions::Option{
          /*.tag=*/litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          /*.value=*/plugin_search_path.c_str(),
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(
                    litert::EnvironmentOptions(environment_options)));

  const int32_t new_shape[] = {2, 8};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_options,
      BuildOptionsWith(env, [&](CompilerOptions& co) -> Expected<void> {
        LITERT_RETURN_IF_ERROR(co.AddPositionalInputShape(new_shape));
        return co.AddPositionalInputShape(new_shape);
      }));

  LiteRtHwAccelerators compilation_options = static_cast<LiteRtHwAccelerators>(
      kLiteRtHwAcceleratorCpu | kLiteRtHwAcceleratorGpu |
      kLiteRtHwAcceleratorNpu);
  LITERT_ASSERT_OK(litert::internal::ApplyPlugins(env.GetHolder().handle,
                                                  built_options.get(), &model,
                                                  compilation_options));

  // Shapes were refined before partitioning...
  EXPECT_EQ(Dim0(*g.in0), 2);
  EXPECT_EQ(Dim1(*g.in0), 8);
  EXPECT_EQ(Dim0(*g.in1), 2);
  EXPECT_EQ(Dim0(*g.out), 2);
  EXPECT_EQ(Dim1(*g.out), 8);
  // ...and the vendor plugin still compiled the (now static) subgraph.
  auto& subgraph = *model.MainSubgraph();
  ASSERT_EQ(subgraph.Ops().size(), 1);
  EXPECT_EQ(subgraph.Ops().front()->OpCode(), kLiteRtOpCodeTflCustom);
}

TEST(CompilerPluginTest, RegistersNativeTransformationsFromCompilerOptions) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  const std::string plugin_search_path = GetLiteRtPath(kTestPluginSearchPath);

  // Default options: only the test plugin's own transformations.
  {
    auto plugins = CompilerPlugin::LoadPlugins({plugin_search_path});
    ASSERT_TRUE(plugins);
    ASSERT_EQ(plugins->size(), 1);
    LITERT_ASSERT_OK(plugins->front().RegisterAllTransformations());
    EXPECT_EQ(plugins->front().GetNumTransformations(), 2);
  }

  // Adaptive split-cache attention adds the native transformation.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_options,
      BuildOptionsWith(env, [](CompilerOptions& co) -> Expected<void> {
        return co.SetSplitCacheAttention(
            kLiteRtCompilerOptionsSplitCacheAttentionAdaptive);
      }));
  auto plugins = CompilerPlugin::LoadPlugins(
      {plugin_search_path}, /*env=*/nullptr, built_options.get());
  ASSERT_TRUE(plugins);
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();
  LITERT_ASSERT_OK(plugin.RegisterAllTransformations());
  ASSERT_EQ(plugin.GetNumTransformations(), 3);
  auto transformation_names = [&plugin] {
    std::vector<absl::string_view> names;
    for (int i = 0; i < plugin.GetNumTransformations(); ++i) {
      names.push_back(plugin.GetTransformation(i).name);
    }
    return names;
  };
  EXPECT_THAT(transformation_names(),
              ::testing::Contains("SplitCacheAttentionAdaptiveTransformation")
                  .Times(1));

  // Re-registering does not duplicate native transformations.
  LITERT_ASSERT_OK(plugin.RegisterAllTransformations());
  EXPECT_THAT(transformation_names(),
              ::testing::Contains("SplitCacheAttentionAdaptiveTransformation")
                  .Times(1));
}

TEST(CompilerPluginTest, TransformModelRewritesSplitCacheAttentionEndToEnd) {
  auto build_attention_model = []() {
    auto model = std::make_unique<LiteRtModelT>();
    auto& sg = model->EmplaceSubgraph();
    const int32_t kBK = 2, kGT = 2, kS = 5, kT = 1, kH = 4;

    auto make_f32 = [&](std::initializer_list<int32_t> dims,
                        const char* name = nullptr) -> LiteRtTensorT& {
      auto& t = sg.EmplaceTensor();
      t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, dims));
      if (name != nullptr) {
        t.SetName(name);
      }
      return t;
    };
    auto set_i32_weights = [](LiteRtTensorT& t,
                              std::initializer_list<int32_t> vals) {
      t.SetType(MakeRankedTensorType(kLiteRtElementTypeInt32,
                                     {static_cast<int32_t>(vals.size())}));
      OwningBufferRef<uint8_t> buf(vals.size() * sizeof(int32_t));
      std::memcpy(buf.Data(), vals.begin(), buf.Size());
      SetWeightsFromOwnedBuffer(t.Weights(), std::move(buf));
    };
    auto add_op = [&](LiteRtOpCode code,
                      std::initializer_list<LiteRtTensor> ins,
                      std::initializer_list<LiteRtTensor> outs) -> LiteRtOpT& {
      auto& op = sg.EmplaceOp();
      op.SetOpCode(code);
      for (auto* in : ins) AttachInput(in, op);
      for (auto* out : outs) AttachOutput(out, op);
      return op;
    };
    auto set_bmm = [&](LiteRtOpT& op, bool adj_x, bool adj_y) {
      tflite::BatchMatMulOptionsT bmm;
      bmm.adj_x = adj_x;
      bmm.adj_y = adj_y;
      bmm.asymmetric_quantize_inputs = false;
      TflOptions opts;
      opts.type = ::tflite::BuiltinOptions_BatchMatMulOptions;
      opts.Set(std::move(bmm));
      SetTflOptions(op, std::move(opts));
    };
    auto set_concat = [&](LiteRtOpT& op, int32_t axis) {
      tflite::ConcatenationOptionsT concat;
      concat.axis = axis;
      concat.fused_activation_function = tflite::ActivationFunctionType_NONE;
      TflOptions opts;
      opts.type = ::tflite::BuiltinOptions_ConcatenationOptions;
      opts.Set(std::move(concat));
      SetTflOptions(op, std::move(opts));
    };
    auto set_add = [&](LiteRtOpT& op) {
      tflite::AddOptionsT add;
      add.fused_activation_function = tflite::ActivationFunctionType_NONE;
      TflOptions opts;
      opts.type = ::tflite::BuiltinOptions_AddOptions;
      opts.Set(std::move(add));
      SetTflOptions(op, std::move(opts));
    };
    auto set_softmax = [&](LiteRtOpT& op) {
      tflite::SoftmaxOptionsT sm;
      sm.beta = 1.0f;
      TflOptions opts;
      opts.type = ::tflite::BuiltinOptions_SoftmaxOptions;
      opts.Set(std::move(sm));
      SetTflOptions(op, std::move(opts));
    };

    auto& q = make_f32({1, kBK, kGT, kH}, "q");
    auto& k_past = make_f32({1, kBK, kS, kH}, "k_past");
    auto& k_slice = make_f32({1, kBK, kT, kH}, "k_slice");
    auto& v_past = make_f32({1, kBK, kH, kS}, "v_past");
    auto& v_slice = make_f32({1, kBK, kH, kT}, "v_slice");
    auto& mask = make_f32({1, 1, kGT, kS + kT}, "mask");

    auto& logits0 = make_f32({1, kBK, kGT, kS});
    set_bmm(add_op(kLiteRtOpCodeTflBatchMatmul, {&q, &k_past}, {&logits0}),
            false, true);
    auto& logits1 = make_f32({1, kBK, kGT, kT});
    set_bmm(add_op(kLiteRtOpCodeTflBatchMatmul, {&q, &k_slice}, {&logits1}),
            false, true);
    auto& logits = make_f32({1, kBK, kGT, kS + kT});
    set_concat(
        add_op(kLiteRtOpCodeTflConcatenation, {&logits0, &logits1}, {&logits}),
        3);
    auto& padded = make_f32({1, kBK, kGT, kS + kT});
    set_add(add_op(kLiteRtOpCodeTflAdd, {&logits, &mask}, {&padded}));
    auto& probs = make_f32({1, kBK, kGT, kS + kT});
    set_softmax(add_op(kLiteRtOpCodeTflSoftmax, {&padded}, {&probs}));

    auto& begin0 = sg.EmplaceTensor();
    set_i32_weights(begin0, {0, 0, 0, 0});
    auto& size0 = sg.EmplaceTensor();
    set_i32_weights(size0, {1, kBK, kGT, kS});
    auto& probs0 = make_f32({1, kBK, kGT, kS});
    add_op(kLiteRtOpCodeTflSlice, {&probs, &begin0, &size0}, {&probs0});

    auto& begin1 = sg.EmplaceTensor();
    set_i32_weights(begin1, {0, 0, 0, kS});
    auto& size1 = sg.EmplaceTensor();
    set_i32_weights(size1, {1, kBK, kGT, kT});
    auto& probs1 = make_f32({1, kBK, kGT, kT});
    add_op(kLiteRtOpCodeTflSlice, {&probs, &begin1, &size1}, {&probs1});

    auto& encoded0 = make_f32({1, kBK, kGT, kH});
    set_bmm(
        add_op(kLiteRtOpCodeTflBatchMatmul, {&probs0, &v_past}, {&encoded0}),
        false, true);
    auto& encoded1 = make_f32({1, kBK, kGT, kH});
    set_bmm(
        add_op(kLiteRtOpCodeTflBatchMatmul, {&probs1, &v_slice}, {&encoded1}),
        false, true);
    auto& encoded = make_f32({1, kBK, kGT, kH}, "encoded");
    set_add(add_op(kLiteRtOpCodeTflAdd, {&encoded1, &encoded0}, {&encoded}));

    sg.Inputs().assign({&q, &k_past, &k_slice, &v_past, &v_slice, &mask});
    sg.Outputs().assign({&encoded});
    return model;
  };

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  const std::string plugin_search_path = GetLiteRtPath(kTestPluginSearchPath);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_options,
      BuildOptionsWith(env, [](CompilerOptions& co) -> Expected<void> {
        return co.SetSplitCacheAttention(
            kLiteRtCompilerOptionsSplitCacheAttentionAdaptive);
      }));
  auto plugins = CompilerPlugin::LoadPlugins(
      {plugin_search_path}, /*env=*/nullptr, built_options.get());
  ASSERT_TRUE(plugins);
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();

  auto ref_model = build_attention_model();
  LITERT_ASSERT_OK_AND_ASSIGN(auto ref_fb,
                              SerializeModel(std::move(*ref_model)));
  ASSERT_TRUE(VerifyFlatbuffer(ref_fb.Span()));

  auto tx_model = build_attention_model();
  LITERT_ASSERT_OK(TransformModel(plugin, *tx_model));
  LITERT_ASSERT_OK_AND_ASSIGN(auto tx_fb, SerializeModel(std::move(*tx_model)));
  ASSERT_TRUE(VerifyFlatbuffer(tx_fb.Span()));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto reloaded,
      LoadModelFromBuffer(BufferRef<uint8_t>(tx_fb.Data(), tx_fb.Size())));
  int bmm_count = 0, transpose_count = 0, slice_count = 0;
  for (const auto& op : reloaded->MainSubgraph()->Ops()) {
    if (op->OpCode() == kLiteRtOpCodeTflBatchMatmul) {
      bmm_count++;
      const auto* opts = GetTflOptions(*op).AsBatchMatMulOptions();
      ASSERT_NE(opts, nullptr);
      EXPECT_FALSE(opts->adj_x);
      EXPECT_FALSE(opts->adj_y);
    } else if (op->OpCode() == kLiteRtOpCodeTflTranspose) {
      transpose_count++;
    } else if (op->OpCode() == kLiteRtOpCodeTflSlice) {
      slice_count++;
    }
  }
  EXPECT_EQ(bmm_count, 4);
  EXPECT_EQ(transpose_count, 4);
  EXPECT_EQ(slice_count, 2);

  auto run_model = [](BufferRef<uint8_t> fb_buf, std::vector<float>* out) {
    LITERT_ASSERT_OK_AND_ASSIGN(auto wrapper,
                                FlatbufferWrapper::CreateFromBuffer(fb_buf));
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto rt, testing::TflRuntime::CreateFromFlatBuffer(std::move(wrapper)));
    auto& interp = rt->Interpreter();
    ASSERT_EQ(interp.AllocateTensors(), kTfLiteOk);
    for (size_t i = 0; i < interp.inputs().size(); ++i) {
      TfLiteTensor* tensor = interp.input_tensor(i);
      ASSERT_NE(tensor, nullptr);
      const size_t count = tensor->bytes / sizeof(float);
      float* ptr = interp.typed_input_tensor<float>(i);
      for (size_t j = 0; j < count; ++j) {
        ptr[j] = std::sin(static_cast<float>(j + 1) * 0.19f +
                          static_cast<float>(i) * 0.41f) *
                 0.5f;
      }
    }
    ASSERT_EQ(interp.Invoke(), kTfLiteOk);
    ASSERT_EQ(interp.outputs().size(), 1);
    TfLiteTensor* out_tensor = interp.output_tensor(0);
    ASSERT_NE(out_tensor, nullptr);
    const size_t out_count = out_tensor->bytes / sizeof(float);
    const float* out_ptr = interp.typed_output_tensor<float>(0);
    out->assign(out_ptr, out_ptr + out_count);
  };

  std::vector<float> ref_out, tx_out;
  ASSERT_NO_FATAL_FAILURE(run_model(ref_fb, &ref_out));
  ASSERT_NO_FATAL_FAILURE(run_model(tx_fb, &tx_out));
  ASSERT_EQ(tx_out.size(), ref_out.size());
  EXPECT_GT(tx_out.size(), 0);
  for (size_t i = 0; i < ref_out.size(); ++i) {
    EXPECT_NEAR(tx_out[i], ref_out[i], 1e-4f) << "mismatch at index " << i;
  }
}

TEST(ApplyTest, ApplyPluginsRejectsConflictingShapeModesForSameSignature) {
  LiteRtModelT model;
  MulGraph g = BuildMulSubgraph(model.EmplaceSubgraph(), /*inner_dim=*/8);
  g.in0->SetName("arg0");

  const std::string plugin_search_path = GetLiteRtPath(kTestPluginSearchPath);
  const std::array environment_options = {
      litert::EnvironmentOptions::Option{
          /*.tag=*/litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          /*.value=*/plugin_search_path.c_str(),
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(
                    litert::EnvironmentOptions(environment_options)));

  const int32_t new_shape[] = {2, 8};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_options,
      BuildOptionsWith(env, [&](CompilerOptions& co) -> Expected<void> {
        LITERT_RETURN_IF_ERROR(co.AddPositionalInputShape(new_shape));
        LITERT_RETURN_IF_ERROR(co.AddPositionalInputShape(new_shape));
        return co.AddTensorInputShape("arg0", new_shape);
      }));

  LiteRtHwAccelerators compilation_options = static_cast<LiteRtHwAccelerators>(
      kLiteRtHwAcceleratorCpu | kLiteRtHwAcceleratorGpu |
      kLiteRtHwAcceleratorNpu);
  // Input shape validation/refinement runs once before the plugin loop and
  // fails ApplyPlugins fatally on invalid shapes.
  auto result = litert::internal::ApplyPlugins(env.GetHolder().handle,
                                               built_options.get(), &model,
                                               compilation_options);
  ASSERT_FALSE(result.HasValue());
  EXPECT_THAT(result.Error().Message(), ::testing::HasSubstr("Only one of"));
  // Model must be left untouched on failure.
  EXPECT_EQ(Dim0(*g.in0), -1);
  EXPECT_EQ(model.MainSubgraph()->Ops().front()->OpCode(), kLiteRtOpCodeTflMul);
}

TEST(ApplyTest, ExternalWeightsFullyCompiledAndStrippedOnSerialize) {
  auto flatbuffer = FlatbufferWrapper::CreateFromTflFile(
      testing::GetTestFilePath("add_cst.tflite"));
  ASSERT_TRUE(flatbuffer);
  auto tfl_model = flatbuffer->get()->Unpack();

  // Change add -> mul so example_plugin compiles it, and move its constant
  // weight to an external buffer.
  tfl_model->operator_codes[0]->builtin_code = ::tflite::BuiltinOperator_MUL;
  const int32_t cst_tensor_idx =
      tfl_model->subgraphs[0]->operators[0]->inputs[1];
  auto& tfl_cst_tensor = *tfl_model->subgraphs[0]->tensors[cst_tensor_idx];
  tfl_model->buffers[tfl_cst_tensor.buffer]->data.clear();
  tfl_cst_tensor.buffer = 0;
  tfl_cst_tensor.external_buffer = 1;

  auto group0 = std::make_unique<tflite::ExternalBufferGroupT>();
  group0->name = "";
  auto group1 = std::make_unique<tflite::ExternalBufferGroupT>();
  group1->name = "ext_weights.bin";
  tfl_model->external_buffer_groups.push_back(std::move(group0));
  tfl_model->external_buffer_groups.push_back(std::move(group1));

  constexpr std::array<float, 4> kExternalWeights = {3.0f, 4.0f, 5.0f, 6.0f};
  auto ext_buf = std::make_unique<tflite::ExternalBufferT>();
  ext_buf->id = 1;
  ext_buf->group = 1;
  ext_buf->offset = 0;
  ext_buf->length = sizeof(kExternalWeights);
  tfl_model->external_buffers.push_back(std::move(ext_buf));

  auto initial_serialized = SerializeFlatbuffer(*tfl_model);
  auto temp_dir = UniqueTestDirectory::Create();
  ASSERT_TRUE(temp_dir);

  std::filesystem::path temp_path(std::string(temp_dir->Str()));
  std::filesystem::path model_path = temp_path / "ext_mul_cst.tflite";
  {
    std::ofstream model_file(model_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(model_file.is_open());
    model_file.write(initial_serialized.StrData(), initial_serialized.Size());
  }
  std::filesystem::path weights_path = temp_path / "ext_weights.bin";
  {
    std::ofstream weights_file(weights_path,
                               std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(weights_file.is_open());
    weights_file.write(reinterpret_cast<const char*>(kExternalWeights.data()),
                       sizeof(kExternalWeights));
  }

  auto loaded_model = LoadModelFromFile(model_path.string());
  ASSERT_TRUE(loaded_model);
  auto& model = **loaded_model;
  EXPECT_TRUE(IsConstant(model.MainSubgraph()->Op(0).Input(1)));

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_TRUE(plugins);
  ASSERT_EQ(plugins->size(), 1);

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(ApplyPlugin(plugins->front(), model, "", {}, apply_result));

  auto& subgraph = *model.MainSubgraph();
  ASSERT_EQ(subgraph.Ops().size(), 1);
  auto* dispatch_op = subgraph.Ops().front();
  EXPECT_EQ(dispatch_op->OpCode(), kLiteRtOpCodeTflCustom);
  // The external constant weight was recognized as IsConstant and absorbed into
  // the NPU partition subgraph, so the dispatch op only takes 1 runtime input.
  EXPECT_EQ(dispatch_op->Inputs().size(), 1u);

  auto op_asset = model.FindOpAsset(dispatch_op);
  ASSERT_TRUE(op_asset);
  auto asset_buf = model.Buffers()->GetBuffer(op_asset->first);
  ASSERT_TRUE(asset_buf);
  EXPECT_THAT(asset_buf->StrView(), ::testing::HasSubstr("DATA:3,4,5,6"));

  // Serializing the compiled model should omit external_buffers since no
  // uncompiled tensor references them anymore.
  auto compiled_serialized = SerializeModel(std::move(model));
  ASSERT_TRUE(compiled_serialized);
  auto compiled_fb = FlatbufferWrapper::CreateFromBuffer(*compiled_serialized);
  ASSERT_TRUE(compiled_fb);
  auto unpacked = compiled_fb->get()->Unpack();
  EXPECT_TRUE(unpacked->external_buffers.empty());
  EXPECT_TRUE(unpacked->external_buffer_groups.empty());
}

TEST(ApplyTest,
     ExternalWeightsPartiallyCompiledRetainsUncompiledExternalBuffers) {
  auto flatbuffer = FlatbufferWrapper::CreateFromTflFile(
      testing::GetTestFilePath("add_cst.tflite"));
  ASSERT_TRUE(flatbuffer);
  auto tfl_model = flatbuffer->get()->Unpack();

  // Build a 2-op graph:
  //   op 0: tmp = mul(input0, ext_cst_1) [compiled by example_plugin]
  //   op 1: out = add(tmp, ext_cst_2)    [remains on CPU]
  auto mul_opcode = std::make_unique<TflOpCode>();
  mul_opcode->builtin_code = ::tflite::BuiltinOperator_MUL;
  tfl_model->operator_codes.push_back(std::move(mul_opcode));
  const uint32_t mul_opcode_idx = tfl_model->operator_codes.size() - 1;

  auto& sg = *tfl_model->subgraphs[0];
  const int32_t orig_input_idx = sg.operators[0]->inputs[0];
  const int32_t cst1_idx = sg.operators[0]->inputs[1];
  const int32_t orig_output_idx = sg.operators[0]->outputs[0];

  tfl_model->buffers[sg.tensors[cst1_idx]->buffer]->data.clear();
  sg.tensors[cst1_idx]->buffer = 0;
  sg.tensors[cst1_idx]->external_buffer = 1;

  auto tmp_tensor = std::make_unique<TflTensor>(*sg.tensors[orig_output_idx]);
  tmp_tensor->name = "mul_out";
  tmp_tensor->buffer = 0;
  tmp_tensor->external_buffer = 0;
  sg.tensors.push_back(std::move(tmp_tensor));
  const int32_t tmp_tensor_idx = sg.tensors.size() - 1;

  auto cst2_tensor = std::make_unique<TflTensor>(*sg.tensors[cst1_idx]);
  cst2_tensor->name = "ext_cst_2";
  cst2_tensor->buffer = 0;
  cst2_tensor->external_buffer = 2;
  sg.tensors.push_back(std::move(cst2_tensor));
  const int32_t cst2_idx = sg.tensors.size() - 1;

  // Op 0 becomes mul(input0, cst1) -> tmp
  sg.operators[0]->opcode_index = mul_opcode_idx;
  sg.operators[0]->inputs = {orig_input_idx, cst1_idx};
  sg.operators[0]->outputs = {tmp_tensor_idx};

  // Op 1 is add(tmp, cst2) -> orig_output
  auto add_op = std::make_unique<TflOp>();
  add_op->opcode_index = 0;  // ADD
  add_op->inputs = {tmp_tensor_idx, cst2_idx};
  add_op->outputs = {orig_output_idx};
  sg.operators.push_back(std::move(add_op));

  auto group0 = std::make_unique<tflite::ExternalBufferGroupT>();
  group0->name = "";
  auto group1 = std::make_unique<tflite::ExternalBufferGroupT>();
  group1->name = "ext_weights.bin";
  tfl_model->external_buffer_groups.push_back(std::move(group0));
  tfl_model->external_buffer_groups.push_back(std::move(group1));

  constexpr std::array<float, 8> kExternalWeights = {
      2.0f,  3.0f,  4.0f,  5.0f,  // ext_buffer 1 (for mul)
      10.0f, 20.0f, 30.0f, 40.0f  // ext_buffer 2 (for add)
  };
  auto ext_buf1 = std::make_unique<tflite::ExternalBufferT>();
  ext_buf1->id = 1;
  ext_buf1->group = 1;
  ext_buf1->offset = 0;
  ext_buf1->length = 4 * sizeof(float);
  auto ext_buf2 = std::make_unique<tflite::ExternalBufferT>();
  ext_buf2->id = 2;
  ext_buf2->group = 1;
  ext_buf2->offset = 4 * sizeof(float);
  ext_buf2->length = 4 * sizeof(float);
  tfl_model->external_buffers.push_back(std::move(ext_buf1));
  tfl_model->external_buffers.push_back(std::move(ext_buf2));

  auto initial_serialized = SerializeFlatbuffer(*tfl_model);
  auto temp_dir = UniqueTestDirectory::Create();
  ASSERT_TRUE(temp_dir);

  std::filesystem::path temp_path(std::string(temp_dir->Str()));
  std::filesystem::path model_path = temp_path / "ext_mul_add.tflite";
  {
    std::ofstream model_file(model_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(model_file.is_open());
    model_file.write(initial_serialized.StrData(), initial_serialized.Size());
  }
  std::filesystem::path weights_path = temp_path / "ext_weights.bin";
  {
    std::ofstream weights_file(weights_path,
                               std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(weights_file.is_open());
    weights_file.write(reinterpret_cast<const char*>(kExternalWeights.data()),
                       sizeof(kExternalWeights));
  }

  auto loaded_model = LoadModelFromFile(model_path.string());
  ASSERT_TRUE(loaded_model);
  auto& model = **loaded_model;

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_TRUE(plugins);
  ASSERT_EQ(plugins->size(), 1);

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(ApplyPlugin(plugins->front(), model, "", {}, apply_result));

  auto& main_sg = *model.MainSubgraph();
  ASSERT_EQ(main_sg.Ops().size(), 2u);
  EXPECT_EQ(main_sg.Op(0).OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_EQ(main_sg.Op(1).OpCode(), kLiteRtOpCodeTflAdd);

  auto compiled_serialized = SerializeModel(std::move(model));
  ASSERT_TRUE(compiled_serialized);
  auto compiled_fb = FlatbufferWrapper::CreateFromBuffer(*compiled_serialized);
  ASSERT_TRUE(compiled_fb);
  auto unpacked = compiled_fb->get()->Unpack();

  // External buffer 1 (used by mul) was consumed by the NPU partition, while
  // external buffer 2 (used by CPU add) remains in external_buffers without
  // being inlined into buffers.
  ASSERT_EQ(unpacked->external_buffers.size(), 1u);
  EXPECT_EQ(unpacked->external_buffers[0]->id, 2u);
  EXPECT_EQ(unpacked->external_buffers[0]->offset, 4 * sizeof(float));
  EXPECT_EQ(unpacked->external_buffers[0]->length, 4 * sizeof(float));
  ASSERT_EQ(unpacked->external_buffer_groups.size(), 2u);
  EXPECT_EQ(unpacked->external_buffer_groups[1]->name, "ext_weights.bin");

  const int32_t add_cst_idx = unpacked->subgraphs[0]->operators[1]->inputs[1];
  EXPECT_EQ(unpacked->subgraphs[0]->tensors[add_cst_idx]->external_buffer, 2u);
  EXPECT_EQ(unpacked->subgraphs[0]->tensors[add_cst_idx]->buffer, 0u);
}

TEST(ApplyTest, SharedExternalWeightBetweenNpuAndCpuOpsRetainsExternalBuffer) {
  auto flatbuffer = FlatbufferWrapper::CreateFromTflFile(
      testing::GetTestFilePath("add_cst.tflite"));
  ASSERT_TRUE(flatbuffer);
  auto tfl_model = flatbuffer->get()->Unpack();

  // Build a 2-op graph where both NPU mul and CPU add share the SAME external
  // constant tensor (external_buffer = 1):
  //   op 0: tmp = mul(input0, shared_ext_cst) [compiled onto NPU]
  //   op 1: out = add(tmp, shared_ext_cst)    [remains on CPU]
  auto mul_opcode = std::make_unique<TflOpCode>();
  mul_opcode->builtin_code = ::tflite::BuiltinOperator_MUL;
  tfl_model->operator_codes.push_back(std::move(mul_opcode));
  const uint32_t mul_opcode_idx = tfl_model->operator_codes.size() - 1;

  auto& sg = *tfl_model->subgraphs[0];
  const int32_t orig_input_idx = sg.operators[0]->inputs[0];
  const int32_t shared_cst_idx = sg.operators[0]->inputs[1];
  const int32_t orig_output_idx = sg.operators[0]->outputs[0];

  tfl_model->buffers[sg.tensors[shared_cst_idx]->buffer]->data.clear();
  sg.tensors[shared_cst_idx]->buffer = 0;
  sg.tensors[shared_cst_idx]->external_buffer = 1;

  auto tmp_tensor = std::make_unique<TflTensor>(*sg.tensors[orig_output_idx]);
  tmp_tensor->name = "mul_out";
  tmp_tensor->buffer = 0;
  tmp_tensor->external_buffer = 0;
  sg.tensors.push_back(std::move(tmp_tensor));
  const int32_t tmp_tensor_idx = sg.tensors.size() - 1;

  sg.operators[0]->opcode_index = mul_opcode_idx;
  sg.operators[0]->inputs = {orig_input_idx, shared_cst_idx};
  sg.operators[0]->outputs = {tmp_tensor_idx};

  auto add_op = std::make_unique<TflOp>();
  add_op->opcode_index = 0;  // ADD
  add_op->inputs = {tmp_tensor_idx, shared_cst_idx};
  add_op->outputs = {orig_output_idx};
  sg.operators.push_back(std::move(add_op));

  auto group0 = std::make_unique<tflite::ExternalBufferGroupT>();
  group0->name = "";
  auto group1 = std::make_unique<tflite::ExternalBufferGroupT>();
  group1->name = "ext_weights.bin";
  tfl_model->external_buffer_groups.push_back(std::move(group0));
  tfl_model->external_buffer_groups.push_back(std::move(group1));

  constexpr std::array<float, 4> kSharedWeights = {2.0f, 3.0f, 4.0f, 5.0f};
  auto ext_buf = std::make_unique<tflite::ExternalBufferT>();
  ext_buf->id = 1;
  ext_buf->group = 1;
  ext_buf->offset = 0;
  ext_buf->length = sizeof(kSharedWeights);
  tfl_model->external_buffers.push_back(std::move(ext_buf));

  auto initial_serialized = SerializeFlatbuffer(*tfl_model);
  auto temp_dir = UniqueTestDirectory::Create();
  ASSERT_TRUE(temp_dir);
  std::filesystem::path temp_path(std::string(temp_dir->Str()));

  std::filesystem::path model_path = temp_path / "shared_npu_cpu.tflite";
  {
    std::ofstream model_file(model_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(model_file.is_open());
    model_file.write(initial_serialized.StrData(), initial_serialized.Size());
  }
  {
    std::ofstream weights_file(temp_path / "ext_weights.bin",
                               std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(weights_file.is_open());
    weights_file.write(reinterpret_cast<const char*>(kSharedWeights.data()),
                       sizeof(kSharedWeights));
  }

  auto loaded_model = LoadModelFromFile(model_path.string());
  ASSERT_TRUE(loaded_model);
  auto& model = **loaded_model;

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_TRUE(plugins);
  ASSERT_EQ(plugins->size(), 1);

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(ApplyPlugin(plugins->front(), model, "", {}, apply_result));

  auto& main_sg = *model.MainSubgraph();
  ASSERT_EQ(main_sg.Ops().size(), 2u);
  auto* dispatch_op = &main_sg.Op(0);
  EXPECT_EQ(dispatch_op->OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_EQ(dispatch_op->Inputs().size(), 1u);

  auto op_asset = model.FindOpAsset(dispatch_op);
  ASSERT_TRUE(op_asset);
  auto asset_buf = model.Buffers()->GetBuffer(op_asset->first);
  ASSERT_TRUE(asset_buf);
  EXPECT_THAT(asset_buf->StrView(), ::testing::HasSubstr("DATA:2,3,4,5"));

  // Because CPU add still uses the shared external constant tensor,
  // SerializeModel must retain external_buffer = 1 in external_buffers.
  auto compiled_serialized = SerializeModel(std::move(model));
  ASSERT_TRUE(compiled_serialized);
  auto compiled_fb = FlatbufferWrapper::CreateFromBuffer(*compiled_serialized);
  ASSERT_TRUE(compiled_fb);
  auto unpacked = compiled_fb->get()->Unpack();

  ASSERT_EQ(unpacked->external_buffers.size(), 1u);
  EXPECT_EQ(unpacked->external_buffers[0]->id, 1u);
  ASSERT_EQ(unpacked->external_buffer_groups.size(), 2u);
  const int32_t add_cst_idx = unpacked->subgraphs[0]->operators[1]->inputs[1];
  EXPECT_EQ(unpacked->subgraphs[0]->tensors[add_cst_idx]->external_buffer, 1u);
  EXPECT_EQ(unpacked->subgraphs[0]->tensors[add_cst_idx]->buffer, 0u);
}

TEST(PartitionModelTest, ExternalWeightSharedAcrossMultipleNpuPartitions) {
  auto flatbuffer = FlatbufferWrapper::CreateFromTflFile(
      testing::GetTestFilePath("multi_use_cst.tflite"));
  ASSERT_TRUE(flatbuffer);
  auto tfl_model = flatbuffer->get()->Unpack();

  // multi_use_cst.tflite has 3 ops sharing a constant tensor. Convert that
  // constant tensor to an external buffer and make ops 0 and 2 MUL (compiled by
  // example_plugin) and op 1 ADD (stays on CPU, splitting into 2 partitions).
  auto mul_opcode = std::make_unique<TflOpCode>();
  mul_opcode->builtin_code = ::tflite::BuiltinOperator_MUL;
  tfl_model->operator_codes.push_back(std::move(mul_opcode));
  const uint32_t mul_opcode_idx = tfl_model->operator_codes.size() - 1;

  auto& sg = *tfl_model->subgraphs[0];
  ASSERT_EQ(sg.operators.size(), 3u);
  sg.operators[0]->opcode_index = mul_opcode_idx;
  sg.operators[2]->opcode_index = mul_opcode_idx;

  const int32_t cst_idx = sg.operators[0]->inputs[1];
  tfl_model->buffers[sg.tensors[cst_idx]->buffer]->data.clear();
  sg.tensors[cst_idx]->buffer = 0;
  sg.tensors[cst_idx]->external_buffer = 1;

  // Give op 1 (ADD) a non-constant second input (its own first input) so the
  // shared external constant is ONLY used by the two NPU MUL partitions.
  sg.operators[1]->inputs[1] = sg.operators[1]->inputs[0];

  auto group0 = std::make_unique<tflite::ExternalBufferGroupT>();
  group0->name = "";
  auto group1 = std::make_unique<tflite::ExternalBufferGroupT>();
  group1->name = "ext_weights.bin";
  tfl_model->external_buffer_groups.push_back(std::move(group0));
  tfl_model->external_buffer_groups.push_back(std::move(group1));

  constexpr std::array<float, 4> kExternalWeights = {6.0f, 7.0f, 8.0f, 9.0f};
  auto ext_buf = std::make_unique<tflite::ExternalBufferT>();
  ext_buf->id = 1;
  ext_buf->group = 1;
  ext_buf->offset = 0;
  ext_buf->length = sizeof(kExternalWeights);
  tfl_model->external_buffers.push_back(std::move(ext_buf));

  auto initial_serialized = SerializeFlatbuffer(*tfl_model);
  auto temp_dir = UniqueTestDirectory::Create();
  ASSERT_TRUE(temp_dir);
  std::filesystem::path temp_path(std::string(temp_dir->Str()));

  std::filesystem::path model_path = temp_path / "multi_partition_ext.tflite";
  {
    std::ofstream model_file(model_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(model_file.is_open());
    model_file.write(initial_serialized.StrData(), initial_serialized.Size());
  }
  {
    std::ofstream weights_file(temp_path / "ext_weights.bin",
                               std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(weights_file.is_open());
    weights_file.write(reinterpret_cast<const char*>(kExternalWeights.data()),
                       sizeof(kExternalWeights));
  }

  auto loaded_model = LoadModelFromFile(model_path.string());
  ASSERT_TRUE(loaded_model);
  auto& model = **loaded_model;

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_TRUE(plugins);
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();

  auto partition_result = PartitionModel(plugin, model);
  ASSERT_TRUE(partition_result);

  const auto& [ops, new_model] = *partition_result;
  ASSERT_EQ(ops.size(), 2u);
  ASSERT_EQ(new_model.NumSubgraphs(), 2u);

  // Both sliced subgraphs must have cloned the external constant tensor rather
  // than treating it as a subgraph input.
  EXPECT_EQ(new_model.Subgraphs()[0]->Inputs().size(), 1u);
  EXPECT_EQ(new_model.Subgraphs()[1]->Inputs().size(), 1u);

  const auto& cst_1 = new_model.Subgraphs()[0]->Op(0).Input(1).Weights();
  const auto& cst_2 = new_model.Subgraphs()[1]->Op(0).Input(1).Weights();
  EXPECT_EQ(cst_1.GetBufferManager(), model.Buffers());
  EXPECT_EQ(cst_2.GetBufferManager(), model.Buffers());
  EXPECT_EQ(cst_1.GetBufferId(), cst_2.GetBufferId());
  EXPECT_EQ(cst_1.Buffer().Data(), cst_2.Buffer().Data());
  EXPECT_EQ(cst_1.Buffer().Size(), sizeof(kExternalWeights));

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(ApplyPluginWithPartition(
      plugin, model, std::move(*partition_result), "", apply_result));

  for (auto* dispatch_op : ops) {
    auto op_asset = model.FindOpAsset(dispatch_op);
    ASSERT_TRUE(op_asset);
    auto asset_buf = model.Buffers()->GetBuffer(op_asset->first);
    ASSERT_TRUE(asset_buf);
    EXPECT_THAT(asset_buf->StrView(), ::testing::HasSubstr("DATA:6,7,8,9"));
  }

  // Since both users of external_buffer 1 were absorbed into NPU partitions,
  // SerializeModel should strip external_buffers completely.
  auto compiled_serialized = SerializeModel(std::move(model));
  ASSERT_TRUE(compiled_serialized);
  auto compiled_fb = FlatbufferWrapper::CreateFromBuffer(*compiled_serialized);
  ASSERT_TRUE(compiled_fb);
  auto unpacked = compiled_fb->get()->Unpack();
  EXPECT_TRUE(unpacked->external_buffers.empty());
  EXPECT_TRUE(unpacked->external_buffer_groups.empty());
}

TEST(ApplyTest, MultiSubgraphExternalWeightsMixedCompilation) {
  auto flatbuffer = FlatbufferWrapper::CreateFromTflFile(
      testing::GetTestFilePath("cst_multi_subgraph.tflite"));
  ASSERT_TRUE(flatbuffer);
  auto tfl_model = flatbuffer->get()->Unpack();
  ASSERT_EQ(tfl_model->subgraphs.size(), 2u);

  // cst_multi_subgraph.tflite has MUL in both subgraphs. Keep subgraph 0's op
  // MUL (compiled onto NPU) with external_buffer 1, and change subgraph 1's op
  // to ADD (remains on CPU) with external_buffer 2.
  auto add_opcode = std::make_unique<TflOpCode>();
  add_opcode->builtin_code = ::tflite::BuiltinOperator_ADD;
  tfl_model->operator_codes.push_back(std::move(add_opcode));
  const uint32_t add_opcode_idx = tfl_model->operator_codes.size() - 1;

  tfl_model->subgraphs[1]->operators[0]->opcode_index = add_opcode_idx;
  const int32_t sg0_cst_idx = tfl_model->subgraphs[0]->operators[0]->inputs[1];
  const int32_t sg1_cst_idx = tfl_model->subgraphs[1]->operators[0]->inputs[1];
  tfl_model->buffers[tfl_model->subgraphs[0]->tensors[sg0_cst_idx]->buffer]
      ->data.clear();
  tfl_model->subgraphs[0]->tensors[sg0_cst_idx]->buffer = 0;
  tfl_model->subgraphs[0]->tensors[sg0_cst_idx]->external_buffer = 1;
  tfl_model->subgraphs[1]->tensors[sg1_cst_idx]->buffer = 0;
  tfl_model->subgraphs[1]->tensors[sg1_cst_idx]->external_buffer = 2;

  auto group0 = std::make_unique<tflite::ExternalBufferGroupT>();
  group0->name = "";
  auto group1 = std::make_unique<tflite::ExternalBufferGroupT>();
  group1->name = "ext_weights.bin";
  tfl_model->external_buffer_groups.push_back(std::move(group0));
  tfl_model->external_buffer_groups.push_back(std::move(group1));

  constexpr std::array<float, 8> kExternalWeights = {
      1.0f, 2.0f, 3.0f, 4.0f,  // ext_buf 1 (subgraph 0 MUL)
      5.0f, 6.0f, 7.0f, 8.0f   // ext_buf 2 (subgraph 1 ADD)
  };
  auto ext_buf1 = std::make_unique<tflite::ExternalBufferT>();
  ext_buf1->id = 1;
  ext_buf1->group = 1;
  ext_buf1->offset = 0;
  ext_buf1->length = 4 * sizeof(float);
  auto ext_buf2 = std::make_unique<tflite::ExternalBufferT>();
  ext_buf2->id = 2;
  ext_buf2->group = 1;
  ext_buf2->offset = 4 * sizeof(float);
  ext_buf2->length = 4 * sizeof(float);
  tfl_model->external_buffers.push_back(std::move(ext_buf1));
  tfl_model->external_buffers.push_back(std::move(ext_buf2));

  auto initial_serialized = SerializeFlatbuffer(*tfl_model);
  auto temp_dir = UniqueTestDirectory::Create();
  ASSERT_TRUE(temp_dir);
  std::filesystem::path temp_path(std::string(temp_dir->Str()));

  std::filesystem::path model_path = temp_path / "multi_sg_ext.tflite";
  {
    std::ofstream model_file(model_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(model_file.is_open());
    model_file.write(initial_serialized.StrData(), initial_serialized.Size());
  }
  {
    std::ofstream weights_file(temp_path / "ext_weights.bin",
                               std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(weights_file.is_open());
    weights_file.write(reinterpret_cast<const char*>(kExternalWeights.data()),
                       sizeof(kExternalWeights));
  }

  auto loaded_model = LoadModelFromFile(model_path.string());
  ASSERT_TRUE(loaded_model);
  auto& model = **loaded_model;

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_TRUE(plugins);
  ASSERT_EQ(plugins->size(), 1);

  ApplyPluginsResult apply_result;
  ASSERT_TRUE(ApplyPlugin(plugins->front(), model, "", {}, apply_result));
  ASSERT_EQ(model.NumSubgraphs(), 2u);
  EXPECT_EQ(model.Subgraph(0).Op(0).OpCode(), kLiteRtOpCodeTflCustom);
  EXPECT_EQ(model.Subgraph(1).Op(0).OpCode(), kLiteRtOpCodeTflAdd);

  auto compiled_serialized = SerializeModel(std::move(model));
  ASSERT_TRUE(compiled_serialized);
  auto compiled_fb = FlatbufferWrapper::CreateFromBuffer(*compiled_serialized);
  ASSERT_TRUE(compiled_fb);
  auto unpacked = compiled_fb->get()->Unpack();

  // Subgraph 0's ext_buf 1 is stripped; subgraph 1's ext_buf 2 is retained.
  ASSERT_EQ(unpacked->external_buffers.size(), 1u);
  EXPECT_EQ(unpacked->external_buffers[0]->id, 2u);
}
TEST(PartitionTest, MappedCompositeOp) {
  auto model_wrap = testing::LoadTestFileModel("rms_norm_composite.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);
  // One entry subgraph for the selected composite op plus its decomposition as
  // a helper subgraph (the example plugin implements compile v2).
  ASSERT_EQ(partition_result->first.size(), 1);
  ASSERT_EQ(partition_result->second.NumSubgraphs(), 2);
  EXPECT_EQ(CompositeDecompositionIndex(
                partition_result->second.Subgraph(0).Op(0)),
            1);
  // Example plugin will select RMS norm composite op during partitioning. Only
  // 1 subgraph should remain in the model.
  ASSERT_EQ(model.NumSubgraphs(), 1);
}

TEST(PartitionTest, SharedDecompositionSubgraphMultipleComposites) {
  // Build a model with 2 subgraphs (main + 1 shared decomposition subgraph) and
  // 3 composite ops in the main subgraph that all reference decomposition
  // subgraph 1 (so composite op count 3 > input_num_sgs 2).
  LiteRtModelT model;
  auto& main_subgraph = model.EmplaceSubgraph();
  auto& decomp_subgraph = model.EmplaceSubgraph();

  auto make_tensor = [](LiteRtSubgraphT& sg) {
    auto& t = sg.EmplaceTensor();
    t.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1}));
    return &t;
  };

  auto* d_in = make_tensor(decomp_subgraph);
  auto* d_out = make_tensor(decomp_subgraph);
  decomp_subgraph.Inputs().push_back(d_in);
  decomp_subgraph.Outputs().push_back(d_out);
  auto& decomp_mul = decomp_subgraph.EmplaceOp();
  decomp_mul.SetOpCode(kLiteRtOpCodeTflMul);
  AttachInput(d_in, decomp_mul);
  AttachInput(d_in, decomp_mul);
  AttachOutput(d_out, decomp_mul);

  auto* t0 = make_tensor(main_subgraph);
  auto* t1 = make_tensor(main_subgraph);
  auto* t2 = make_tensor(main_subgraph);
  auto* t3 = make_tensor(main_subgraph);
  main_subgraph.Inputs().push_back(t0);
  main_subgraph.Outputs().push_back(t3);

  auto add_rms_norm_composite = [&](LiteRtTensor in, LiteRtTensor out) {
    auto& op = main_subgraph.EmplaceOp();
    op.SetOpCode(kLiteRtOpCodeShloComposite);
    AttachInput(in, op);
    AttachOutput(out, op);

    tflite::StableHLOCompositeOptionsT options;
    options.name = "odml.rms_norm";
    options.decomposition_subgraph_index = 1;
    internal::TflOptions2 tfl_options;
    tfl_options.type = ::tflite::BuiltinOptions2_StableHLOCompositeOptions;
    tfl_options.Set(std::move(options));
    litert::internal::SetTflOptions2(op, std::move(tfl_options));
  };

  add_rms_norm_composite(t0, t1);
  add_rms_norm_composite(t1, t2);
  add_rms_norm_composite(t2, t3);

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);

  // Only the main subgraph remains in the model (shared decomp subgraph moved
  // to partition_result as a helper alongside the outlined NPU entry).
  EXPECT_EQ(model.NumSubgraphs(), 1);
  ASSERT_EQ(model.MainSubgraph()->Ops().size(), 1);
  EXPECT_EQ(model.MainSubgraph()->Op(0).OpCode(), kLiteRtOpCodeTflCustom);

  const auto& [ops, new_model] = *partition_result;
  EXPECT_EQ(ops.size(), 1);
  ASSERT_EQ(new_model.NumSubgraphs(), 2);
  ASSERT_EQ(new_model.MainSubgraph()->Ops().size(), 3);
  for (LiteRtOp op : new_model.MainSubgraph()->Ops()) {
    EXPECT_EQ(CompositeDecompositionIndex(*op), 1);
  }
}

TEST(PartitionTest, MappedCompositeOpsSharedDecompositionSubgraph) {
  auto model_wrap =
      testing::LoadTestFileModel("rms_norm_composite_shared_decomp.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  ASSERT_EQ(model.NumSubgraphs(), 2);
  ASSERT_EQ(model.MainSubgraph()->Ops().size(), 3);

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);

  // Only the main subgraph remains in the model (shared decomp subgraph moved
  // to partition_result as a helper alongside the outlined NPU entry).
  EXPECT_EQ(model.NumSubgraphs(), 1);
  ASSERT_EQ(model.MainSubgraph()->Ops().size(), 1);
  EXPECT_EQ(model.MainSubgraph()->Op(0).OpCode(), kLiteRtOpCodeTflCustom);

  const auto& [ops, new_model] = *partition_result;
  EXPECT_EQ(ops.size(), 1);
  ASSERT_EQ(new_model.NumSubgraphs(), 2);
  ASSERT_EQ(new_model.MainSubgraph()->Ops().size(), 3);
  for (LiteRtOp op : new_model.MainSubgraph()->Ops()) {
    EXPECT_EQ(CompositeDecompositionIndex(*op), 1);
  }
}

TEST(PartitionTest, InlineDecomposition) {
  auto model_wrap = testing::LoadTestFileModel("unsupported_composite.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);
  // One new subgraph for the consumed composite op only, decomp not consumed.
  ASSERT_EQ(partition_result->second.NumSubgraphs(), 1);
  ASSERT_EQ(model.NumSubgraphs(), 1);
  auto main_subgraph = partition_result->second.MainSubgraph();
  ASSERT_EQ(main_subgraph->Ops().size(), 3);
  ASSERT_EQ(main_subgraph->Op(0).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(1).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(2).OpCode(), kLiteRtOpCodeTflMul);
}

TEST(PartitionTest,
     InlineDecompositionWithUnsupportedOpInDecompositionSubgraph) {
  auto model_wrap =
      testing::LoadTestFileModel("unsupported_composite_2.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);
  // One new subgraph for the consumed composite op only, decomp not consumed.
  ASSERT_EQ(partition_result->second.NumSubgraphs(), 1);
  ASSERT_EQ(model.NumSubgraphs(), 1);
  auto main_subgraph = partition_result->second.MainSubgraph();
  // There should be 2 ops selected partition
  ASSERT_EQ(main_subgraph->Ops().size(), 2);
  ASSERT_EQ(main_subgraph->Op(0).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(1).OpCode(), kLiteRtOpCodeTflMul);
  // There should be 2 ops in the main subgraph
  ASSERT_EQ(model.Subgraph(0).Ops().size(), 2);
  ASSERT_EQ(model.Subgraph(0).Op(0).OpCode(), kLiteRtOpCodeTflCustom);
  ASSERT_EQ(model.Subgraph(0).Op(1).OpCode(), kLiteRtOpCodeTflDiv);
}

TEST(PartitionTest, InlineDecompositionWithProducerConsumer) {
  auto model_wrap =
      testing::LoadTestFileModel("unsupported_composite_3.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);
  // One new subgraph for the consumed composite op only, decomp not consumed.
  ASSERT_EQ(partition_result->second.NumSubgraphs(), 1);
  ASSERT_EQ(model.NumSubgraphs(), 1);
  auto main_subgraph = partition_result->second.MainSubgraph();
  // There should be 2 ops selected partition
  ASSERT_EQ(main_subgraph->Ops().size(), 5);
  ASSERT_EQ(main_subgraph->Op(0).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(1).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(2).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(3).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(4).OpCode(), kLiteRtOpCodeTflMul);
  // There should be 1 op in the main subgraph
  ASSERT_EQ(model.Subgraph(0).Ops().size(), 1);
  ASSERT_EQ(model.Subgraph(0).Op(0).OpCode(), kLiteRtOpCodeTflCustom);
}

TEST(PartitionTest, InlineDecompositionWithUnsupportedProducerConsumer) {
  auto model_wrap =
      testing::LoadTestFileModel("unsupported_composite_4.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);
  // One new subgraph for the consumed composite op only, decomp not consumed.
  ASSERT_EQ(partition_result->second.NumSubgraphs(), 1);
  ASSERT_EQ(model.NumSubgraphs(), 1);
  auto main_subgraph = partition_result->second.MainSubgraph();
  // There should be 2 ops selected partition
  ASSERT_EQ(main_subgraph->Ops().size(), 3);
  ASSERT_EQ(main_subgraph->Op(0).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(1).OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(main_subgraph->Op(2).OpCode(), kLiteRtOpCodeTflMul);
  // There should be 1 op in the main subgraph
  ASSERT_EQ(model.Subgraph(0).Ops().size(), 3);
  ASSERT_EQ(model.Subgraph(0).Op(0).OpCode(), kLiteRtOpCodeTflDiv);
  ASSERT_EQ(model.Subgraph(0).Op(1).OpCode(), kLiteRtOpCodeTflCustom);
  ASSERT_EQ(model.Subgraph(0).Op(2).OpCode(), kLiteRtOpCodeTflDiv);
}

TEST(PartitionTest, SimpleNpuCallComposite) {
  auto model_wrap = testing::LoadTestFileModel("simple_composite.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  auto* decomp = model.Subgraphs()[1];

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);

  auto& ops = partition_result->first;
  ASSERT_EQ(ops.size(), 1);
  ASSERT_EQ(ops.front()->OpCode(), kLiteRtOpCodeTflCustom);

  const auto& sgs = partition_result->second.Subgraphs();
  ASSERT_EQ(sgs.size(), 1);
  ASSERT_EQ(sgs.front(), decomp);
}

TEST(PartitionTest, MultiNpuCallComposite) {
  auto model_wrap = testing::LoadTestFileModel("multi_composite.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  ASSERT_EQ(model.NumSubgraphs(), 4);
  auto* decomp1 = model.Subgraphs()[1];
  auto* decomp2 = model.Subgraphs()[3];

  {
    // Before partitioning, the model has 4 subgraphs. 1-3 are decompositions,
    // and 0 is the main subgraph.
    auto npu_call_op_0_option =
        GetOptionsAs<CompositeOptions>(model.Subgraph(0).Ops()[0]);
    ASSERT_TRUE(npu_call_op_0_option);
    ASSERT_EQ(npu_call_op_0_option->subgraph, 1);

    auto non_npu_call_op_0_option =
        GetOptionsAs<CompositeOptions>(model.Subgraph(0).Ops()[1]);
    ASSERT_TRUE(non_npu_call_op_0_option);
    ASSERT_EQ(non_npu_call_op_0_option->subgraph, 2);

    auto npu_call_op_1_option =
        GetOptionsAs<CompositeOptions>(model.Subgraph(0).Ops()[2]);
    ASSERT_TRUE(npu_call_op_1_option);
    ASSERT_EQ(npu_call_op_1_option->subgraph, 3);
  }

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);

  {
    // Subgraphs to be compiled will be moved to the result from the model.
    // Non-npu-call decompositions will be reindexed.
    ASSERT_EQ(model.NumSubgraphs(), 1);
  }

  {
    // All npu call ops are now dispatch ops.
    auto& ops = partition_result->first;

    ASSERT_EQ(ops.size(), 2);
    auto* first_dispatch_op = ops.front();
    auto* second_dispatch_op = ops.back();

    ASSERT_EQ(first_dispatch_op->OpCode(), kLiteRtOpCodeTflCustom);
    ASSERT_EQ(first_dispatch_op, model.Subgraphs()[0]->Ops().front());

    ASSERT_EQ(second_dispatch_op->OpCode(), kLiteRtOpCodeTflCustom);
    ASSERT_EQ(second_dispatch_op, model.Subgraphs()[0]->Ops().back());
  }

  {
    // Bodies to compile are the decompositions of npu call ops.
    const auto& sgs = partition_result->second.Subgraphs();

    ASSERT_EQ(sgs.size(), 2);
    ASSERT_EQ(sgs.front(), decomp1);
    ASSERT_EQ(sgs.back(), decomp2);
  }
}

// main: npu_call(decomp3) -> composite(decomp2) -> npu_call(decomp1), with the
// middle composite renamed so that the example plugin selects it. Dispatch op
// i must be the op whose body is entry subgraph i of the partitions model,
// followed by decomp2 as a helper subgraph (example_plugin implements v2).
TEST(PartitionTest, DispatchOpsMatchPartitionsWithNpuCallsAndSelections) {
  auto model_wrap = testing::LoadTestFileModel("multi_composite.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  ASSERT_EQ(model.NumSubgraphs(), 4);
  auto& main = model.Subgraph(0);
  ASSERT_EQ(main.Ops().size(), 3);
  LiteRtOp npu_call_0 = main.Ops()[0];
  LiteRtOp composite = main.Ops()[1];
  LiteRtOp npu_call_1 = main.Ops()[2];
  LiteRtSubgraph decomp1 = model.Subgraphs()[1];
  LiteRtSubgraph decomp3 = model.Subgraphs()[3];
  {
    auto options = TakeTflOptions2(*composite);
    options.AsStableHLOCompositeOptions()->name =
        std::string(CompositeOptions::kRmsNorm);
    SetTflOptions2(*composite, std::move(options));
  }
  // Swap the bodies of the two npu_calls so that the op order differs from the
  // body index order.
  for (auto [op, decomp_index] : {std::pair{npu_call_0, 3}, {npu_call_1, 1}}) {
    auto options = TakeTflOptions2(*op);
    options.AsStableHLOCompositeOptions()->decomposition_subgraph_index =
        decomp_index;
    SetTflOptions2(*op, std::move(options));
  }

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);

  const auto& dispatch_ops = partition_result->first;
  const auto& partitions = partition_result->second;
  ASSERT_EQ(dispatch_ops.size(), 3);
  // 3 entry subgraphs + 1 helper subgraph (decomp2 for the selected composite).
  ASSERT_EQ(partitions.NumSubgraphs(), 4);
  for (size_t i = 0; i < dispatch_ops.size(); ++i) {
    const LiteRtSubgraphT* body = partitions.Subgraphs()[i];
    if (dispatch_ops[i] == npu_call_0) {
      EXPECT_EQ(body, decomp3);
    } else if (dispatch_ops[i] == npu_call_1) {
      EXPECT_EQ(body, decomp1);
    } else {
      // The outlined partition holds the selected composite referencing helper
      // subgraph 3.
      ASSERT_EQ(body->Ops().size(), 1);
      EXPECT_EQ(body->Ops().front()->OpCode(), kLiteRtOpCodeShloComposite);
      EXPECT_EQ(CompositeDecompositionIndex(*body->Ops().front()), 3);
    }
  }
}

TEST(PartitionTest, NestedNpuCallComposite) {
  auto model_wrap = testing::LoadTestFileModel("nested_composite.tflite");
  ASSERT_TRUE(model_wrap);
  auto& model = *model_wrap.Get();
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});

  ASSERT_EQ(model.NumSubgraphs(), 3);

  auto partition_result = PartitionModel(plugins->front(), model);
  ASSERT_TRUE(partition_result);

  auto& ops = partition_result->first;
  ASSERT_EQ(ops.size(), 1);
  ASSERT_EQ(ops.front()->OpCode(), kLiteRtOpCodeTflCustom);

  // The example plugin implements compile v2, so the decomposition of the
  // composite nested in the npu_call body is passed along as a helper.
  const auto& partitions = partition_result->second;
  ASSERT_EQ(partitions.NumSubgraphs(), 2);
  const auto& nested_composite = partitions.Subgraph(0).Op(0);
  ASSERT_EQ(nested_composite.OpCode(), kLiteRtOpCodeShloComposite);
  EXPECT_EQ(CompositeDecompositionIndex(nested_composite), 1);
}

TEST(PartitionModelTest, PartitionIsland) {
  auto model_wrap = testing::LoadTestFileModel("island_partial.tflite");
  auto& model = *model_wrap.Get();

  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();

  auto partition_result = PartitionModel(plugin, model);
  ASSERT_TRUE(partition_result);
  ASSERT_EQ(model.NumSubgraphs(), 1);

  const auto& [ops, new_model] = *partition_result;

  EXPECT_EQ(ops.size(), 2);

  EXPECT_EQ(new_model.NumSubgraphs(), 2);
  EXPECT_EQ(new_model.Subgraphs().at(0)->Ops().size(), 3);
  EXPECT_EQ(new_model.Subgraphs().at(1)->Ops().size(), 1);
}

TEST(CheckCompilerCompatibilityTest, Simple) {
  auto plugins =
      CompilerPlugin::LoadPlugins({GetLiteRtPath(kTestPluginSearchPath)});
  ASSERT_EQ(plugins->size(), 1);
  auto& plugin = plugins->front();
  ASSERT_TRUE(plugin.CheckCompilerCompatibility("ExampleSocModel"));
  ASSERT_FALSE(plugin.CheckCompilerCompatibility("UnsupportedSocModel"));
}

LiteRtStatus ReplaceAddWithMul(const LiteRtCompilerContext* context,
                               LiteRtBuilder builder, LiteRtOp op) {
  if (op->OpCode() != kLiteRtOpCodeTflAdd) {
    return kLiteRtStatusErrorNotFound;
  }
  LiteRtBuilderT* b = reinterpret_cast<LiteRtBuilderT*>(builder);
  auto& new_op = b->BuildOp(kLiteRtOpCodeTflMul, op->Inputs(), op->Outputs());
  (void)new_op;
  b->EraseOp(op);
  return kLiteRtStatusOk;
}

}  // namespace

class CompilerPluginFriend : public ::testing::Test {
 protected:
  CompilerPlugin CreatePlugin() { return CompilerPlugin(); }
  void AddTransformation(CompilerPlugin& plugin, LiteRtTransformation t) {
    plugin.transformations_.push_back(t);
  }
  void SetOptions(CompilerPlugin& plugin, LiteRtOptions options) {
    plugin.options_ = options;
  }
  static Expected<CompilerPlugin> LoadPlugin(absl::string_view lib_path) {
    return CompilerPlugin::LoadPlugin(lib_path, /*env=*/nullptr,
                                      /*options=*/nullptr);
  }
};

TEST_F(CompilerPluginFriend, GreedyPatternMatchAndRewrite) {
  CompilerPlugin plugin = CreatePlugin();
  LiteRtTransformation transformation;
  transformation.name = "ReplaceAddWithMul";
  transformation.pattern = ReplaceAddWithMul;
  AddTransformation(plugin, transformation);

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& tensor0 = subgraph.EmplaceTensor();
  auto& tensor1 = subgraph.EmplaceTensor();
  auto& tensor2 = subgraph.EmplaceTensor();

  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&tensor0, op);
  AttachInput(&tensor1, op);
  AttachOutput(&tensor2, op);

  ASSERT_EQ(subgraph.Ops().size(), 1);
  EXPECT_EQ(subgraph.Ops().front()->OpCode(), kLiteRtOpCodeTflAdd);

  LITERT_ASSERT_OK(plugin.GreedyPatternMatchAndRewrite(model));

  ASSERT_EQ(subgraph.Ops().size(), 1);
  EXPECT_EQ(subgraph.Ops().front()->OpCode(), kLiteRtOpCodeTflMul);
}

// A pattern that erases an op and then fails leaves the graph unchanged.
TEST_F(CompilerPluginFriend, FailedPatternKeepsErasedOp) {
  CompilerPlugin plugin = CreatePlugin();
  LiteRtTransformation transformation;
  transformation.name = "EraseThenFail";
  transformation.pattern = [](const LiteRtCompilerContext* context,
                              LiteRtBuilder builder,
                              LiteRtOp op) -> LiteRtStatus {
    LITERT_RETURN_IF_ERROR(LiteRtBuilderEraseOp(builder, op));
    return kLiteRtStatusErrorNotFound;
  };
  AddTransformation(plugin, transformation);

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& input = subgraph.EmplaceTensor();
  auto& output = subgraph.EmplaceTensor();
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&input, op);
  AttachOutput(&output, op);

  LITERT_ASSERT_OK(plugin.GreedyPatternMatchAndRewrite(model));

  EXPECT_THAT(subgraph.Ops(), ElementsAre(&op));
  EXPECT_THAT(input.Users(), ElementsAre(&op));
  EXPECT_EQ(output.DefiningOp(), &op);
}

TEST_F(CompilerPluginFriend, GreedyPatternMatchAndRewriteIterative) {
  CompilerPlugin plugin = CreatePlugin();
  // Transformation 1: Add -> Mul
  LiteRtTransformation transformation1;
  transformation1.name = "ReplaceAddWithMul";
  transformation1.pattern = ReplaceAddWithMul;
  AddTransformation(plugin, transformation1);

  // Transformation 2: Mul -> Sub
  LiteRtTransformation transformation2;
  transformation2.name = "ReplaceMulWithSub";
  transformation2.pattern = [](const LiteRtCompilerContext* context,
                               LiteRtBuilder builder,
                               LiteRtOp op) -> LiteRtStatus {
    if (op->OpCode() != kLiteRtOpCodeTflMul) {
      return kLiteRtStatusErrorNotFound;
    }
    LiteRtBuilderT* b = reinterpret_cast<LiteRtBuilderT*>(builder);
    auto& new_op = b->BuildOp(kLiteRtOpCodeTflSub, op->Inputs(), op->Outputs());
    (void)new_op;
    b->EraseOp(op);
    return kLiteRtStatusOk;
  };
  AddTransformation(plugin, transformation2);

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& tensor0 = subgraph.EmplaceTensor();
  auto& tensor1 = subgraph.EmplaceTensor();
  auto& tensor2 = subgraph.EmplaceTensor();

  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&tensor0, op);
  AttachInput(&tensor1, op);
  AttachOutput(&tensor2, op);

  ASSERT_EQ(subgraph.Ops().size(), 1);
  EXPECT_EQ(subgraph.Ops().front()->OpCode(), kLiteRtOpCodeTflAdd);

  LITERT_ASSERT_OK(plugin.GreedyPatternMatchAndRewrite(model));

  ASSERT_EQ(subgraph.Ops().size(), 1);
  // Should undergo Add -> Mul -> Sub
  EXPECT_EQ(subgraph.Ops().front()->OpCode(), kLiteRtOpCodeTflSub);
}

TEST_F(CompilerPluginFriend, DefaultAndMoveResetMaxTransformationIterations) {
  EXPECT_GE(kDefaultMaxTransformationIterations, 2000);
  CompilerPlugin plugin = CreatePlugin();
  EXPECT_EQ(plugin.GetMaxTransformationIterations(),
            kDefaultMaxTransformationIterations);
  plugin.SetMaxTransformationIterations(7);
  CompilerPlugin moved(std::move(plugin));
  EXPECT_EQ(moved.GetMaxTransformationIterations(), 7);
  // NOLINTNEXTLINE(bugprone-use-after-move)
  EXPECT_EQ(plugin.GetMaxTransformationIterations(),
            kDefaultMaxTransformationIterations);
}

TEST_F(CompilerPluginFriend, MaxTransformationIterations) {
  CompilerPlugin plugin = CreatePlugin();
  plugin.SetMaxTransformationIterations(5);

  // Define a helper template for transformation.
  auto add_transform = [&](const char* name, LiteRtPatternFn pattern) {
    LiteRtTransformation t;
    t.name = name;
    t.pattern = pattern;
    AddTransformation(plugin, t);
  };

  // Chain of transformations:
  // 1. Add -> Mul
  add_transform("Add_to_Mul",
                [](const LiteRtCompilerContext* context, LiteRtBuilder builder,
                   LiteRtOp op) -> LiteRtStatus {
                  if (op->OpCode() != kLiteRtOpCodeTflAdd)
                    return kLiteRtStatusErrorNotFound;
                  LiteRtBuilderT* b =
                      reinterpret_cast<LiteRtBuilderT*>(builder);
                  auto& new_op = b->BuildOp(kLiteRtOpCodeTflMul, op->Inputs(),
                                            op->Outputs());
                  (void)new_op;
                  b->EraseOp(op);
                  return kLiteRtStatusOk;
                });
  // 2. Mul -> Sub
  add_transform("Mul_to_Sub",
                [](const LiteRtCompilerContext* context, LiteRtBuilder builder,
                   LiteRtOp op) -> LiteRtStatus {
                  if (op->OpCode() != kLiteRtOpCodeTflMul)
                    return kLiteRtStatusErrorNotFound;
                  LiteRtBuilderT* b =
                      reinterpret_cast<LiteRtBuilderT*>(builder);
                  auto& new_op = b->BuildOp(kLiteRtOpCodeTflSub, op->Inputs(),
                                            op->Outputs());
                  (void)new_op;
                  b->EraseOp(op);
                  return kLiteRtStatusOk;
                });
  // 3. Sub -> Div
  add_transform("Sub_to_Div",
                [](const LiteRtCompilerContext* context, LiteRtBuilder builder,
                   LiteRtOp op) -> LiteRtStatus {
                  if (op->OpCode() != kLiteRtOpCodeTflSub)
                    return kLiteRtStatusErrorNotFound;
                  LiteRtBuilderT* b =
                      reinterpret_cast<LiteRtBuilderT*>(builder);
                  auto& new_op = b->BuildOp(kLiteRtOpCodeTflDiv, op->Inputs(),
                                            op->Outputs());
                  (void)new_op;
                  b->EraseOp(op);
                  return kLiteRtStatusOk;
                });
  // 4. Div -> Cos
  add_transform("Div_to_Cos",
                [](const LiteRtCompilerContext* context, LiteRtBuilder builder,
                   LiteRtOp op) -> LiteRtStatus {
                  if (op->OpCode() != kLiteRtOpCodeTflDiv)
                    return kLiteRtStatusErrorNotFound;
                  LiteRtBuilderT* b =
                      reinterpret_cast<LiteRtBuilderT*>(builder);
                  auto& new_op = b->BuildOp(kLiteRtOpCodeTflCos, op->Inputs(),
                                            op->Outputs());
                  (void)new_op;
                  b->EraseOp(op);
                  return kLiteRtStatusOk;
                });
  // 5. Cos -> Sin
  add_transform("Cos_to_Sin",
                [](const LiteRtCompilerContext* context, LiteRtBuilder builder,
                   LiteRtOp op) -> LiteRtStatus {
                  if (op->OpCode() != kLiteRtOpCodeTflCos)
                    return kLiteRtStatusErrorNotFound;
                  LiteRtBuilderT* b =
                      reinterpret_cast<LiteRtBuilderT*>(builder);
                  auto& new_op = b->BuildOp(kLiteRtOpCodeTflSin, op->Inputs(),
                                            op->Outputs());
                  (void)new_op;
                  b->EraseOp(op);
                  return kLiteRtStatusOk;
                });
  // 6. Sin -> Log (Should not happen if max iterations = 5)
  add_transform("Sin_to_Log",
                [](const LiteRtCompilerContext* context, LiteRtBuilder builder,
                   LiteRtOp op) -> LiteRtStatus {
                  if (op->OpCode() != kLiteRtOpCodeTflSin)
                    return kLiteRtStatusErrorNotFound;
                  LiteRtBuilderT* b =
                      reinterpret_cast<LiteRtBuilderT*>(builder);
                  auto& new_op = b->BuildOp(kLiteRtOpCodeTflLog, op->Inputs(),
                                            op->Outputs());
                  (void)new_op;
                  b->EraseOp(op);
                  return kLiteRtStatusOk;
                });

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& tensor0 = subgraph.EmplaceTensor();
  auto& tensor1 = subgraph.EmplaceTensor();
  auto& tensor2 = subgraph.EmplaceTensor();

  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&tensor0, op);
  AttachInput(&tensor1, op);
  AttachOutput(&tensor2, op);

  LITERT_ASSERT_OK(plugin.GreedyPatternMatchAndRewrite(model));
  // Iteration 0: Add -> Mul
  // Iteration 1: Mul -> Sub
  // Iteration 2: Sub -> Div
  // Iteration 3: Div -> Cos
  // Iteration 4: Cos -> Sin
  // Iteration 5: Stop (limit reached before checking Sin -> Log)

  ASSERT_EQ(subgraph.Ops().size(), 1);
  EXPECT_EQ(subgraph.Ops().front()->OpCode(), kLiteRtOpCodeTflSin);
}

TEST_F(CompilerPluginFriend, MultipleIndependentMatches) {
  CompilerPlugin plugin = CreatePlugin();
  LiteRtTransformation t;
  t.name = "Add_to_Mul";
  t.pattern = ReplaceAddWithMul;
  AddTransformation(plugin, t);

  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& t0 = subgraph.EmplaceTensor();
  auto& t1 = subgraph.EmplaceTensor();
  auto& t2 = subgraph.EmplaceTensor();
  auto& t3 = subgraph.EmplaceTensor();

  // Op 1: Add
  auto& op1 = subgraph.EmplaceOp();
  op1.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&t0, op1);
  AttachInput(&t0, op1);  // Dummy inputs
  AttachOutput(&t1, op1);

  // Op 2: Add
  auto& op2 = subgraph.EmplaceOp();
  op2.SetOpCode(kLiteRtOpCodeTflAdd);
  AttachInput(&t2, op2);
  AttachInput(&t2, op2);
  AttachOutput(&t3, op2);

  LITERT_ASSERT_OK(plugin.GreedyPatternMatchAndRewrite(model));

  ASSERT_EQ(subgraph.Ops().size(), 2);
  EXPECT_EQ(subgraph.Ops()[0]->OpCode(), kLiteRtOpCodeTflMul);
  EXPECT_EQ(subgraph.Ops()[1]->OpCode(), kLiteRtOpCodeTflMul);
}

TEST_F(CompilerPluginFriend,
       ApplyCompilerOptionsInputShapesWithoutOptionsIsNoOp) {
  CompilerPlugin plugin = CreatePlugin();
  LiteRtModelT model;
  MulGraph g = BuildMulSubgraph(model.EmplaceSubgraph(), /*inner_dim=*/16);

  LITERT_ASSERT_OK_AND_ASSIGN(bool applied,
                              ApplyCompilerOptionsInputShapes(plugin, model));
  EXPECT_FALSE(applied);

  EXPECT_EQ(Dim0(*g.in0), -1);
  EXPECT_EQ(Dim0(*g.out), -1);
}

TEST_F(CompilerPluginFriend,
       ApplyCompilerOptionsInputShapesRefinesInputShapes) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  const int32_t new_shape[] = {4, 16};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_opts,
      BuildOptionsWith(env, [&](CompilerOptions& co) -> Expected<void> {
        LITERT_RETURN_IF_ERROR(co.AddPositionalInputShape(new_shape));
        return co.AddPositionalInputShape(new_shape);
      }));
  CompilerPlugin plugin = CreatePlugin();
  SetOptions(plugin, built_opts.get());

  LiteRtModelT model;
  MulGraph g = BuildMulSubgraph(model.EmplaceSubgraph(), /*inner_dim=*/16);

  LITERT_ASSERT_OK_AND_ASSIGN(bool applied,
                              ApplyCompilerOptionsInputShapes(plugin, model));
  EXPECT_TRUE(applied);

  EXPECT_EQ(Dim0(*g.in0), 4);
  EXPECT_EQ(Dim1(*g.in0), 16);
  EXPECT_EQ(Dim0(*g.in1), 4);
  EXPECT_EQ(Dim0(*g.out), 4);
  EXPECT_EQ(Dim1(*g.out), 16);
}

TEST_F(CompilerPluginFriend,
       ApplyCompilerOptionsInputShapesKeepsDynamicDimsWhenRequested) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  const int32_t new_shape[] = {-1, 16};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_opts,
      BuildOptionsWith(env, [&](CompilerOptions& co) -> Expected<void> {
        LITERT_RETURN_IF_ERROR(co.AddPositionalInputShape(new_shape));
        return co.AddPositionalInputShape(new_shape);
      }));
  CompilerPlugin plugin = CreatePlugin();
  SetOptions(plugin, built_opts.get());

  LiteRtModelT model;
  MulGraph g = BuildMulSubgraph(model.EmplaceSubgraph(), /*inner_dim=*/16);

  LITERT_ASSERT_OK_AND_ASSIGN(bool applied,
                              ApplyCompilerOptionsInputShapes(plugin, model));
  EXPECT_TRUE(applied);

  EXPECT_EQ(Dim0(*g.in0), -1);
  EXPECT_EQ(Dim0(*g.out), -1);
  EXPECT_EQ(Dim1(*g.out), 16);
}

TEST_F(CompilerPluginFriend,
       ApplyCompilerOptionsInputShapesRefinesMultipleSignatures) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  const int32_t prefill_shape[] = {1, 512};
  const int32_t decode_shape[] = {1, 1};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_opts,
      BuildOptionsWith(env, [&](CompilerOptions& co) -> Expected<void> {
        LITERT_RETURN_IF_ERROR(
            co.AddSignatureInputShape("prefill", "tokens", prefill_shape));
        LITERT_RETURN_IF_ERROR(
            co.AddSignatureInputShape("prefill", "mask", prefill_shape));
        LITERT_RETURN_IF_ERROR(
            co.AddSignatureInputShape("decode", "tokens", decode_shape));
        return co.AddSignatureInputShape("decode", "mask", decode_shape);
      }));
  CompilerPlugin plugin = CreatePlugin();
  SetOptions(plugin, built_opts.get());

  LiteRtModelT model;
  auto& prefill_sg = model.EmplaceSubgraph();
  MulGraph prefill = BuildMulSubgraph(prefill_sg, /*inner_dim=*/512);
  model.EmplaceSignature(&prefill_sg,
                         std::vector<std::string>{"tokens", "mask"},
                         std::vector<LiteRtTensor>{prefill.in0, prefill.in1},
                         std::vector<std::string>{"out"},
                         std::vector<LiteRtTensor>{prefill.out}, "prefill");
  auto& decode_sg = model.EmplaceSubgraph();
  MulGraph decode = BuildMulSubgraph(decode_sg, /*inner_dim=*/1);
  model.EmplaceSignature(&decode_sg, std::vector<std::string>{"tokens", "mask"},
                         std::vector<LiteRtTensor>{decode.in0, decode.in1},
                         std::vector<std::string>{"out"},
                         std::vector<LiteRtTensor>{decode.out}, "decode");

  LITERT_ASSERT_OK_AND_ASSIGN(bool applied,
                              ApplyCompilerOptionsInputShapes(plugin, model));
  EXPECT_TRUE(applied);

  EXPECT_EQ(Dim0(*prefill.out), 1);
  EXPECT_EQ(Dim1(*prefill.out), 512);
  EXPECT_EQ(Dim0(*decode.out), 1);
  EXPECT_EQ(Dim1(*decode.out), 1);
}

TEST_F(CompilerPluginFriend,
       ApplyCompilerOptionsInputShapesSkipsPrunedSignatures) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  const int32_t prefill_shape[] = {1, 512};
  const int32_t decode_shape[] = {1, 1};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_opts,
      BuildOptionsWith(env, [&](CompilerOptions& co) -> Expected<void> {
        LITERT_RETURN_IF_ERROR(
            co.AddSignatureInputShape("prefill", "tokens", prefill_shape));
        LITERT_RETURN_IF_ERROR(
            co.AddSignatureInputShape("prefill", "mask", prefill_shape));
        LITERT_RETURN_IF_ERROR(
            co.AddSignatureInputShape("decode", "tokens", decode_shape));
        return co.AddSignatureInputShape("decode", "mask", decode_shape);
      }));
  built_opts->selected_signature_keys = {"prefill"};
  CompilerPlugin plugin = CreatePlugin();
  SetOptions(plugin, built_opts.get());

  LiteRtModelT model;
  auto& prefill_sg = model.EmplaceSubgraph();
  MulGraph prefill = BuildMulSubgraph(prefill_sg, /*inner_dim=*/512);
  model.EmplaceSignature(&prefill_sg,
                         std::vector<std::string>{"tokens", "mask"},
                         std::vector<LiteRtTensor>{prefill.in0, prefill.in1},
                         std::vector<std::string>{"out"},
                         std::vector<LiteRtTensor>{prefill.out}, "prefill");
  auto& decode_sg = model.EmplaceSubgraph();
  MulGraph decode = BuildMulSubgraph(decode_sg, /*inner_dim=*/1);
  model.EmplaceSignature(&decode_sg, std::vector<std::string>{"tokens", "mask"},
                         std::vector<LiteRtTensor>{decode.in0, decode.in1},
                         std::vector<std::string>{"out"},
                         std::vector<LiteRtTensor>{decode.out}, "decode");

  const absl::string_view retained[] = {"prefill"};
  LITERT_ASSERT_OK(PruneModelToSignatures(model, retained));

  LITERT_ASSERT_OK_AND_ASSIGN(bool applied,
                              ApplyCompilerOptionsInputShapes(plugin, model));
  EXPECT_TRUE(applied);
  EXPECT_EQ(Dim0(*prefill.out), 1);
  EXPECT_EQ(Dim1(*prefill.out), 512);
}

TEST_F(
    CompilerPluginFriend,
    ApplyCompilerOptionsInputShapesCanonicalizesEmptyAndDefaultSignatureKey) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  const int32_t shape[] = {6, 16};
  // Mixing "" and "serving_default" for positional inputs on the default
  // signature must group them into the same signature call.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_opts,
      BuildOptionsWith(env, [&](CompilerOptions& co) -> Expected<void> {
        LITERT_RETURN_IF_ERROR(co.AddPositionalInputShape("", shape));
        return co.AddPositionalInputShape("serving_default", shape);
      }));
  CompilerPlugin plugin = CreatePlugin();
  SetOptions(plugin, built_opts.get());

  LiteRtModelT model;
  auto& sg = model.EmplaceSubgraph();
  MulGraph g = BuildMulSubgraph(sg, /*inner_dim=*/16);
  model.EmplaceSignature(
      &sg, std::vector<std::string>{"arg0", "arg1"},
      std::vector<LiteRtTensor>{g.in0, g.in1}, std::vector<std::string>{"out"},
      std::vector<LiteRtTensor>{g.out}, "serving_default");

  LITERT_ASSERT_OK_AND_ASSIGN(bool applied,
                              ApplyCompilerOptionsInputShapes(plugin, model));
  EXPECT_TRUE(applied);
  EXPECT_EQ(Dim0(*g.out), 6);
  EXPECT_EQ(Dim1(*g.out), 16);
}

TEST_F(CompilerPluginFriend,
       ApplyCompilerOptionsInputShapesCompositeOpShapePropagation) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, litert::Environment::Create({}));
  const int32_t new_shape[] = {8, 32};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto built_opts,
      BuildOptionsWith(env, [&](CompilerOptions& co) -> Expected<void> {
        LITERT_RETURN_IF_ERROR(co.AddPositionalInputShape(new_shape));
        return co.AddPositionalInputShape(new_shape);
      }));
  CompilerPlugin plugin = CreatePlugin();
  SetOptions(plugin, built_opts.get());

  LiteRtModelT model;
  auto& main_sg = model.EmplaceSubgraph();
  auto& decomp_sg = model.EmplaceSubgraph();
  // Decomposition subgraph (index 1): plain TflMul.
  MulGraph decomp = BuildMulSubgraph(decomp_sg, /*inner_dim=*/32);
  // Main subgraph: composite op delegating to decomposition subgraph 1.
  MulGraph outer =
      BuildMulSubgraph(main_sg, /*inner_dim=*/32, kLiteRtOpCodeShloComposite);
  tflite::StableHLOCompositeOptionsT comp_options;
  comp_options.name = "test_composite";
  comp_options.decomposition_subgraph_index = 1;
  internal::TflOptions2 tfl_options;
  tfl_options.type = ::tflite::BuiltinOptions2_StableHLOCompositeOptions;
  tfl_options.Set(std::move(comp_options));
  litert::internal::SetTflOptions2(*main_sg.Ops().front(),
                                   std::move(tfl_options));

  LITERT_ASSERT_OK_AND_ASSIGN(bool applied,
                              ApplyCompilerOptionsInputShapes(plugin, model));
  EXPECT_TRUE(applied);

  EXPECT_EQ(Dim0(*outer.out), 8);
  EXPECT_EQ(Dim1(*outer.out), 32);
  EXPECT_EQ(Dim0(*decomp.in0), 8);
  EXPECT_EQ(Dim0(*decomp.out), 8);
}

TEST(CompilerPluginTest, LoadPlugin_NewerVersionNegotiation) {
  // Loads example_plugin.so (which reports the next minor ABI version),
  // verifying the runtime negotiates the newer minor ABI via forward
  // compatibility.
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin,
      CompilerPlugin::FindPlugin(kTestManufacturer,
                                 {GetLiteRtPath(kTestPluginSearchPath)}));
  EXPECT_EQ(plugin.NegotiatedVersion().major,
            LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR);
  EXPECT_EQ(plugin.NegotiatedVersion().minor,
            LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR + 1);
  EXPECT_EQ(plugin.SocManufacturer(), kTestManufacturer);
  LITERT_ASSERT_OK_AND_ASSIGN(auto hw, plugin.SupportedHardware());
  EXPECT_EQ(hw, kLiteRtHwAcceleratorNpu);
  LITERT_ASSERT_OK_AND_ASSIGN(auto sdk, plugin.SdkVersion());
  EXPECT_EQ(sdk, "1.0.0-example");
}

}  // namespace litert::internal
