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

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_extended_model.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/core/model/model.h"
#include "litert/core/model/subgraph_refs.h"
#include "litert/test/load_test_model.h"
#include "litert/test/matchers.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/cc/litert_compiler_plugin.h"
#include "litert/vendors/examples/example_common.h"

namespace litert {
namespace {

using ::testing::HasSubstr;
using ::testing::Not;

TEST(TestDummyPlugin, GetConfigInfo) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  ASSERT_STREQ(plugin.Api()->get_compiler_plugin_soc_manufacturer(),
               "ExampleSocManufacturer");

  LiteRtParamIndex num_supported_soc_models;
  LITERT_ASSERT_OK(plugin.Api()->get_num_compiler_plugin_supported_models(
      plugin.Get(), &num_supported_soc_models));
  ASSERT_EQ(num_supported_soc_models, 1);

  const char* soc_model_name;
  LITERT_ASSERT_OK(plugin.Api()->get_compiler_plugin_supported_soc_model(
      plugin.Get(), 0, &soc_model_name));
  ASSERT_STREQ(soc_model_name, "ExampleSocModel");
}

TEST(TestCallDummyPlugin, PartitionSimpleMultiAdd) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("simple_multi_op.tflite");

  LITERT_ASSERT_OK_AND_ASSIGN(Subgraph subgraph, model.Subgraph(0));

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, subgraph.Get(), &selected_op_list));
  const auto selected_ops = selected_op_list.Values();

  ASSERT_EQ(selected_ops.size(), 2);
  ASSERT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeTflMul);
  ASSERT_EQ(selected_ops[1].first->OpCode(), kLiteRtOpCodeTflMul);
}

TEST(TestCallDummyPlugin, CompileMulSubgraph) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("mul_simple.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), /*soc_model=*/nullptr, model.Get(), &compiled));

  const void* byte_code;
  size_t byte_code_size;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, /*byte_code_idx=*/0, &byte_code, &byte_code_size));

  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);
  ASSERT_EQ(byte_code_string,
            "SUBGRAPH "
            "partition_0\nversion:1\ninputs:0,1\noutputs:3\nconst_map:\n"
            "tensors:[2x2],[2x2],[2x2],[2x2]\nops:mul(0,0)(2)~mul(2,1)(3)\n");

  LiteRtParamIndex byte_code_idx;
  const void* op_data;
  size_t op_data_size;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
      compiled, /*call_idx=*/0, &op_data, &op_data_size, &byte_code_idx));

  absl::string_view op_data_string(reinterpret_cast<const char*>(op_data),
                                   op_data_size);
  ASSERT_EQ(op_data_string, "partition_0");

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestCallDummyPlugin, RegisterAllTransformations) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  LiteRtTransformation* transformations;
  LiteRtParamIndex num_transformations;
  LITERT_ASSERT_OK(plugin.Api()->register_all_transformations(
      plugin.Get(), &transformations, &num_transformations));
  ASSERT_EQ(num_transformations, 2);
  ASSERT_STREQ(transformations[0].name, "MyTransformation0");
  ASSERT_EQ(transformations[0].benefit, 100);
}

TEST(TestCallDummyPlugin, CheckCompilerCompatibility) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  LiteRtApiVersion api_version = {.major = 1, .minor = 0, .patch = 0};
  LiteRtEnvironmentOptions env = nullptr;
  LiteRtOptions options = nullptr;
  LITERT_ASSERT_OK(plugin.Api()->check_compiler_compatibility(
      api_version, plugin.Get(), env, options, "ExampleSocModel"));

  EXPECT_EQ(
      kLiteRtStatusErrorUnsupportedCompilerVersion,
      plugin.Api()->check_compiler_compatibility(
          api_version, plugin.Get(), env, options, "UnsupportedSocModel"));
}

TEST(TestCallDummyPlugin, CompileMultiSubgraphWithSharedWeights) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("cst_multi_subgraph.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), /*soc_model=*/nullptr, model.Get(), &compiled));

  const void* byte_code;
  size_t byte_code_size;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, /*byte_code_idx=*/0, &byte_code, &byte_code_size));

  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);

  EXPECT_THAT(byte_code_string, ::testing::HasSubstr("BUFFER "));
  EXPECT_THAT(byte_code_string, ::testing::HasSubstr("SUBGRAPH partition_0"));
  EXPECT_THAT(byte_code_string, ::testing::HasSubstr("SUBGRAPH partition_1"));
  EXPECT_THAT(byte_code_string, ::testing::HasSubstr("const_map:"));

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestCallDummyPlugin, PartitionV2InspectsModelSubgraphs) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin, StaticallyLinkedPlugin::Create(LrtGetCompilerContext()));

  ASSERT_TRUE(LITERT_ABI_HAS_API(plugin.Api(), /*req_major=*/1,
                                 compiler_plugin_partition_v2));
  auto model = testing::LoadTestFileModel("rms_norm_composite.tflite");

  // Non-empty decomposition without nested refs is accepted.
  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition_v2(
      plugin.Get(), /*soc_model=*/nullptr, model.Get(), /*subgraph_index=*/0,
      &selected_op_list));
  const auto selected_ops = selected_op_list.Values();
  ASSERT_EQ(selected_ops.size(), 1);
  EXPECT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeShloComposite);

  // A decomposition holding an op that references a subgraph is rejected:
  // point the composite at subgraph 0, which holds the composite itself.
  LiteRtOpT& composite = *selected_ops[0].first;
  ASSERT_EQ(internal::RetargetSubgraphRefs(composite, /*from=*/1, /*to=*/0), 1);
  LiteRtOpListT nested_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition_v2(
      plugin.Get(), /*soc_model=*/nullptr, model.Get(), /*subgraph_index=*/0,
      &nested_op_list));
  EXPECT_TRUE(nested_op_list.Values().empty());
  ASSERT_EQ(internal::RetargetSubgraphRefs(composite, /*from=*/0, /*to=*/1), 1);

  // An empty decomposition is rejected.
  model.Get()->Subgraph(1).RemoveOpIf([](const LiteRtOpT&) { return true; });
  LiteRtOpListT rejected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition_v2(
      plugin.Get(), /*soc_model=*/nullptr, model.Get(), /*subgraph_index=*/0,
      &rejected_op_list));
  EXPECT_TRUE(rejected_op_list.Values().empty());
}

TEST(TestCallDummyPlugin, CompileV2CompilesOnlyLeadingEntrySubgraphs) {
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugin, StaticallyLinkedPlugin::Create(LrtGetCompilerContext()));

  ASSERT_TRUE(LITERT_ABI_HAS_API(plugin.Api(), /*req_major=*/1,
                                 compiler_plugin_compile_v2));
  auto model = testing::LoadTestFileModel("cst_multi_subgraph.tflite");
  ASSERT_EQ(model.Get()->NumSubgraphs(), 2);

  LiteRtCompiledResult compiled = nullptr;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile_v2(
      plugin.Get(), /*soc_model=*/nullptr, model.Get(),
      /*num_entry_subgraphs=*/1, &compiled));

  LiteRtParamIndex num_calls = 0;
  LITERT_ASSERT_OK(
      plugin.Api()->get_num_compiled_result_calls(compiled, &num_calls));
  EXPECT_EQ(num_calls, 1);

  const void* byte_code = nullptr;
  size_t byte_code_size = 0;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, /*byte_code_idx=*/0, &byte_code, &byte_code_size));
  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);
  EXPECT_THAT(byte_code_string, HasSubstr("SUBGRAPH partition_0"));
  EXPECT_THAT(byte_code_string, Not(HasSubstr("SUBGRAPH partition_1")));

  plugin.Api()->destroy_compiled_result(compiled);

  // Entry count larger than the number of subgraphs is rejected.
  LiteRtCompiledResult bad_result = nullptr;
  EXPECT_EQ(plugin.Api()->compiler_plugin_compile_v2(
                plugin.Get(), /*soc_model=*/nullptr, model.Get(),
                /*num_entry_subgraphs=*/3, &bad_result),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(bad_result, nullptr);
}

TEST(TestCallDummyPlugin, CompileAoT) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("mul_simple.tflite");

  LiteRtCompiledResult result;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "AoT_Only", model.Get(), &result));

  LiteRtJitExecutable handle = nullptr;
  LITERT_ASSERT_OK(
      plugin.Api()->get_compiled_result_handle(result, 0, &handle));
  EXPECT_EQ(handle, nullptr);

  const void* byte_code;
  size_t byte_code_size;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      result, 0, &byte_code, &byte_code_size));

  auto byte_code_buf = litert::BufferRef<uint8_t>(
      reinterpret_cast<const uint8_t*>(byte_code), byte_code_size);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto example_global_graph,
      litert::example::ExampleGlobalGraph::Parse(byte_code_buf));

  EXPECT_EQ(example_global_graph.subgraphs_.size(), 1);
  EXPECT_EQ(example_global_graph.subgraphs_.count("partition_0"), 1u);

  plugin.Api()->destroy_compiled_result(result);
}

TEST(TestCallDummyPlugin, CompileJitHandle) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("mul_simple.tflite");

  LiteRtCompiledResult result;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "JustInTime", model.Get(), &result));

  LiteRtJitExecutable handle = nullptr;
  LITERT_ASSERT_OK(
      plugin.Api()->get_compiled_result_handle(result, 0, &handle));
  ASSERT_NE(handle, nullptr);

  auto* example_global_graph_ptr =
      reinterpret_cast<const litert::example::ExampleGlobalGraph*>(handle);

  EXPECT_EQ(example_global_graph_ptr->subgraphs_.size(), 1);
  EXPECT_EQ(example_global_graph_ptr->subgraphs_.count("partition_0"), 1u);

  plugin.Api()->destroy_compiled_result(result);
}

// Simulates a plugin built against a future minor version of the compiler
// plugin ABI, one past LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR: the official
// LiteRtCompilerPluginInterface_V1 members, in order, followed by a member
// (`dummy`) that the current table does not have. Used to test minor version
// append-only extensibility (abi_header at offset 0, new members appended at
// the end).
typedef LiteRtStatus (*LiteRtCompilerPluginDummyT)(
    LiteRtCompilerPlugin compiler_plugin);

typedef struct LiteRtCompilerPluginInterface_V1NextMinor {
  LiteRtAbiHeader abi_header;

  LiteRtGetCompilerPluginVersionT get_compiler_plugin_version;
  LiteRtGetCompilerPluginSocManufacturerT get_compiler_plugin_soc_manufacturer;
  LiteRtCreateCompilerPluginT create_compiler_plugin;
  LiteRtDestroyCompilerPluginT destroy_compiler_plugin;

  LiteRtGetCompilerPluginSupportedHardwareT
      get_compiler_plugin_supported_hardware;
  LiteRtGetNumCompilerPluginSupportedSocModelsT
      get_num_compiler_plugin_supported_models;
  LiteRtGetCompilerPluginSupportedSocModelT
      get_compiler_plugin_supported_soc_model;

  LiteRtCompilerPluginPartitionT compiler_plugin_partition;
  LiteRtCompilerPluginCompileT compiler_plugin_compile;

  LiteRtDestroyCompiledResultT destroy_compiled_result;
  LiteRtGetCompiledResultByteCodeT get_compiled_result_byte_code;
  LiteRtCompiledResultNumByteCodeModulesT get_compiled_result_num_byte_code;
  LiteRtGetCompiledResultCallInfoT get_compiled_result_call_info;
  LiteRtGetNumCompiledResultCallsT get_num_compiled_result_calls;
  LiteRtCompilerPluginRegisterAllTransformationsT register_all_transformations;

  LiteRtGetCompilerPluginSDKVersionT get_compiler_plugin_sdk_version;
  LiteRtGetCompiledResultHandleT get_compiled_result_handle;
  LiteRtCompilerPluginCheckCompilerCompatibilityT check_compiler_compatibility;
  LiteRtCompilerPluginPartitionV2T compiler_plugin_partition_v2;
  LiteRtCompilerPluginCompileV2T compiler_plugin_compile_v2;

  // Appended in the next minor version:
  LiteRtCompilerPluginDummyT dummy;
} LiteRtCompilerPluginInterface_V1NextMinor;

// The extension must not overlap members of the official table.
static_assert(offsetof(LiteRtCompilerPluginInterface_V1NextMinor,
                       compiler_plugin_partition_v2) ==
              offsetof(LiteRtCompilerPluginInterface_V1,
                       compiler_plugin_partition_v2));
static_assert(offsetof(LiteRtCompilerPluginInterface_V1NextMinor,
                       compiler_plugin_compile_v2) ==
              offsetof(LiteRtCompilerPluginInterface_V1,
                       compiler_plugin_compile_v2));
static_assert(offsetof(LiteRtCompilerPluginInterface_V1NextMinor, dummy) ==
              sizeof(LiteRtCompilerPluginInterface_V1));

TEST(TestCallDummyPlugin, VersionNegotiationNextMinor) {
  const LiteRtCompilerPluginInterface_V1NextMinor* api_next_minor = nullptr;
  LiteRtApiVersion runtime_version = {
      1, LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR + 1, 0};
  LiteRtStatus status = LiteRtCompilerPluginQueryInterface(
      kLiteRtCompilerPluginInterfaceBasic, runtime_version,
      reinterpret_cast<LiteRtInterface*>(&api_next_minor));

  ASSERT_EQ(status, kLiteRtStatusOk);
  ASSERT_NE(api_next_minor, nullptr);
  EXPECT_EQ(api_next_minor->abi_header.major_version, 1);
  EXPECT_EQ(api_next_minor->abi_header.minor_version,
            LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR + 1);
  EXPECT_TRUE(LITERT_ABI_HAS_API(api_next_minor, /*req_major=*/1, dummy));

  LiteRtCompilerPlugin plugin = nullptr;
  LITERT_ASSERT_OK(api_next_minor->create_compiler_plugin(
      LrtGetCompilerContext(), &plugin, /*env=*/nullptr, /*options=*/nullptr));
  ASSERT_NE(plugin, nullptr);

  LITERT_ASSERT_OK(api_next_minor->dummy(plugin));
  EXPECT_EQ(api_next_minor->dummy(nullptr), kLiteRtStatusErrorInvalidArgument);

  api_next_minor->destroy_compiler_plugin(plugin);
}

}  // namespace
}  // namespace litert
