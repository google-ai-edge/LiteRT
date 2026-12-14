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
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/litert_op_options.h"
#include "litert/c/options/litert_google_tensor_options.h"
#include "litert/c/options/litert_google_tensor_options_type.h"
#include "litert/cc/internal/litert_extended_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_google_tensor_options.h"
#include "litert/compiler/cc/litert_model.h"
#include "litert/core/model/model.h"
#include "litert/test/common.h"
#include "litert/test/load_test_model.h"
#include "litert/test/matchers.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/cc/litert_compiler_plugin.h"
// copybara:uncomment_begin(google-only)
// #ifdef BUILD_FOR_3P
// #include "litert/vendors/google_tensor/compiler/google_tensor_options_3p.pb.h"
// #else
// copybara:uncomment_end
#include "litert/vendors/google_tensor/compiler/google_tensor_options.pb.h"
// copybara:uncomment_begin(google-only)
// #endif  // BUILD_FOR_3P
// copybara:uncomment_end

namespace google_tensor {
enum class FilterOutcome { kRunOnTpu, kDoNotRunOnTpu };
FilterOutcome GetFilterOutcome(
    const ::litert::compiler::Op& op,
    const ::third_party::odml::litert::litert::vendors::google_tensor::
        compiler::OpFilters& op_filters);
}  // namespace google_tensor

namespace litert {
namespace {

using ::google_tensor::FilterOutcome;
using ::litert::google_tensor::GoogleTensorOptions;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::TempDir;
using ::testing::UnorderedElementsAreArray;
using ::third_party::odml::litert::litert::vendors::google_tensor::compiler::
    OpFilters;

TEST(TestGoogleTensorPlugin, GetConfigInfo) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  ASSERT_STREQ(plugin.Api()->get_compiler_plugin_soc_manufacturer(), "Google");

  const std::vector<std::string> expected_soc_models = {
      "Tensor_G3", "Tensor_G4", "Tensor_G5", "Tensor_G6",
  // copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
      // "Tensor_G7",
// #endif  // !BUILD_FOR_3P
        // copybara:uncomment_end
  };

  LiteRtParamIndex num_supported_soc_models;
  LITERT_ASSERT_OK(plugin.Api()->get_num_compiler_plugin_supported_models(
      plugin.Get(), &num_supported_soc_models));
  ASSERT_EQ(num_supported_soc_models, expected_soc_models.size());

  std::vector<std::string> soc_model_names;
  for (int i = 0; i < num_supported_soc_models; ++i) {
    const char* soc_model_name;
    LITERT_ASSERT_OK(plugin.Api()->get_compiler_plugin_supported_soc_model(
        plugin.Get(), i, &soc_model_name));
    soc_model_names.push_back(soc_model_name);
  }
  EXPECT_THAT(soc_model_names, UnorderedElementsAreArray(expected_soc_models));
}

TEST(TestCallGoogleTensorPlugin, PartitionSimpleMultiAdd) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  ExtendedModel model = testing::LoadTestFileModel("simple_multi_op.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(Subgraph subgraph, model.Subgraph(0));

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, subgraph.Get(), &selected_op_list));
  const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
      selected_op_list.Values();

  ASSERT_THAT(selected_ops.size(), 4);
  ASSERT_THAT(selected_ops[0].first->OpCode(), kLiteRtOpCodeTflAdd);
  ASSERT_THAT(selected_ops[1].first->OpCode(), kLiteRtOpCodeTflMul);
}

TEST(TestCallGoogleTensorPlugin, PartitionWithOpFiltersRunOnCpu) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
                              options.GetOptions<GoogleTensorOptions>());

  std::string temp_file =
      ::testing::TempDir() + "/test_op_filters_cpu.textproto";
  std::ofstream out(temp_file);
  out << "filter_behavior: MATCHES_NOT_RUN_ON_TPU\n";
  out << "filters {\n";
  out << "  op_name_pattern: \".*\"\n";  // Block all operations
  out << "}\n";
  out.close();

  google_tensor_options.SetOpFiltersProto(temp_file);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));

  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("simple_multi_op.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, subgraph.Get(), &selected_op_list));
  const auto selected_ops = selected_op_list.Values();

  // All ops should be blocked by the filter and fall back to CPU.
  ASSERT_EQ(selected_ops.size(), 0);
}

TEST(TestGoogleTensorPlugin, GetFilterOutcome) {
  auto model = testing::LoadTestFileModel("simple_multi_op.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));
  litert::compiler::Subgraph compiler_subgraph(LrtGetCompilerContext(),
                                               subgraph.Get());
  auto ops = compiler_subgraph.Ops();
  ASSERT_FALSE(ops.empty());
  auto op = ops[0];
  auto outputs = op.Outputs();
  ASSERT_FALSE(outputs.empty());
  auto output_name = outputs[0].Name();

  litert::compiler::Op compiler_op(LrtGetCompilerContext(), op.Get());

  OpFilters filters;

  // 1. Empty filter list (Default Blocklist) -> kRunOnTpu
  EXPECT_EQ(::google_tensor::GetFilterOutcome(compiler_op, filters),
            FilterOutcome::kRunOnTpu);

  // 2. Empty filter list (Allowlist) -> kDoNotRunOnTpu
  filters.set_filter_behavior(OpFilters::MATCHES_RUN_ON_TPU);
  EXPECT_EQ(::google_tensor::GetFilterOutcome(compiler_op, filters),
            FilterOutcome::kDoNotRunOnTpu);

  // 3. MATCHES_NOT_RUN_ON_TPU (Blocklist) - Match -> kDoNotRunOnTpu
  filters.set_filter_behavior(OpFilters::MATCHES_NOT_RUN_ON_TPU);
  auto* filter1 = filters.add_filters();
  filter1->set_op_name_pattern(std::string(output_name));
  EXPECT_EQ(::google_tensor::GetFilterOutcome(op, filters),
            FilterOutcome::kDoNotRunOnTpu);

  // 4. MATCHES_NOT_RUN_ON_TPU (Blocklist) - No Match -> kRunOnTpu
  filter1->set_op_name_pattern("some_unmatched_name");
  EXPECT_EQ(::google_tensor::GetFilterOutcome(compiler_op, filters),
            FilterOutcome::kRunOnTpu);

  // 5. MATCHES_RUN_ON_TPU (Allowlist) - No Match -> kDoNotRunOnTpu
  filters.set_filter_behavior(OpFilters::MATCHES_RUN_ON_TPU);
  EXPECT_EQ(::google_tensor::GetFilterOutcome(compiler_op, filters),
            FilterOutcome::kDoNotRunOnTpu);

  // 6. MATCHES_RUN_ON_TPU (Allowlist) - Match -> kRunOnTpu
  filter1->set_op_name_pattern(std::string(output_name));
  EXPECT_EQ(::google_tensor::GetFilterOutcome(op, filters),
            FilterOutcome::kRunOnTpu);

  // 7. Empty op_name_pattern (should be ignored) -> kRunOnTpu
  filters.clear_filters();
  filters.set_filter_behavior(OpFilters::MATCHES_NOT_RUN_ON_TPU);
  auto* filter2 = filters.add_filters();
  filter2->set_op_name_pattern("");
  EXPECT_EQ(::google_tensor::GetFilterOutcome(compiler_op, filters),
            FilterOutcome::kRunOnTpu);
}

TEST(TestCallGoogleTensorPlugin, PartitionWithOpFiltersRunOnTpu) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
                              options.GetOptions<GoogleTensorOptions>());

  std::string temp_file =
      ::testing::TempDir() + "/test_op_filters_tpu.textproto";
  std::ofstream out(temp_file);
  out << "filter_behavior: MATCHES_RUN_ON_TPU\n";
  out << "filters {\n";
  out << "  op_name_pattern: \"will_not_match_anything\"\n";  // Allow nothing
  out << "}\n";
  out.close();

  google_tensor_options.SetOpFiltersProto(temp_file);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));

  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("simple_multi_op.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, subgraph.Get(), &selected_op_list));
  const auto selected_ops = selected_op_list.Values();

  // Since nothing matches the allowlist, everything should fall back to CPU.
  ASSERT_EQ(selected_ops.size(), 0);
}

TEST(TestCallGoogleTensorPlugin, CompileMulSubgraph) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  ExtendedModel model = testing::LoadTestFileModel("mul_simple.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "Tensor_G5", model.Get(), &compiled));
  absl::Cleanup compiled_cleanup = [&plugin, &compiled] {
    plugin.Api()->destroy_compiled_result(compiled);
  };

  const void* byte_code;
  size_t byte_code_size;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, 0, &byte_code, &byte_code_size));
  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);
  ASSERT_FALSE(byte_code_string.empty());

  const void* op_data;
  size_t op_data_size;
  LiteRtParamIndex byte_code_idx;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
      compiled, 0, &op_data, &op_data_size, &byte_code_idx));
  absl::string_view op_data_string(reinterpret_cast<const char*>(op_data),
                                   op_data_size);
  ASSERT_THAT(op_data_string, "subgraph_0_fn");
}

TEST(TestCallGoogleTensorPlugin, CompileMulSubgraphWithOptions) {
  LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(Options options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(GoogleTensorOptions & google_tensor_options,
                              options.GetOptions<GoogleTensorOptions>());
  google_tensor_options.SetFloatTruncationType(
      kLiteRtGoogleTensorFloatTruncationTypeBfloat16);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));

  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("mul_simple.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "Tensor_G5", model.Get(), &compiled));
  absl::Cleanup compiled_cleanup = [&plugin, &compiled] {
    plugin.Api()->destroy_compiled_result(compiled);
  };

  const void* byte_code;
  size_t byte_code_size;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, 0, &byte_code, &byte_code_size));
  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);
  ASSERT_FALSE(byte_code_string.empty());

  const void* op_data;
  size_t op_data_size;
  LiteRtParamIndex byte_code_idx;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
      compiled, 0, &op_data, &op_data_size, &byte_code_idx));
  absl::string_view op_data_string(reinterpret_cast<const char*>(op_data),
                                   op_data_size);
  ASSERT_THAT(op_data_string, "subgraph_0_fn");
}

TEST(TestCallGoogleTensorPlugin, PartitionRmsNormCompositeOp) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  ExtendedModel model = testing::LoadTestFileModel(
      "stablehlo/stablehlo_composite_rms_norm.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(Subgraph subgraph, model.Subgraph(0));

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, subgraph.Get(), &selected_op_list));
  const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
      selected_op_list.Values();

  ASSERT_EQ(selected_ops.size(), 1);
  EXPECT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeShloComposite);
}

TEST(TestCallGoogleTensorPlugin, PartitionUnsupportedCompositeOp) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  ExtendedModel model = testing::LoadTestFileModel(
      "stablehlo/stablehlo_composite_softmax.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(Subgraph subgraph, model.Subgraph(0));

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, subgraph.Get(), &selected_op_list));
  const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
      selected_op_list.Values();

  ASSERT_EQ(selected_ops.size(), 0);
}

void AddCompositeOpToSubgraph(LiteRtSubgraphT& subgraph,
                              absl::string_view composite_name,
                              absl::Span<const LiteRtElementType> operand_types,
                              absl::Span<const LiteRtElementType> result_types,
                              bool is_quantized = false) {
  LiteRtOpT& composite = subgraph.EmplaceOp();
  composite.SetOpCode(kLiteRtOpCodeShloComposite);
  ::tflite::StableHLOCompositeOptionsT opts;
  opts.name = std::string(composite_name);
  opts.decomposition_subgraph_index = 0;
  litert::internal::TflOptions2 options;
  options.type = tflite::BuiltinOptions2_StableHLOCompositeOptions;
  options.Set(std::move(opts));
  litert::internal::SetTflOptions2(composite, std::move(options));

  for (const LiteRtElementType type : operand_types) {
    LiteRtTensorT& input_tensor = subgraph.EmplaceTensor();
    input_tensor.SetType(MakeRankedTensorType(type, {1, 4}));
    if (is_quantized) {
      input_tensor.SetQarams(MakePerTensorQuantization(0.05f, 128));
    }
    litert::internal::AttachInput(&input_tensor, composite);
  }
  for (const LiteRtElementType type : result_types) {
    LiteRtTensorT& output_tensor = subgraph.EmplaceTensor();
    output_tensor.SetType(MakeRankedTensorType(type, {1, 4}));
    if (is_quantized) {
      output_tensor.SetQarams(MakePerTensorQuantization(0.05f, 128));
    }
    litert::internal::AttachOutput(&output_tensor, composite);
  }
}

void AddCompositeOpToSubgraph(LiteRtSubgraphT& subgraph,
                              absl::string_view composite_name,
                              size_t num_inputs, size_t num_outputs = 1) {
  const std::vector<LiteRtElementType> operand_types(num_inputs,
                                                     kLiteRtElementTypeFloat32);
  const std::vector<LiteRtElementType> result_types(num_outputs,
                                                    kLiteRtElementTypeFloat32);
  AddCompositeOpToSubgraph(subgraph, composite_name, operand_types,
                           result_types);
}

void AddTflOpToSubgraph(LiteRtSubgraphT& subgraph, LiteRtOpCode op_code) {
  LiteRtOpT& op = subgraph.EmplaceOp();
  op.SetOpCode(op_code);
}

TEST(TestCallGoogleTensorPlugin, PartitionMultipleSupportedCompositeOps) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  LiteRtModelT model;
  LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
  AddCompositeOpToSubgraph(subgraph, "odml.rms_norm", /*num_inputs=*/2);
  AddCompositeOpToSubgraph(subgraph, "odml.group_norm", /*num_inputs=*/3);

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, &subgraph, &selected_op_list));
  const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
      selected_op_list.Values();

  ASSERT_EQ(selected_ops.size(), 2);
  EXPECT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeShloComposite);
  EXPECT_EQ(selected_ops[1].first->OpCode(), kLiteRtOpCodeShloComposite);

  const char* first_op_name = nullptr;
  LITERT_ASSERT_OK(
      LiteRtGetSHLOCompositeOpName(selected_ops[0].first, &first_op_name));
  EXPECT_STREQ(first_op_name, "odml.rms_norm");

  const char* second_op_name = nullptr;
  LITERT_ASSERT_OK(
      LiteRtGetSHLOCompositeOpName(selected_ops[1].first, &second_op_name));
  EXPECT_STREQ(second_op_name, "odml.group_norm");
}

TEST(TestCallGoogleTensorPlugin, PartitionMixedMultipleCompositeOps) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  LiteRtModelT model;
  LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
  AddCompositeOpToSubgraph(subgraph, "odml.rms_norm", /*num_inputs=*/2);
  AddCompositeOpToSubgraph(subgraph, "odml.softmax", /*num_inputs=*/2);
  AddCompositeOpToSubgraph(subgraph, "odml.group_norm", /*num_inputs=*/3);

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, &subgraph, &selected_op_list));
  const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
      selected_op_list.Values();

  // Only the two supported composite ops should be selected.
  ASSERT_EQ(selected_ops.size(), 2);
  EXPECT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeShloComposite);
  EXPECT_EQ(selected_ops[1].first->OpCode(), kLiteRtOpCodeShloComposite);

  const char* first_op_name = nullptr;
  LITERT_ASSERT_OK(
      LiteRtGetSHLOCompositeOpName(selected_ops[0].first, &first_op_name));
  EXPECT_STREQ(first_op_name, "odml.rms_norm");

  const char* second_op_name = nullptr;
  LITERT_ASSERT_OK(
      LiteRtGetSHLOCompositeOpName(selected_ops[1].first, &second_op_name));
  EXPECT_STREQ(second_op_name, "odml.group_norm");
}

// copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
// TEST(TestCallGoogleTensorPlugin, PartitionCompositeOpsWithInputValidation) {
//   LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
//   LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
//   LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
//                               options.GetOptions<GoogleTensorOptions>());
//   google_tensor_options.SetExperimentalEnableInputValidator(true);
// 
//   LITERT_ASSERT_OK_AND_ASSIGN(
//       auto litert_opts,
//       internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));
// 
//   auto plugin_or = StaticallyLinkedPlugin::Create(
//       LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
//   ASSERT_TRUE(plugin_or.HasValue());
//   auto& plugin = *plugin_or;
// 
//   LiteRtModelT model;
//   LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
//   AddCompositeOpToSubgraph(subgraph, "odml.rms_norm", /*num_inputs=*/2);
//   AddCompositeOpToSubgraph(subgraph, "odml.softmax", /*num_inputs=*/2);
//   AddCompositeOpToSubgraph(subgraph, "odml.group_norm", /*num_inputs=*/3);
//   // A plain TFL op is added to observe that non-composite ops still go through
//   // op support checks while composite validation is enabled.
//   AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflAdd);
//   // `tfl.fake_quant` is listed in `kUnSupportedOps`, so it must never be
//   // selected regardless of which validation path runs.
//   AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflFakeQuant);
// 
//   LiteRtOpListT selected_op_list;
//   LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
//       plugin.Get(), /*soc_model=*/"Tensor_G5", &subgraph, &selected_op_list));
//   const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
//       selected_op_list.Values();
// 
//   // `odml.softmax` is unsupported, so the plugin falls back to static mapping
//   // and only the two supported composites plus the supported TFL op are
//   // selected.
//   ASSERT_EQ(selected_ops.size(), 3);
//   EXPECT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeShloComposite);
//   EXPECT_EQ(selected_ops[1].first->OpCode(), kLiteRtOpCodeShloComposite);
//   EXPECT_EQ(selected_ops[2].first->OpCode(), kLiteRtOpCodeTflAdd);
// 
//   const char* first_op_name = nullptr;
//   LITERT_ASSERT_OK(
//       LiteRtGetSHLOCompositeOpName(selected_ops[0].first, &first_op_name));
//   EXPECT_STREQ(first_op_name, "odml.rms_norm");
// 
//   const char* second_op_name = nullptr;
//   LITERT_ASSERT_OK(
//       LiteRtGetSHLOCompositeOpName(selected_ops[1].first, &second_op_name));
//   EXPECT_STREQ(second_op_name, "odml.group_norm");
// }
// 
// TEST(TestCallGoogleTensorPlugin, PartitionRejectsTwoOperandGroupNormComposite) {
//   for (const bool enable_input_validator : {false, true}) {
//     LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
//     LITERT_ASSERT_OK_AND_ASSIGN(Options options, Options::Create());
//     LITERT_ASSERT_OK_AND_ASSIGN(GoogleTensorOptions & google_tensor_options,
//                                 options.GetOptions<GoogleTensorOptions>());
//     google_tensor_options.SetExperimentalEnableInputValidator(
//         enable_input_validator);
// 
//     LITERT_ASSERT_OK_AND_ASSIGN(
//         auto litert_opts,
//         internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));
// 
//     auto plugin_or = StaticallyLinkedPlugin::Create(
//         LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
//     ASSERT_TRUE(plugin_or.HasValue());
//     auto& plugin = *plugin_or;
// 
//     LiteRtModelT model;
//     LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
//     AddCompositeOpToSubgraph(subgraph, "odml.group_norm", /*num_inputs=*/2,
//                              /*num_outputs=*/1);
// 
//     LiteRtOpListT selected_op_list;
//     LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
//         plugin.Get(), /*soc_model=*/"Tensor_G6", &subgraph, &selected_op_list));
//     EXPECT_TRUE(selected_op_list.Values().empty());
//   }
// }
// 
// TEST(TestCallGoogleTensorPlugin, PartitionCompositeOpsWithDataTypeValidation) {
//   LITERT_ASSERT_OK_AND_ASSIGN(Environment env, Environment::Create({}));
//   LITERT_ASSERT_OK_AND_ASSIGN(Options options, Options::Create());
//   LITERT_ASSERT_OK_AND_ASSIGN(GoogleTensorOptions & google_tensor_options,
//                               options.GetOptions<GoogleTensorOptions>());
//   google_tensor_options.SetExperimentalEnableInputValidator(true);
// 
//   LITERT_ASSERT_OK_AND_ASSIGN(
//       internal::LiteRtOptionsPtr litert_opts,
//       internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));
// 
//   LITERT_ASSERT_OK_AND_ASSIGN(
//       StaticallyLinkedPlugin plugin,
//       StaticallyLinkedPlugin::Create(LrtGetCompilerContext(), /*env=*/nullptr,
//                                      litert_opts.get()));
// 
//   LiteRtModelT model;
//   LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
//   // Op 0: `odml.rms_norm` with supported types [f32, f32] -> [f32]
//   AddCompositeOpToSubgraph(
//       subgraph, "odml.rms_norm",
//       {kLiteRtElementTypeFloat32, kLiteRtElementTypeFloat32},
//       {kLiteRtElementTypeFloat32});
//   // Op 1: `odml.group_norm` with supported types [f32, f32, f32] -> [f32]
//   AddCompositeOpToSubgraph(
//       subgraph, "odml.group_norm",
//       {kLiteRtElementTypeFloat32, kLiteRtElementTypeFloat32,
//        kLiteRtElementTypeFloat32},
//       {kLiteRtElementTypeFloat32});
//   // Op 2: `odml.group_norm` with unsupported types [i32, f32, f32] -> [i32]
//   AddCompositeOpToSubgraph(subgraph, "odml.group_norm",
//                            {kLiteRtElementTypeInt32, kLiteRtElementTypeFloat32,
//                             kLiteRtElementTypeFloat32},
//                            {kLiteRtElementTypeInt32});
//   // Op 3: `odml.rms_norm` with unquantized UInt8 (`ui8`) -> unsupported
//   AddCompositeOpToSubgraph(subgraph, "odml.rms_norm",
//                            {kLiteRtElementTypeUInt8, kLiteRtElementTypeUInt8},
//                            {kLiteRtElementTypeUInt8}, /*is_quantized=*/false);
//   // Op 4: `odml.rms_norm` with quantized UInt8 (`qui8`) -> supported
//   AddCompositeOpToSubgraph(subgraph, "odml.rms_norm",
//                            {kLiteRtElementTypeUInt8, kLiteRtElementTypeUInt8},
//                            {kLiteRtElementTypeUInt8}, /*is_quantized=*/true);
// 
//   LiteRtOpListT selected_op_list;
//   LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
//       plugin.Get(), /*soc_model=*/"Tensor_G5", &subgraph, &selected_op_list));
//   const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
//       selected_op_list.Values();
// 
//   // Ops 0, 1, and 4 have supported data type combinations.
//   ASSERT_EQ(selected_ops.size(), 3);
//   EXPECT_EQ(selected_ops[0].first, subgraph.Ops()[0]);
//   EXPECT_EQ(selected_ops[1].first, subgraph.Ops()[1]);
//   EXPECT_EQ(selected_ops[2].first, subgraph.Ops()[4]);
// }
// // `simple_reducemax_op.tflite` holds a single f32 `tfl.reduce_max`. That op is
// // absent from the static `kUnSupportedOps` list, but the input validator
// // rejects f32 reductions when float truncation is disabled. It therefore only
// // gets filtered out when the partitioner actually reaches the input validator.
// inline constexpr absl::string_view kFloatReduceMaxModel =
//     "simple_reducemax_op.tflite";
// 
// TEST(TestCallGoogleTensorPlugin,
//      PartitionFloatReduceMaxWithoutInputValidation) {
//   LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
//   LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
//   LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
//                               options.GetOptions<GoogleTensorOptions>());
//   google_tensor_options.SetExperimentalEnableInputValidator(false);
//   google_tensor_options.SetFloatTruncationType(
//       kLiteRtGoogleTensorFloatTruncationTypeNoTruncation);
// 
//   LITERT_ASSERT_OK_AND_ASSIGN(
//       auto litert_opts,
//       internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));
// 
//   auto plugin_or = StaticallyLinkedPlugin::Create(
//       LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
//   ASSERT_TRUE(plugin_or.HasValue());
//   auto& plugin = *plugin_or;
//   ExtendedModel model = testing::LoadTestFileModel(kFloatReduceMaxModel);
//   LITERT_ASSERT_OK_AND_ASSIGN(Subgraph subgraph, model.Subgraph(0));
// 
//   LiteRtOpListT selected_op_list;
//   LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
//       plugin.Get(), /*soc_model=*/"Tensor_G5", subgraph.Get(),
//       &selected_op_list));
//   const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
//       selected_op_list.Values();
// 
//   // Only the static op support check runs, and it accepts `tfl.reduce_max`
//   // regardless of its element type.
//   ASSERT_EQ(selected_ops.size(), 1);
//   EXPECT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeTflReduceMax);
// }
// 
// TEST(TestCallGoogleTensorPlugin, PartitionFloatReduceMaxWithInputValidation) {
//   LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
//   LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
//   LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
//                               options.GetOptions<GoogleTensorOptions>());
//   google_tensor_options.SetExperimentalEnableInputValidator(true);
//   // The input validator only rejects f32 reductions when the compiler is not
//   // allowed to truncate them to a narrower float type.
//   google_tensor_options.SetFloatTruncationType(
//       kLiteRtGoogleTensorFloatTruncationTypeNoTruncation);
// 
//   LITERT_ASSERT_OK_AND_ASSIGN(
//       auto litert_opts,
//       internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));
// 
//   auto plugin_or = StaticallyLinkedPlugin::Create(
//       LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
//   ASSERT_TRUE(plugin_or.HasValue());
//   auto& plugin = *plugin_or;
//   ExtendedModel model = testing::LoadTestFileModel(kFloatReduceMaxModel);
//   LITERT_ASSERT_OK_AND_ASSIGN(Subgraph subgraph, model.Subgraph(0));
// 
//   LiteRtOpListT selected_op_list;
//   // The input validator only runs for the chip revisions behind `Tensor_G5`
//   // and newer, so the soc model must be set explicitly.
//   ::testing::internal::CaptureStderr();
//   LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
//       plugin.Get(), /*soc_model=*/"Tensor_G5", subgraph.Get(),
//       &selected_op_list));
//   const std::string log_output = ::testing::internal::GetCapturedStderr();
//   const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
//       selected_op_list.Values();
// 
//   // The subgraph has no composite op, so dynamic validation runs and the input
//   // validator reports the f32 `tfl.reduce_max` as unsupported.
//   //
//   // clang-format off
//   // Expected log output:
//   // INFO: [...] Partitioning summary: 0 ops on NPU, 1 ops offloaded to CPU ...
//   // INFO: [...] CPU-offloaded operations:
//   //   Op Index | Op Code                | Reason
//   //   ---------+------------------------+--------------------------------------
//   //   0        | tfl.reduce_max         | [tfl.reduce_max] The compiler ...
//   // clang-format on
//   EXPECT_EQ(selected_ops.size(), 0);
//   EXPECT_THAT(
//       log_output,
//       AllOf(HasSubstr("0 ops on NPU, 1 ops offloaded to CPU"),
//             HasSubstr("CPU-offloaded operations:"), HasSubstr("tfl.reduce_max"),
//             HasSubstr("f32"), Not(HasSubstr("Delegating unsupported"))));
// }
// #endif  // !BUILD_FOR_3P
// copybara:uncomment_end

TEST(TestCallGoogleTensorPlugin, LogsStaticPartitioningDiagnostics) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
                              options.GetOptions<GoogleTensorOptions>());

  const std::string filter_file =
      absl::StrCat(TempDir(), "/test_static_diagnostics_filter.textproto");
  {
    std::ofstream out(filter_file);
    out << "filter_behavior: MATCHES_NOT_RUN_ON_TPU\n";
    out << "filters {\n";
    out << "  op_name_pattern: \"filtered_mul_out\"\n";
    out << "}\n";
  }
  google_tensor_options.SetOpFiltersProto(filter_file);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));

  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  LiteRtModelT model;
  LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
  // Op 0: supported TFL op
  AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflAdd);
  // Op 1: supported composite op
  AddCompositeOpToSubgraph(subgraph, "odml.rms_norm", /*num_inputs=*/2);
  // Op 2: unsupported composite op
  AddCompositeOpToSubgraph(subgraph, "odml.softmax", /*num_inputs=*/2);
  // Op 3: unsupported TFL op (in kUnSupportedOps)
  AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflFakeQuant);
  // Op 4: supported TFL op excluded by user-provided op_filters_proto
  LiteRtTensorT& filtered_tensor = subgraph.EmplaceTensor();
  filtered_tensor.SetName("filtered_mul_out");
  LiteRtOpT& filtered_mul = subgraph.EmplaceOp();
  filtered_mul.SetOpCode(kLiteRtOpCodeTflMul);
  litert::internal::AttachOutput(&filtered_tensor, filtered_mul);

  LiteRtOpListT selected_op_list;
  ::testing::internal::CaptureStderr();
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, &subgraph, &selected_op_list));
  const std::string log_output = ::testing::internal::GetCapturedStderr();
  const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
      selected_op_list.Values();

  // clang-format off
  // Expected log output:
  // INFO: [...] Partitioning summary: 2 ops on NPU, 3 ops offloaded to CPU ...
  // INFO: [...] CPU-offloaded operations:
  //   Op Index | Op Code                | Reason
  //   ---------+------------------------+--------------------------------------
  //   2        | shlo.composite         | Composite operation is not supported.
  //   3        | tfl.fake_quant         | Op is not supported on the ...
  //   4        | tfl.mul                | Excluded by user-provided op ...
  // clang-format on
  ASSERT_EQ(selected_ops.size(), 2);
  EXPECT_THAT(log_output,
              AllOf(HasSubstr("2 ops on NPU, 3 ops offloaded to CPU"),
                    HasSubstr("CPU-offloaded operations:"),
                    HasSubstr("shlo.composite"),
                    HasSubstr("Composite operation is not supported"),
                    HasSubstr("tfl.fake_quant"),
                    HasSubstr("not supported on the Google Tensor NPU"),
                    HasSubstr("tfl.mul"),
                    HasSubstr("Excluded by user-provided op filter"),
                    HasSubstr(filter_file)));

  // Add 3 more unsupported ops (6 total offloaded > default limit of 5) to
  // verify the truncation summary line.
  AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflWhere);
  AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflUnique);
  AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflShape);

  LiteRtOpListT truncated_selected_op_list;
  ::testing::internal::CaptureStderr();
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), /*soc_model=*/nullptr, &subgraph,
      &truncated_selected_op_list));
  const std::string truncated_log_output =
      ::testing::internal::GetCapturedStderr();
  EXPECT_THAT(truncated_log_output,
              AllOf(HasSubstr("6 ops offloaded to CPU"),
                    HasSubstr("1 additional"),
                    HasSubstr("LITERT_MAX_LOGGED_OFFLOAD_REASONS")));
}

// copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
// TEST(TestCallGoogleTensorPlugin,
//      PartitionUnsupportedDeviceSkipsInputValidation) {
//   LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
//   LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
//   LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
//                               options.GetOptions<GoogleTensorOptions>());
//   google_tensor_options.SetExperimentalEnableInputValidator(true);
// 
//   LITERT_ASSERT_OK_AND_ASSIGN(
//       auto litert_opts,
//       internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));
// 
//   auto plugin_or = StaticallyLinkedPlugin::Create(
//       LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
//   ASSERT_TRUE(plugin_or.HasValue());
//   auto& plugin = *plugin_or;
// 
//   LiteRtModelT model;
//   LiteRtSubgraphT& subgraph = model.EmplaceSubgraph();
//   AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflAdd);
//   AddTflOpToSubgraph(subgraph, kLiteRtOpCodeTflFakeQuant);
// 
//   LiteRtOpListT selected_op_list;
//   // `Tensor_G3` is not supported by the input validator, so the plugin must
//   // skip dynamic validation and fall back to static op support checks.
//   LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
//       plugin.Get(), /*soc_model=*/"Tensor_G3", &subgraph, &selected_op_list));
//   const std::vector<LiteRtOpWithPartitionIndex> selected_ops =
//       selected_op_list.Values();
// 
//   ASSERT_EQ(selected_ops.size(), 1);
//   EXPECT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeTflAdd);
// }
// #endif  // !BUILD_FOR_3P
// copybara:uncomment_end

TEST(TestCallGoogleTensorPlugin, CompileWithExtraOptions) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
                              options.GetOptions<GoogleTensorOptions>());

  google_tensor_options.SetExtraOptions("prefix: \"/tmp/\"");
  EXPECT_EQ(google_tensor_options.GetExtraOptions(), "prefix: \"/tmp/\"");

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));

  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  ExtendedModel model = testing::LoadTestFileModel("mul_simple.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "Tensor_G5", model.Get(), &compiled));
  absl::Cleanup compiled_cleanup = [&plugin, &compiled] {
    plugin.Api()->destroy_compiled_result(compiled);
  };
}

// copybara:uncomment_begin(google-only)
// #ifndef BUILD_FOR_3P
// TEST(TestCallGoogleTensorPlugin, PartitionWithInputValidator) {
//   LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
//   LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
//   LITERT_ASSERT_OK_AND_ASSIGN(auto& google_tensor_options,
//                               options.GetGoogleTensorOptions());
// 
//   google_tensor_options.SetExperimentalEnableInputValidator(true);
// 
//   LITERT_ASSERT_OK_AND_ASSIGN(
//       auto litert_opts,
//       internal::LiteRtOptionsPtrBuilder::Build(options, env.GetHolder()));
// 
//   auto plugin_or = StaticallyLinkedPlugin::Create(
//       LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
//   ASSERT_TRUE(plugin_or.HasValue());
//   auto& plugin = *plugin_or;
//   auto model = testing::LoadTestFileModel("simple_multi_op.tflite");
//   LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));
// 
//   LiteRtOpListT selected_op_list;
//   LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
//       plugin.Get(), /*soc_model=*/"Tensor_G5", subgraph.Get(),
//       &selected_op_list));
//   const auto selected_ops = selected_op_list.Values();
// 
//   // Verify compilation path with validator enabled succeeds.
//   // Add and Mul should be supported by default.
//   EXPECT_GT(selected_ops.size(), 0);
// }
// #endif  // !BUILD_FOR_3P
// copybara:uncomment_end

}  // namespace
}  // namespace litert
