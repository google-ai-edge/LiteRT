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
//
// Copyright (c) Qualcomm Innovation Center, Inc. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <filesystem>
#include <string>
#include <system_error>

#include <gtest/gtest.h>
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/core/environment_options.h"
#include "litert/core/model/model.h"
#include "litert/test/load_test_model.h"
#include "litert/test/matchers.h"
#include "litert/test/test_models.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/cc/litert_compiler_plugin.h"
#include "litert/vendors/qualcomm/core/schema/soc_table.h"

namespace litert {
namespace {

using ::testing::Values;

// clang-format off
// TODO: Add support and uncomment these models.
const auto kSupportedOps =
                  Values(
                    "fully_connected_3d.tflite",
                    "rms_norm.tflite",
                    "rms_norm_composite.tflite",
                    "simple_abs_op.tflite",
                    "simple_add_fused_relu_n1_1_op.tflite",
                    "simple_add_op.tflite",
                    "simple_arg_max_op.tflite",
                    "simple_arg_min_op.tflite",
                    "simple_average_poll_2d.tflite",
                    "simple_average_pool_2d_fused_relu.tflite",
                    "simple_batch_matmul_op.tflite",
                    "simple_broadcast_to_op_boolean.tflite",
                    "simple_broadcast_to_op_fp32.tflite",
                    "simple_cast_op.tflite",
                    "simple_ceil_op.tflite",
                    "simple_concatenation_fused_relu6_op.tflite",
                    "simple_concatenation_op.tflite",
                    "simple_conv_2d_fused_relu_op.tflite",
                    "simple_conv_2d_op.tflite",
                    "simple_conv_3d_op.tflite",
                    "simple_cos_op.tflite",
                    "simple_cumsum.tflite",
                    "simple_depth_to_space_op.tflite",
                    "simple_depthwise_conv_2d_fused_relu.tflite",
                    "simple_depthwise_conv_2d_op.tflite",
                    "simple_div_fused_tanh.tflite",
                    "simple_div_op.tflite",
                    "simple_dynamic_update_slice_op.tflite",
                    "simple_elu_op.tflite",
                    "simple_embedding_lookup_op.tflite",
                    "simple_equal_op.tflite",
                    "simple_exp_op.tflite",
                    "simple_expand_dims_op.tflite",
                    "simple_floor_op.tflite",
                    "simple_floor_div.tflite",
                    "simple_floor_mod.tflite",
                    "simple_fully_connected_fused_relu6_op.tflite",
                    "simple_fully_connected_op.tflite",
                    "simple_gather_nd.tflite",
                    "simple_gather_op.tflite",
                    "simple_gelu_op.tflite",
                    "simple_greater_op.tflite",
                    "simple_hard_swish_op.tflite",
                    "simple_leaky_relu_op.tflite",
                    "simple_less_op.tflite",
                    "simple_log_op.tflite",
                    "simple_logical_and_op.tflite",
                    "simple_logical_or_op.tflite",
                    "simple_logistic.tflite",
                    "simple_log_softmax_op.tflite",
                    "simple_max_pool_2d.tflite",
                    "simple_max_pool_2d_fused_relu.tflite",
                    "simple_mean_op.tflite",
                    "simple_mirror_pad_reflect_op.tflite",
                    "simple_mirror_pad_symmetric_op.tflite",
                    "simple_mul_fused_relu.tflite",
                    "simple_mul_op.tflite",
                    "simple_neg_op.tflite",
                    "simple_not_equal.tflite",
                    "simple_pack_op.tflite",
                    "simple_pad.tflite",
                    "simple_pad_v2.tflite",
                    "simple_pow_op.tflite",
                    "simple_reducemax_op.tflite",
                    "simple_reducemin_op.tflite",
                    "simple_reduceall_op.tflite",
                    "simple_reduceany_op.tflite",
                    "simple_relu_op.tflite",
                    "simple_relu1_op.tflite",
                    "simple_relu6_op.tflite",
                    "simple_relu0to1_op.tflite",
                    "simple_reshape_op.tflite",
                    "simple_resize_bilinear_op.tflite",
                    "simple_resize_nearest_neighbor_op.tflite",
                    "simple_reverse_op.tflite",
                    "simple_round_op.tflite",
                    "simple_rsqrt_op.tflite",
                    "simple_select_op.tflite",
                    "simple_select_v2_op.tflite",
                    "simple_sign_op.tflite",
                    "simple_sin_op.tflite",
                    "simple_slice_op.tflite",
                    "simple_softmax_op.tflite",
                    "simple_scatter_nd_op.tflite",
                    "simple_space_to_depth_op.tflite",
                    "simple_split_op.tflite",
                    "simple_strided_slice_op.tflite",
                    "simple_sqrt_op.tflite",
                    "simple_sub_fused_relu_N1_1_op.tflite",
                    "simple_sub_op.tflite",
                    "simple_sum_op.tflite",
                    "simple_tanh_op.tflite",
                    "simple_tile_op.tflite",
                    "simple_topk_op.tflite",
                    "simple_transpose_conv_fused_tanh.tflite",
                    "simple_transpose_conv_op.tflite",
                    "simple_transpose_conv3d.tflite",
                    "simple_transpose_op.tflite",
                    "simple_unpack_op.tflite",
                    "simple_prelu_op.tflite",
                    "simple_l2_norm.tflite",
                    "l2_norm_composite.tflite",
                    "simple_group_norm_op.tflite",
                    "group_norm_2_groups_op.tflite",
                    kFeedForwardModel,
                    kKeyEinsumModel,
                    kQueryEinsumModel,
                    kValueEinsumModel,
                    kAttnVecEinsumModel,
                    kROPEModel,
                    kLookUpROPEModel,
                    kRMSNormModel,
                    kSDPAModel,
                    kAttentionModel,
                    kTransformerBlockModel,
                    kQSimpleMul16x16Model,
                    kQMulAdd16x16Model,
                    kQQueryEinsum16x8Model,
                    kQKeyEinsum16x8Model,
                    kQVauleEinsum16x8Model,
                    kQAttnVecEinsum16x8Model
                    );

const auto kSupportedSocModels = Values(
    "SA8295",
    "SA8255",
    "SM8350",
    "SC8380XP",
    "SXR2330P",
    "QCS8300",
    "QCS8275",
    "QCS9100",
    "QCS9075",
    "SM8450",
    "SM8475",
    "SM8550",
    "SM8650",
    "SM8750",
    "SM8850",
    "SW6100",
    "QCM8550",
    "QCS6690",
    "SM8950",
    "SM8975",
    "SA8387",
    "SA8787",
    "Q-8750",
    "CQ8845",
    "IQ-X7",
    "IQ-X5",
    "Q-7790",
    "CQ8850NS"
);
// clang-format on
#if defined(__x86_64__) || defined(_M_X64)
const char* kSoCModel = "SM8750";
#else
const char* kSoCModel = nullptr;
#endif

TEST(TestQnnPlugin, GetConfigInfo) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  EXPECT_STREQ(plugin.Api()->get_compiler_plugin_soc_manufacturer(),
               "Qualcomm");

  LiteRtParamIndex num_supported_soc_models;
  LITERT_ASSERT_OK(plugin.Api()->get_num_compiler_plugin_supported_models(
      plugin.Get(), &num_supported_soc_models));
  ASSERT_EQ(num_supported_soc_models, ::qnn::kSocInfos.size());

  const char* config_id;
  LITERT_ASSERT_OK(plugin.Api()->get_compiler_plugin_supported_soc_model(
      plugin.Get(), ::qnn::kSocInfos.size() - 1, &config_id));
  EXPECT_STREQ(config_id, ::qnn::kSocInfos.back().soc_name.data());
}

TEST(TestQnnPlugin, CreateWithNullContextFails) {
  const LiteRtCompilerPluginInterface_V1* api = nullptr;
  LiteRtApiVersion runtime_version = {1, 0, 0};
  LITERT_ASSERT_OK(LiteRtCompilerPluginQueryInterface(
      kLiteRtCompilerPluginInterfaceBasic, runtime_version,
      reinterpret_cast<LiteRtInterface*>(&api)));
  EXPECT_TRUE(LITERT_ABI_IS_COMPATIBLE(api, 1, 0));
  LiteRtCompilerPlugin plugin;
  EXPECT_EQ(kLiteRtStatusErrorInvalidArgument,
            api->create_compiler_plugin(nullptr, &plugin, nullptr, nullptr));
}

TEST(TestQnnPlugin, GetSDKVersion) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  const char* sdk_version = nullptr;
  LITERT_ASSERT_OK(plugin.Api()->get_compiler_plugin_sdk_version(plugin.Get(),
                                                                 &sdk_version));
  ASSERT_NE(sdk_version, nullptr);
  EXPECT_FALSE(absl::string_view(sdk_version).empty());
  LITERT_LOG(LITERT_INFO, "QNN SDK Version: %s", sdk_version);
}

TEST(TestQnnPlugin, CompileAfterGetSDKVersion) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  const char* sdk_version = nullptr;
  LITERT_ASSERT_OK(plugin.Api()->get_compiler_plugin_sdk_version(plugin.Get(),
                                                                 &sdk_version));
  ASSERT_NE(sdk_version, nullptr);

  auto model = testing::LoadTestFileModel("one_mul.tflite");
  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, PartitionMulOps) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("one_mul.tflite");

  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));

  LiteRtOpListT selected_op_list;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), kSoCModel, subgraph.Get(), &selected_op_list));
  const auto selected_ops = selected_op_list.Values();

  ASSERT_EQ(selected_ops.size(), 1);
  EXPECT_EQ(selected_ops[0].first->OpCode(), kLiteRtOpCodeTflMul);
}

TEST(TestQnnPlugin, CompileMulSubgraph) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("one_mul.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  const void* byte_code;
  size_t byte_code_size;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, /*byte_code_idx=*/0, &byte_code, &byte_code_size));

  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);
  ASSERT_FALSE(byte_code_string.empty());

  const void* op_data;
  size_t op_data_size;
  LiteRtParamIndex byte_code_idx;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
      compiled, /*call_idx=*/0, &op_data, &op_data_size, &byte_code_idx));

  absl::string_view op_data_string(reinterpret_cast<const char*>(op_data),
                                   op_data_size);
  ASSERT_EQ("qnn_partition_0", op_data_string);

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, CompileMulSubgraphWithOptions) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);

  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetLogLevel(qualcomm::QualcommOptions::LogLevel::kError);
  qnn_opts->SetEnableWeightSharing(false);

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("one_mul.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  const void* byte_code;
  size_t byte_code_size;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, /*byte_code_idx=*/0, &byte_code, &byte_code_size));

  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);
  ASSERT_FALSE(byte_code_string.empty());

  const void* op_data;
  size_t op_data_size;
  LiteRtParamIndex byte_code_idx;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
      compiled, /*call_idx=*/0, &op_data, &op_data_size, &byte_code_idx));

  absl::string_view op_data_string(reinterpret_cast<const char*>(op_data),
                                   op_data_size);
  ASSERT_EQ("qnn_partition_0", op_data_string);

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, CompileMulSubgraphWithLibraryDir) {
  LiteRtEnvironmentOptionsT env_options;
  LiteRtEnvOption compiler_plugin_option;
  compiler_plugin_option.tag = kLiteRtEnvOptionTagCompilerPluginLibraryDir;
  compiler_plugin_option.value.type = kLiteRtAnyTypeString;
  compiler_plugin_option.value.str_value = "/tmp/bogus_qnn_path";
  env_options.SetOption(compiler_plugin_option);

  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext(),
                                                  /*env=*/&env_options,
                                                  /*options=*/nullptr);
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("one_mul.tflite");

  LiteRtCompiledResult compiled;
  LITERT_EXPECT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));
}

TEST(TestQnnPlugin, ShareContextBinary) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("cst_multi_subgraph.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));
  LiteRtParamIndex num_byte_code;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_num_byte_code(
      compiled, &num_byte_code));
  ASSERT_EQ(num_byte_code, 2);

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, NotShareContextBinary) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("multi_subgraph.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));
  LiteRtParamIndex num_byte_code;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_num_byte_code(
      compiled, &num_byte_code));
  ASSERT_EQ(num_byte_code, 3);

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, Compatibility) {
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      kApiVersion, plugin.Get(), nullptr, nullptr, nullptr));

  // Check SoC model.
  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      kApiVersion, plugin.Get(), nullptr, nullptr, "SM8750"));
  // Numeric targets remain valid for non-LPAI backends.
  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      kApiVersion, plugin.Get(), nullptr, nullptr, "87"));
  LITERT_EXPECT_ERROR(plugin.Api()->check_compiler_compatibility(
      kApiVersion, plugin.Get(), nullptr, nullptr, "unsupported_soc"));

  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      {kApiVersion.major, kApiVersion.minor, kApiVersion.patch - 1},
      plugin.Get(), nullptr, nullptr, nullptr));
  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      {kApiVersion.major, kApiVersion.minor - 1, kApiVersion.patch},
      plugin.Get(), nullptr, nullptr, nullptr));
  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      {kApiVersion.major - 1, kApiVersion.minor, kApiVersion.patch},
      plugin.Get(), nullptr, nullptr, nullptr));

  LITERT_EXPECT_ERROR(plugin.Api()->check_compiler_compatibility(
      {kApiVersion.major, kApiVersion.minor, kApiVersion.patch + 1},
      plugin.Get(), nullptr, nullptr, nullptr));
  LITERT_EXPECT_ERROR(plugin.Api()->check_compiler_compatibility(
      {kApiVersion.major, kApiVersion.minor + 1, kApiVersion.patch},
      plugin.Get(), nullptr, nullptr, nullptr));
  LITERT_EXPECT_ERROR(plugin.Api()->check_compiler_compatibility(
      {kApiVersion.major + 1, kApiVersion.minor, kApiVersion.patch},
      plugin.Get(), nullptr, nullptr, nullptr));
}

TEST(TestQnnPlugin, LpaiCompatibilityResolvesHardwareVersionTarget) {
  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  auto opts = Options::Create();
  ASSERT_TRUE(opts);

  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetBackend(qualcomm::QualcommOptions::Backend::kLpai);

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      kApiVersion, plugin.Get(), nullptr, nullptr, "v5"));
  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      kApiVersion, plugin.Get(), nullptr, nullptr, "v6"));
  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      kApiVersion, plugin.Get(), nullptr, nullptr, "v7"));

  LITERT_EXPECT_OK(plugin.Api()->check_compiler_compatibility(
      kApiVersion, plugin.Get(), nullptr, nullptr, "SM8850"));

  EXPECT_EQ(kLiteRtStatusErrorInvalidArgument,
            plugin.Api()->check_compiler_compatibility(
                kApiVersion, plugin.Get(), nullptr, nullptr, nullptr));
  EXPECT_EQ(kLiteRtStatusErrorInvalidArgument,
            plugin.Api()->check_compiler_compatibility(
                kApiVersion, plugin.Get(), nullptr, nullptr, "SM8250"));
  EXPECT_EQ(kLiteRtStatusErrorInvalidArgument,
            plugin.Api()->check_compiler_compatibility(
                kApiVersion, plugin.Get(), nullptr, nullptr, "21"));
  EXPECT_EQ(kLiteRtStatusErrorInvalidArgument,
            plugin.Api()->check_compiler_compatibility(
                kApiVersion, plugin.Get(), nullptr, nullptr, "87"));
  EXPECT_EQ(kLiteRtStatusErrorInvalidArgument,
            plugin.Api()->check_compiler_compatibility(
                kApiVersion, plugin.Get(), nullptr, nullptr, "v8x"));
}

class QnnPlyginSupportedSocCompilationTest
    : public ::testing::TestWithParam<std::string> {};

TEST_P(QnnPlyginSupportedSocCompilationTest, CompileMulSubgraph) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("one_mul.tflite");
  auto soc_model = GetParam();
#if defined(__x86_64__) || defined(_M_X64)
#else
  GTEST_SKIP() << "On-device tests are not supported";
#endif

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), soc_model.c_str(), model.Get(), &compiled));

  const void* byte_code;
  size_t byte_code_size;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, /*byte_code_idx=*/0, &byte_code, &byte_code_size));

  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);
  ASSERT_FALSE(byte_code_string.empty());

  const void* op_data;
  size_t op_data_size;
  LiteRtParamIndex byte_code_idx;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
      compiled, /*call_idx=*/0, &op_data, &op_data_size, &byte_code_idx));

  absl::string_view op_data_string(reinterpret_cast<const char*>(op_data),
                                   op_data_size);
  ASSERT_EQ("qnn_partition_0", op_data_string);

  plugin.Api()->destroy_compiled_result(compiled);
}

INSTANTIATE_TEST_SUITE_P(SupportedOpsTest, QnnPlyginSupportedSocCompilationTest,
                         kSupportedSocModels);

class QnnPluginOpValidationTest : public ::testing::TestWithParam<std::string> {
};

TEST_P(QnnPluginOpValidationTest, SupportedOpsTest) {
  LITERT_LOG(LITERT_INFO, "Validating TFLite model: %s", GetParam().c_str());
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel(GetParam());

  const auto subgraph = model.MainSubgraph();
  LiteRtSubgraph litert_subgraph = subgraph->Get();

  LiteRtOpListT selected_ops;

  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_partition(
      plugin.Get(), kSoCModel, litert_subgraph, &selected_ops));

  EXPECT_EQ(selected_ops.Values().size(), litert_subgraph->Ops().size());
}

INSTANTIATE_TEST_SUITE_P(SupportedOpsTest, QnnPluginOpValidationTest,
                         kSupportedOps);

class QnnPluginOpCompatibilityTest
    : public ::testing::TestWithParam<std::string> {};

TEST_P(QnnPluginOpCompatibilityTest, SupportedOpsTest) {
  LITERT_LOG(LITERT_INFO, "Testing TFLite model: %s", GetParam().c_str());
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel(GetParam());

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  const void* byte_code;
  size_t byte_code_size;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_byte_code(
      compiled, /*byte_code_idx=*/0, &byte_code, &byte_code_size));

  absl::string_view byte_code_string(reinterpret_cast<const char*>(byte_code),
                                     byte_code_size);
  ASSERT_FALSE(byte_code_string.empty());

  const void* op_data;
  size_t op_data_size;
  LiteRtParamIndex byte_code_idx;

  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
      compiled, /*call_idx=*/0, &op_data, &op_data_size, &byte_code_idx));

  absl::string_view op_data_string(reinterpret_cast<const char*>(op_data),
                                   op_data_size);
  ASSERT_EQ("qnn_partition_0", op_data_string);

  plugin.Api()->destroy_compiled_result(compiled);
}

INSTANTIATE_TEST_SUITE_P(SupportedOpsTest, QnnPluginOpCompatibilityTest,
                         kSupportedOps);

TEST(TestQnnPlugin, CompileMultiSubgraphJustInTime) {
  auto model = litert::testing::LoadTestFileModel("rms_norm_composite.tflite");

  auto opts = Options::Create();
  ASSERT_TRUE(opts);

  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetEnableJustInTime(true);

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  LiteRtParamIndex num_byte_code;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_num_byte_code(
      compiled, &num_byte_code));
  EXPECT_EQ(num_byte_code, 2);

  LiteRtJitExecutable handle_0 = nullptr;
  LITERT_ASSERT_OK(
      plugin.Api()->get_compiled_result_handle(compiled, 0, &handle_0));
  EXPECT_NE(handle_0, nullptr);

  LiteRtJitExecutable handle_1 = nullptr;
  LITERT_ASSERT_OK(
      plugin.Api()->get_compiled_result_handle(compiled, 1, &handle_1));
  EXPECT_NE(handle_1, nullptr);

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, CompileWithSchematicDir) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);

  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);

  std::filesystem::path temp_dir =
      std::filesystem::temp_directory_path() / "litert_qnn_test_schematic";
  std::filesystem::create_directories(temp_dir);

  qnn_opts->SetSchematicDir(temp_dir.string());

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("one_mul.tflite");

  struct TestCwdGuard {
    std::filesystem::path original_cwd;
    explicit TestCwdGuard(const std::filesystem::path& new_dir) {
      std::error_code ec;
      original_cwd = std::filesystem::current_path(ec);
      if (!ec) {
        std::filesystem::current_path(new_dir, ec);
      }
    }
    ~TestCwdGuard() {
      std::error_code ec;
      std::filesystem::current_path(original_cwd, ec);
    }
  } cwd_guard(temp_dir);

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  std::filesystem::path expected_schematic =
      temp_dir / "qnn_partition_0_schematic.bin";
  EXPECT_TRUE(std::filesystem::exists(expected_schematic));

  std::filesystem::remove_all(temp_dir);
  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, CompileWithDlcDir) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);

  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);

  // Create a temporary directory for the emitted DLC.
  std::filesystem::path temp_dir =
      std::filesystem::temp_directory_path() / "litert_qnn_test_dlc";
  std::filesystem::create_directories(temp_dir);

  qnn_opts->SetDlcDir(temp_dir.string());

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("one_mul.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  std::filesystem::path expected_dlc = temp_dir / "qnn_partition_0.dlc";
  EXPECT_TRUE(std::filesystem::exists(expected_dlc));

  // Clean up
  std::filesystem::remove_all(temp_dir);
  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, TransformationsDefaultRegistration) {
  auto plugin_or = StaticallyLinkedPlugin::Create(LrtGetCompilerContext());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  LiteRtTransformation* transformations = nullptr;
  LiteRtParamIndex num_transformations = 0;
  LITERT_ASSERT_OK(plugin.Api()->register_all_transformations(
      plugin.Get(), &transformations, &num_transformations));
  EXPECT_EQ(num_transformations, 0);
}

TEST(TestQnnPlugin, TransformationsEnableAll) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);
  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetGraphTransform("experimental_all");

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  LiteRtTransformation* transformations = nullptr;
  LiteRtParamIndex num_transformations = 0;
  LITERT_ASSERT_OK(plugin.Api()->register_all_transformations(
      plugin.Get(), &transformations, &num_transformations));
  EXPECT_EQ(num_transformations, 9);
}

TEST(TestQnnPlugin, TransformationsEnableLegalizeTransforms) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);
  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetGraphTransform("experimental_legalize");

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  LiteRtTransformation* transformations = nullptr;
  LiteRtParamIndex num_transformations = 0;
  LITERT_ASSERT_OK(plugin.Api()->register_all_transformations(
      plugin.Get(), &transformations, &num_transformations));
  // Only LegalizeInt32Sign and LegalizeInt32ReduceMax should be registered.
  EXPECT_EQ(num_transformations, 2);
}

TEST(TestQnnPlugin, TransformationsEnableModelTransforms) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);
  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetGraphTransform("experimental_model");

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  LiteRtTransformation* transformations = nullptr;
  LiteRtParamIndex num_transformations = 0;
  LITERT_ASSERT_OK(plugin.Api()->register_all_transformations(
      plugin.Get(), &transformations, &num_transformations));
  // EntryEmbedding, EntryEmbeddingTrigFold, MLPInt8Quant, AttentionChunk,
  // RopeTransformation, OrphanCleanup should be registered.
  EXPECT_EQ(num_transformations, 6);
}

TEST(TestQnnPlugin, TransformationsEnableGqa) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);
  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetGraphTransform("gqa");

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  LiteRtTransformation* transformations = nullptr;
  LiteRtParamIndex num_transformations = 0;
  LITERT_ASSERT_OK(plugin.Api()->register_all_transformations(
      plugin.Get(), &transformations, &num_transformations));
  ASSERT_EQ(num_transformations, 2);
  EXPECT_STREQ(transformations[0].name, "GqaTransformation");
  EXPECT_STREQ(transformations[1].name, "OrphanCleanupTransformation");
}

TEST(TestQnnPlugin, TransformationsSelectiveEnableAndDisable) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);
  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetGraphTransform(
      "experimental_all,-rope,-mlp_quant,-attention_chunk");

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;

  LiteRtTransformation* transformations = nullptr;
  LiteRtParamIndex num_transformations = 0;
  LITERT_ASSERT_OK(plugin.Api()->register_all_transformations(
      plugin.Get(), &transformations, &num_transformations));
  // Gqa, Sign, ReduceMax, EntryEmbedding, EntryEmbeddingTrigFold,
  // OrphanCleanup should be registered (6 total).
  EXPECT_EQ(num_transformations, 6);
}

TEST(TestQnnPlugin, CompileWithGraphNameBaseSinglePartition) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);
  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetGraphNameBase("my_model");

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("one_mul.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  const void* op_data;
  size_t op_data_size;
  LiteRtParamIndex byte_code_idx;
  LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
      compiled, /*call_idx=*/0, &op_data, &op_data_size, &byte_code_idx));
  ASSERT_EQ("my_model",
            absl::string_view(reinterpret_cast<const char*>(op_data),
                              op_data_size));

  plugin.Api()->destroy_compiled_result(compiled);
}

TEST(TestQnnPlugin, CompileWithGraphNameBaseMultiPartition) {
  auto opts = Options::Create();
  ASSERT_TRUE(opts);
  auto qnn_opts = opts->GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qnn_opts);
  qnn_opts->SetGraphNameBase("my_model");

  LITERT_ASSERT_OK_AND_ASSIGN(auto env, Environment::Create({}));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto litert_opts,
      internal::LiteRtOptionsPtrBuilder::Build(*opts, env.GetHolder()));
  auto plugin_or = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), /*env=*/nullptr, litert_opts.get());
  ASSERT_TRUE(plugin_or.HasValue());
  auto& plugin = *plugin_or;
  auto model = testing::LoadTestFileModel("multi_subgraph.tflite");

  LiteRtCompiledResult compiled;
  LITERT_ASSERT_OK(plugin.Api()->compiler_plugin_compile(
      plugin.Get(), "SM8650", model.Get(), &compiled));

  LiteRtParamIndex num_calls;
  LITERT_ASSERT_OK(
      plugin.Api()->get_num_compiled_result_calls(compiled, &num_calls));
  ASSERT_GT(num_calls, 1);

  for (LiteRtParamIndex i = 0; i < num_calls; ++i) {
    const void* op_data;
    size_t op_data_size;
    LiteRtParamIndex byte_code_idx;
    LITERT_ASSERT_OK(plugin.Api()->get_compiled_result_call_info(
        compiled, i, &op_data, &op_data_size, &byte_code_idx));
    ASSERT_EQ(absl::StrFormat("my_model_%d", i),
              absl::string_view(reinterpret_cast<const char*>(op_data),
                                op_data_size));
  }

  plugin.Api()->destroy_compiled_result(compiled);
}

}  // namespace
}  // namespace litert
