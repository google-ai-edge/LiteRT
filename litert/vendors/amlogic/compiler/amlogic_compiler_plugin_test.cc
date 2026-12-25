// Copyright 2026 Amlogic, Inc.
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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "aml_npu/compiler_core/compiler_core_context.h"  // from @aml_npu_nn_runtime
#include "litert/c/internal/litert_abi_header.h"
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/core/model/model.h"
#include "litert/test/load_test_model.h"
#include "litert/vendors/amlogic/compiler/node_binary_info.h"
#include "litert/vendors/amlogic/core/aml_compiler_core_loader.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"

namespace {

const LiteRtCompilerPluginInterface_V1* PluginApi() {
  LiteRtInterface raw = nullptr;
  const LiteRtApiVersion runtime_version = {1, 0, 0};
  EXPECT_EQ(LiteRtCompilerPluginQueryInterface(
                kLiteRtCompilerPluginInterfaceBasic, runtime_version, &raw),
            kLiteRtStatusOk);
  return reinterpret_cast<const LiteRtCompilerPluginInterface_V1*>(raw);
}

TEST(AmlogicCompilerPluginTest, QueryInterfaceAndManufacturer) {
  const LiteRtCompilerPluginInterface_V1* api = PluginApi();
  ASSERT_NE(api, nullptr);
  EXPECT_TRUE(LITERT_ABI_IS_COMPATIBLE(api, 1, 0));
  EXPECT_STREQ(api->get_compiler_plugin_soc_manufacturer(), "amlogic");
}

TEST(AmlogicCompilerPluginTest, SocModels) {
  const LiteRtCompilerPluginInterface_V1* api = PluginApi();
  ASSERT_NE(api, nullptr);

  LiteRtCompilerPlugin plugin = nullptr;
  ASSERT_EQ(api->create_compiler_plugin(nullptr, &plugin, nullptr, nullptr),
            kLiteRtStatusOk);
  ASSERT_NE(plugin, nullptr);

  LiteRtParamIndex num_models = 0;
  EXPECT_EQ(api->get_num_compiler_plugin_supported_models(nullptr, &num_models),
            kLiteRtStatusErrorInvalidArgument);
  ASSERT_EQ(api->get_num_compiler_plugin_supported_models(plugin, &num_models),
            kLiteRtStatusOk);
  EXPECT_EQ(num_models, 9);

  const char* soc_model = nullptr;
  ASSERT_EQ(api->get_compiler_plugin_supported_soc_model(plugin, 0, &soc_model),
            kLiteRtStatusOk);
  EXPECT_STREQ(soc_model, "A311D2");
  EXPECT_EQ(api->get_compiler_plugin_supported_soc_model(plugin, num_models,
                                                         &soc_model),
            kLiteRtStatusErrorInvalidArgument);

  const char* sdk_version = nullptr;
  // Non-sticky probe: a missing SDK must not block the compile test later
  // in this process. When the library loads, the version must be the real
  // compiler-core string.
  if (aml_compiler_core::Funcs(/*allow_dlopen=*/true,
                               /*sticky_failure=*/false) == nullptr) {
    EXPECT_EQ(api->get_compiler_plugin_sdk_version(plugin, &sdk_version),
              kLiteRtStatusErrorRuntimeFailure);
  } else {
    ASSERT_EQ(api->get_compiler_plugin_sdk_version(plugin, &sdk_version),
              kLiteRtStatusOk);
    ASSERT_NE(sdk_version, nullptr);
    EXPECT_NE(sdk_version[0], '\0');
    EXPECT_STRNE(sdk_version, "aml-adla");
  }

  EXPECT_EQ(api->check_compiler_compatibility(
                {LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
                 LITERT_API_VERSION_PATCH},
                plugin, nullptr, nullptr, "not_a_chip"),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->check_compiler_compatibility(
                {LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
                 LITERT_API_VERSION_PATCH},
                plugin, nullptr, nullptr, "C308L"),
            kLiteRtStatusOk);
  // Internal ADLA target names are SDK-private: only product model names are
  // accepted from the outside.
  EXPECT_EQ(api->check_compiler_compatibility(
                {LITERT_API_VERSION_MAJOR, LITERT_API_VERSION_MINOR,
                 LITERT_API_VERSION_PATCH},
                plugin, nullptr, nullptr, "c3"),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtParamIndex num_byte_code = 0;
  EXPECT_EQ(api->get_compiled_result_num_byte_code(nullptr, &num_byte_code),
            kLiteRtStatusErrorInvalidArgument);

  api->destroy_compiler_plugin(plugin);
}

TEST(AmlogicCompilerPluginTest, CompatibilityVersionMatrix) {
  const LiteRtCompilerPluginInterface_V1* api = PluginApi();
  ASSERT_NE(api, nullptr);

  LiteRtCompilerPlugin plugin = nullptr;
  ASSERT_EQ(api->create_compiler_plugin(nullptr, &plugin, nullptr, nullptr),
            kLiteRtStatusOk);
  ASSERT_NE(plugin, nullptr);

  static constexpr LiteRtApiVersion kApiVersion{LITERT_API_VERSION_MAJOR,
                                                LITERT_API_VERSION_MINOR,
                                                LITERT_API_VERSION_PATCH};
  // Older LiteRT runtimes must stay compatible (backward compatibility).
  EXPECT_EQ(api->check_compiler_compatibility(
                {kApiVersion.major, kApiVersion.minor, kApiVersion.patch - 1},
                plugin, nullptr, nullptr, nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(api->check_compiler_compatibility(
                {kApiVersion.major, kApiVersion.minor - 1, kApiVersion.patch},
                plugin, nullptr, nullptr, nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(api->check_compiler_compatibility(
                {kApiVersion.major - 1, kApiVersion.minor, kApiVersion.patch},
                plugin, nullptr, nullptr, nullptr),
            kLiteRtStatusOk);

  // Forward versions must be rejected (no forward compatibility).
  EXPECT_EQ(api->check_compiler_compatibility(
                {kApiVersion.major, kApiVersion.minor, kApiVersion.patch + 1},
                plugin, nullptr, nullptr, nullptr),
            kLiteRtStatusErrorUnsupportedCompilerVersion);
  EXPECT_EQ(api->check_compiler_compatibility(
                {kApiVersion.major, kApiVersion.minor + 1, kApiVersion.patch},
                plugin, nullptr, nullptr, nullptr),
            kLiteRtStatusErrorUnsupportedCompilerVersion);
  EXPECT_EQ(api->check_compiler_compatibility(
                {kApiVersion.major + 1, kApiVersion.minor, kApiVersion.patch},
                plugin, nullptr, nullptr, nullptr),
            kLiteRtStatusErrorUnsupportedCompilerVersion);

  api->destroy_compiler_plugin(plugin);
}

TEST(AmlogicCompilerPluginPartitionArgsTest, RejectsNullPluginOrContext) {
  const LiteRtCompilerPluginInterface_V1* api = PluginApi();
  ASSERT_NE(api, nullptr);

  auto model =
      litert::testing::LoadTestFileModel("simple_fully_connected_op.tflite");
  ASSERT_TRUE(model);
  auto main_subgraph = model.MainSubgraph();
  ASSERT_TRUE(main_subgraph);
  LiteRtSubgraph subgraph = main_subgraph->Get();

  // The argument checks precede any use of the op list, so nullptr suffices
  // on these rejection paths.
  EXPECT_EQ(api->compiler_plugin_partition(nullptr, "C308L", subgraph, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  // A plugin created without a compiler context has no ctx().
  LiteRtCompilerPlugin plugin = nullptr;
  ASSERT_EQ(api->create_compiler_plugin(nullptr, &plugin, nullptr, nullptr),
            kLiteRtStatusOk);
  EXPECT_EQ(api->compiler_plugin_partition(plugin, "C308L", subgraph, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  api->destroy_compiler_plugin(plugin);
}

// ---------------------------------------------------------------------------
// Partition (in-memory LiteRT IR: the partition path only reads the LiteRT
// compiler context and pushes selected ops, it never touches the AML SDK)
// ---------------------------------------------------------------------------

// Emplaces a ranked tensor with the given element type and dims (-1 marks a
// dynamic dimension) into the subgraph.
LiteRtTensorT& MakePartitionTensor(LiteRtSubgraphT& subgraph,
                                   LiteRtElementType element_type,
                                   absl::Span<const int32_t> dims) {
  auto& tensor = subgraph.EmplaceTensor();
  tensor.SetType(MakeRankedTensorType(element_type, dims));
  return tensor;
}

LiteRtOpT& MakePartitionOp(LiteRtSubgraphT& subgraph, LiteRtOpCode opcode) {
  auto& op = subgraph.EmplaceOp();
  op.SetOpCode(opcode);
  return op;
}

// Runs partition and collects the op codes that the plugin selected for NPU.
std::vector<LiteRtOpCode> PartitionSelectedOpCodes(
    const LiteRtCompilerPluginInterface_V1* api, LiteRtCompilerPlugin plugin,
    LiteRtSubgraph subgraph) {
  LiteRtOpListT selected_ops;
  EXPECT_EQ(api->compiler_plugin_partition(plugin, "C308L", subgraph,
                                           &selected_ops),
            kLiteRtStatusOk);
  std::vector<LiteRtOpCode> codes;
  for (const auto& selected : selected_ops.Values()) {
    codes.push_back(selected.first->OpCode());
  }
  return codes;
}

class AmlogicPartitionTest : public testing::Test {
 protected:
  void SetUp() override {
    api_ = PluginApi();
    ASSERT_NE(api_, nullptr);
    ASSERT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin_,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    ASSERT_NE(plugin_, nullptr);
  }

  void TearDown() override {
    if (plugin_ != nullptr) {
      api_->destroy_compiler_plugin(plugin_);
    }
  }

  const LiteRtCompilerPluginInterface_V1* api_ = nullptr;
  LiteRtCompilerPlugin plugin_ = nullptr;
};

// Static f32 ADD is on the ADLA allowlist: it must be selected.
TEST_F(AmlogicPartitionTest, SelectsAllowlistedAdd) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& x = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& y = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& z = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& add = MakePartitionOp(subgraph, kLiteRtOpCodeTflAdd);
  litert::internal::AttachInput(&x, add);
  litert::internal::AttachInput(&y, add);
  litert::internal::AttachOutput(&z, add);

  EXPECT_EQ(PartitionSelectedOpCodes(api_, plugin_, &subgraph),
            (std::vector<LiteRtOpCode>{kLiteRtOpCodeTflAdd}));
}

// In simple_fully_connected_op.tflite the FC filter (arg1) is a graph input,
// not a constant: the whole model carries no const tensors. Partition must
// leave such an op on CPU, mirroring RejectsNonConstantFcFilter on real IR.
TEST_F(AmlogicPartitionTest, TestModelFcFilterIsGraphInput) {
  auto model =
      litert::testing::LoadTestFileModel("simple_fully_connected_op.tflite");
  ASSERT_TRUE(model);
  auto main_subgraph = model.MainSubgraph();
  ASSERT_TRUE(main_subgraph);

  EXPECT_TRUE(
      PartitionSelectedOpCodes(api_, plugin_, main_subgraph->Get()).empty());
}

// CUSTOM stays off NPU until custom code and options are forwarded: the
// denylist check fires before any tensor inspection.
TEST_F(AmlogicPartitionTest, RejectsDenylistedCustomOp) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& x = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& z = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& custom = MakePartitionOp(subgraph, kLiteRtOpCodeTflCustom);
  litert::internal::AttachInput(&x, custom);
  litert::internal::AttachOutput(&z, custom);

  EXPECT_TRUE(PartitionSelectedOpCodes(api_, plugin_, &subgraph).empty());
}

// ZerosLike is in neither the denylist nor the ADLA allowlist.
TEST_F(AmlogicPartitionTest, RejectsOpcodeNotInAllowlist) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& x = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& z = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& op = MakePartitionOp(subgraph, kLiteRtOpCodeTflZerosLike);
  litert::internal::AttachInput(&x, op);
  litert::internal::AttachOutput(&z, op);

  EXPECT_TRUE(PartitionSelectedOpCodes(api_, plugin_, &subgraph).empty());
}

// Any dynamic dimension leaves the op on CPU.
TEST_F(AmlogicPartitionTest, RejectsDynamicShape) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& x = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {-1});
  auto& y = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& z = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& add = MakePartitionOp(subgraph, kLiteRtOpCodeTflAdd);
  litert::internal::AttachInput(&x, add);
  litert::internal::AttachInput(&y, add);
  litert::internal::AttachOutput(&z, add);

  EXPECT_TRUE(PartitionSelectedOpCodes(api_, plugin_, &subgraph).empty());
}

// Int64 is not an ADLA-supported element type.
TEST_F(AmlogicPartitionTest, RejectsUnsupportedElementType) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  auto& x = MakePartitionTensor(subgraph, kLiteRtElementTypeInt64, {1, 2});
  auto& y = MakePartitionTensor(subgraph, kLiteRtElementTypeInt64, {1, 2});
  auto& z = MakePartitionTensor(subgraph, kLiteRtElementTypeInt64, {1, 2});
  auto& add = MakePartitionOp(subgraph, kLiteRtOpCodeTflAdd);
  litert::internal::AttachInput(&x, add);
  litert::internal::AttachInput(&y, add);
  litert::internal::AttachOutput(&z, add);

  EXPECT_TRUE(PartitionSelectedOpCodes(api_, plugin_, &subgraph).empty());
}

// A FULLY_CONNECTED filter with no constant data cannot be baked into the NPU
// bytecode (AmlTensorSetConstData), so the op stays on CPU.
TEST_F(AmlogicPartitionTest, RejectsNonConstantFcFilter) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  // Graph inputs carry no weights and no defining op: IsConstant() is false.
  auto& act = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& filter =
      MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {2, 2});
  auto& out = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& fc = MakePartitionOp(subgraph, kLiteRtOpCodeTflFullyConnected);
  litert::internal::AttachInput(&act, fc);
  litert::internal::AttachInput(&filter, fc);
  litert::internal::AttachOutput(&out, fc);

  EXPECT_TRUE(PartitionSelectedOpCodes(api_, plugin_, &subgraph).empty());
}

// Composite ops are owned by the LiteRT partitioner (odml.npu_call); the
// vendor partition skips them before any opcode or tensor check.
TEST_F(AmlogicPartitionTest, SkipsShloCompositeOps) {
  LiteRtModelT model;
  auto& subgraph = model.EmplaceSubgraph();
  MakePartitionOp(subgraph, kLiteRtOpCodeShloComposite);
  auto& x = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& y = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& z = MakePartitionTensor(subgraph, kLiteRtElementTypeFloat32, {1, 2});
  auto& add = MakePartitionOp(subgraph, kLiteRtOpCodeTflAdd);
  litert::internal::AttachInput(&x, add);
  litert::internal::AttachInput(&y, add);
  litert::internal::AttachOutput(&z, add);

  EXPECT_EQ(PartitionSelectedOpCodes(api_, plugin_, &subgraph),
            (std::vector<LiteRtOpCode>{kLiteRtOpCodeTflAdd}));
}

// ---------------------------------------------------------------------------
// Compile (host x86: dlopens the SDK's libaml_compiler_core.so, whose RPATH
// pulls in the 1.0.3 reference libcompiler_adla.so)
// ---------------------------------------------------------------------------

TEST(AmlogicCompilerPluginCompileTest,
     CompileFullyConnectedProducesAdlaBytecode) {
  // The compile path dlopens libaml_compiler_core.so, which is only present
  // when the AML SDK libs are on the loader search path (LD_LIBRARY_PATH on
  // the host, the device library dir on Android). Skip cleanly otherwise.
  if (aml_compiler_core::Funcs(/*allow_dlopen=*/true) == nullptr) {
    GTEST_SKIP() << "libaml_compiler_core.so unavailable; set LD_LIBRARY_PATH "
                    "to the AML SDK libs for host compile tests";
  }

  const LiteRtCompilerPluginInterface_V1* api = PluginApi();
  ASSERT_NE(api, nullptr);

  LiteRtCompilerPlugin plugin = nullptr;
  ASSERT_EQ(api->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                        nullptr, nullptr),
            kLiteRtStatusOk);
  ASSERT_NE(plugin, nullptr);

  // A real model with constant weights: the ADLA offline compiler crashes in
  // its elementwise constant folding when an op has no const data at all.
  auto model =
      litert::testing::LoadTestFileModel("simple_fully_connected_op.tflite");
  ASSERT_TRUE(model);
  LiteRtModel litert_model = model.Get();

  // Offline host compile: A311Y3 (ADLA target a9) takes the pure-offline path
  // in the ADLA compiler (the axi_sram_size table) instead of any device
  // query; C3xx-style targets (c3) would probe /dev/adla0, absent on hosts.
  LiteRtCompiledResult compiled = nullptr;
  ASSERT_EQ(
      api->compiler_plugin_compile(plugin, "A311Y3", litert_model, &compiled),
      kLiteRtStatusOk);
  ASSERT_NE(compiled, nullptr);

  // One shared ADLA bytecode module; every call's byte_code_index points at it.
  LiteRtParamIndex num_byte_code = 0;
  ASSERT_EQ(api->get_compiled_result_num_byte_code(compiled, &num_byte_code),
            kLiteRtStatusOk);
  EXPECT_EQ(num_byte_code, 1);

  LiteRtParamIndex num_calls = 0;
  ASSERT_EQ(api->get_num_compiled_result_calls(compiled, &num_calls),
            kLiteRtStatusOk);
  EXPECT_EQ(num_calls, 1);

  const void* byte_code = nullptr;
  size_t byte_code_size = 0;
  ASSERT_EQ(api->get_compiled_result_byte_code(compiled, /*byte_code_idx=*/0,
                                               &byte_code, &byte_code_size),
            kLiteRtStatusOk);
  ASSERT_NE(byte_code, nullptr);
  EXPECT_GT(byte_code_size, 0u);
  EXPECT_EQ(api->get_compiled_result_byte_code(compiled,
                                               /*byte_code_idx=*/num_byte_code,
                                               &byte_code, &byte_code_size),
            kLiteRtStatusErrorIndexOOB);

  const void* call_info = nullptr;
  size_t call_info_size = 0;
  LiteRtParamIndex byte_code_idx = -1;
  ASSERT_EQ(
      api->get_compiled_result_call_info(compiled, /*call_idx=*/0, &call_info,
                                         &call_info_size, &byte_code_idx),
      kLiteRtStatusOk);
  ASSERT_NE(call_info, nullptr);
  EXPECT_STREQ(static_cast<const char*>(call_info), "aml_partition_0");
  EXPECT_EQ(byte_code_idx, 0);

  api->destroy_compiled_result(compiled);
  api->destroy_compiler_plugin(plugin);
}

// ---------------------------------------------------------------------------
// ParseOpParams / FillAmlogicTensor (SDK calls captured by a fake func table)
// ---------------------------------------------------------------------------

std::vector<std::pair<std::string, int>>& RecordedIParams() {
  static std::vector<std::pair<std::string, int>> recorded;
  return recorded;
}

std::vector<std::string>& RecordedTensorNames() {
  static std::vector<std::string> recorded;
  return recorded;
}

std::vector<std::pair<int, std::vector<int>>>& RecordedTensorDims() {
  static std::vector<std::pair<int, std::vector<int>>> recorded;
  return recorded;
}

AmlCompilerStatus RecordSetParamI(AmlNode, const char* key, int value) {
  RecordedIParams().emplace_back(key, value);
  return kAmlCompilerStatusOk;
}

AmlCompilerStatus RecordSetParamF(AmlNode, const char*, float) {
  return kAmlCompilerStatusOk;
}

AmlCompilerStatus RecordTensorSetName(AmlTensor, const char* name) {
  RecordedTensorNames().emplace_back(name != nullptr ? name : "");
  return kAmlCompilerStatusOk;
}

AmlCompilerStatus RecordTensorSetDtype(AmlTensor, int dtype) {
  RecordedIParams().emplace_back("dtype", dtype);
  return kAmlCompilerStatusOk;
}

AmlCompilerStatus RecordTensorSetIndex(AmlTensor, int index) {
  RecordedIParams().emplace_back("index", index);
  return kAmlCompilerStatusOk;
}

AmlCompilerStatus RecordTensorSetDims(AmlTensor, const int* dims,
                                      uint32_t dims_count) {
  RecordedTensorDims().emplace_back(0,
                                    std::vector<int>(dims, dims + dims_count));
  return kAmlCompilerStatusOk;
}

AmlCompilerStatus RecordTensorSetQuant(AmlTensor, const int*, uint32_t,
                                       const float*, uint32_t) {
  RecordedIParams().emplace_back("quant", 1);
  return kAmlCompilerStatusOk;
}

AmlCompilerStatus RecordTensorSetConstData(AmlTensor, const void*, size_t) {
  RecordedIParams().emplace_back("const_data", 1);
  return kAmlCompilerStatusOk;
}

aml_compiler_core::FuncTable MakeRecordingFuncTable() {
  aml_compiler_core::FuncTable table{};
  table.AmlNodeSetParamI = RecordSetParamI;
  table.AmlNodeSetParamF = RecordSetParamF;
  table.AmlTensorSetName = RecordTensorSetName;
  table.AmlTensorSetDtype = RecordTensorSetDtype;
  table.AmlTensorSetIndex = RecordTensorSetIndex;
  table.AmlTensorSetDims = RecordTensorSetDims;
  table.AmlTensorSetQuant = RecordTensorSetQuant;
  table.AmlTensorSetConstData = RecordTensorSetConstData;
  return table;
}

// Ops from the loaded simple_fully_connected_op.tflite: one FULLY_CONNECTED
// subgraph, with its op and graph input exposed for the ParseOpParams and
// FillAmlogicTensor checks.
class AmlogicNodeBinaryInfoTest : public testing::Test {
 protected:
  void SetUp() override {
    RecordedIParams().clear();
    RecordedTensorNames().clear();
    RecordedTensorDims().clear();
    func_table_ = MakeRecordingFuncTable();

    model_ =
        litert::testing::LoadTestFileModel("simple_fully_connected_op.tflite");
    ASSERT_TRUE(model_);
    auto subgraph = model_.MainSubgraph();
    ASSERT_TRUE(subgraph);
    auto ops = subgraph->Ops();
    ASSERT_EQ(ops.size(), 1u);
    fc_op_ = ops.front().Get();
    auto inputs = subgraph->Inputs();
    ASSERT_FALSE(inputs.empty());
    input_tensor_ = inputs.front().Get();
  }

  litert::ExtendedModel model_;
  LiteRtOp fc_op_ = nullptr;
  LiteRtTensor input_tensor_ = nullptr;
  aml_compiler_core::FuncTable func_table_{};
};

TEST_F(AmlogicNodeBinaryInfoTest, FullyConnectedWritesAllParams) {
  AmlNode dummy_node = reinterpret_cast<AmlNode>(&func_table_);

  EXPECT_EQ(ParseOpParams(LrtGetCompilerContext(), &func_table_, dummy_node,
                          kLiteRtOpCodeTflFullyConnected, fc_op_),
            kLiteRtStatusOk);

  // simple_fully_connected_op.tflite: NONE activation, keep_num_dims=true,
  // no asymmetric quantize, default weights format. The unset quantized
  // bias type reads back as the schema default TensorType_FLOAT32 (0),
  // which the compiler-layer getter maps to kLiteRtElementTypeFloat32 (1).
  ASSERT_EQ(RecordedIParams().size(), 5u);
  EXPECT_EQ(RecordedIParams()[0],
            std::make_pair(std::string("activation"), 0));
  EXPECT_EQ(RecordedIParams()[1],
            std::make_pair(std::string("keep_num_dims"), 1));
  EXPECT_EQ(RecordedIParams()[2],
            std::make_pair(std::string("asymmetric_quantize_input"), 0));
  EXPECT_EQ(RecordedIParams()[3],
            std::make_pair(std::string("quantized_bias_type"), 1));
  EXPECT_EQ(RecordedIParams()[4],
            std::make_pair(std::string("weights_format"), 0));
}

TEST_F(AmlogicNodeBinaryInfoTest, OpsWithoutGetterAreRejected) {
  AmlNode dummy_node = reinterpret_cast<AmlNode>(&func_table_);

  // ReduceProd is in the no-getter reject group: it must fail loudly without
  // touching the SDK function table.
  EXPECT_EQ(ParseOpParams(LrtGetCompilerContext(), &func_table_, dummy_node,
                          kLiteRtOpCodeTflReduceProd, fc_op_),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_TRUE(RecordedIParams().empty());

  EXPECT_EQ(ParseOpParams(nullptr, &func_table_, dummy_node,
                          kLiteRtOpCodeTflFullyConnected, fc_op_),
            kLiteRtStatusErrorInvalidArgument);
}

TEST_F(AmlogicNodeBinaryInfoTest, FillTensorRecordsNameDtypeIndexDims) {
  litert::compiler::Tensor tensor(LrtGetCompilerContext(), input_tensor_);
  AmlTensor dummy_tensor = reinterpret_cast<AmlTensor>(&func_table_);

  EXPECT_EQ(FillAmlogicTensor(&func_table_, dummy_tensor, tensor,
                              /*copy_const_weights=*/false, /*aml_index=*/3),
            kLiteRtStatusOk);

  ASSERT_EQ(RecordedTensorNames().size(), 1u);
  EXPECT_EQ(RecordedTensorNames()[0], tensor.Name());
  // TfLiteType: kTfLiteFloat32 == 1.
  ASSERT_EQ(RecordedIParams().size(), 2u);
  EXPECT_EQ(RecordedIParams()[0], std::make_pair(std::string("dtype"), 1));
  EXPECT_EQ(RecordedIParams()[1], std::make_pair(std::string("index"), 3));
  ASSERT_EQ(RecordedTensorDims().size(), 1u);
  auto ranked_type = tensor.RankedTensorType();
  ASSERT_TRUE(ranked_type);
  EXPECT_EQ(RecordedTensorDims()[0].second,
            std::vector<int>(ranked_type->Layout().Dimensions().begin(),
                             ranked_type->Layout().Dimensions().end()));
  // No quantization or const data for a plain f32 graph input.
  EXPECT_EQ(std::count_if(RecordedIParams().begin(), RecordedIParams().end(),
                          [](const auto& entry) {
                            return entry.first == "quant" ||
                                   entry.first == "const_data";
                          }),
            0);
}

TEST(AmlogicNodeBinaryInfoPureTest, ToTfLiteTypeIsIdentity) {
  // LiteRT element types are numerically aligned with the TfLiteType enum
  // (litert_model_types.h), which is what AmlTensorSetDtype expects.
  EXPECT_EQ(ToTfLiteType(litert::ElementType::Float32), 1);  // kTfLiteFloat32
  EXPECT_EQ(ToTfLiteType(litert::ElementType::Int32), 2);    // kTfLiteInt32
  EXPECT_EQ(ToTfLiteType(litert::ElementType::Bool), 6);     // kTfLiteBool
}

TEST(AmlogicNodeBinaryInfoPureTest, CheckIrMapsStatuses) {
  EXPECT_EQ(CheckIr(kAmlCompilerStatusOk, "x"), kLiteRtStatusOk);
  EXPECT_EQ(CheckIr(kAmlCompilerStatusErrorInvalidArgument, "x"),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(CheckIr(kAmlCompilerStatusErrorRuntimeFailure, "x"),
            kLiteRtStatusErrorRuntimeFailure);
}

}  // namespace
