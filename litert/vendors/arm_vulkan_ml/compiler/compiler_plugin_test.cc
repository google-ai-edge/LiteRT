// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
// <open-source-office@arm.com>
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/internal/litert_extended_model.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_arm_vulkan_ml_options.h"
#include "litert/compiler/plugin/compiler_plugin.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_serialize.h"
#include "litert/test/common.h"
#include "litert/test/load_test_model.h"
#include "litert/test/matchers.h"
#include "litert/vendors/arm_vulkan_ml/common/arm_vulkan_ml_jit_executable.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/cc/litert_compiler_plugin.h"
#include "tflite/interpreter.h"
#include "tflite/interpreter_builder.h"
#include "tflite/kernels/register_ref.h"
#include "tflite/model_builder.h"
#include "tflite/schema/schema_generated.h"

namespace litert {
namespace {

struct JitPlugin {
  Environment environment;
  StaticallyLinkedPlugin plugin;
  internal::LiteRtOptionsPtr options;
};

JitPlugin CreateJitPlugin(bool enable_float_fallback = false) {
  auto options = Options::Create();
  EXPECT_TRUE(options);
  auto arm_vulkan_ml_options =
      options->GetOptions<arm_vulkan_ml::ArmVulkanMLOptions>();
  EXPECT_TRUE(arm_vulkan_ml_options);
  EXPECT_TRUE(arm_vulkan_ml_options->SetEnableJustInTime(true));
  EXPECT_TRUE(arm_vulkan_ml_options->SetFloatFallback(enable_float_fallback));

  auto env = Environment::Create({});
  EXPECT_TRUE(env);
  auto c_options =
      internal::LiteRtOptionsPtrBuilder::Build(*options, env->GetHolder());
  EXPECT_TRUE(c_options);
  auto plugin = StaticallyLinkedPlugin::Create(LrtGetCompilerContext(), nullptr,
                                               c_options->get());
  EXPECT_TRUE(plugin);
  return {std::move(*env), std::move(*plugin), std::move(*c_options)};
}

struct ShapeFoldFixture {
  ShapeFoldFixture() {
    model.version = 3;
    model.buffers.push_back(std::make_unique<tflite::BufferT>());
  }

  tflite::SubGraphT& AddGraph() {
    model.subgraphs.push_back(std::make_unique<tflite::SubGraphT>());
    return *model.subgraphs.back();
  }

  int32_t AddTensor(tflite::SubGraphT& graph, tflite::TensorType type,
                    std::vector<int32_t> shape,
                    std::optional<int32_t> value = std::nullopt) {
    auto tensor = std::make_unique<tflite::TensorT>();
    tensor->type = type;
    tensor->shape = std::move(shape);
    tensor->has_rank = true;
    tensor->name = "tensor_" + std::to_string(graph.tensors.size());
    if (type == tflite::TensorType_INT8) {
      tensor->quantization =
          std::make_unique<tflite::QuantizationParametersT>();
      tensor->quantization->scale = {0.25f};
      tensor->quantization->zero_point = {0};
    }
    if (value) {
      auto buffer = std::make_unique<tflite::BufferT>();
      buffer->data.resize(sizeof(*value));
      std::memcpy(buffer->data.data(), &*value, sizeof(*value));
      tensor->buffer = model.buffers.size();
      model.buffers.push_back(std::move(buffer));
    }
    graph.tensors.push_back(std::move(tensor));
    return static_cast<int32_t>(graph.tensors.size() - 1);
  }

  template <typename Options>
  void AddOp(tflite::SubGraphT& graph, tflite::BuiltinOperator code,
             std::vector<int32_t> inputs, int32_t output, Options options) {
    auto opcode = std::make_unique<tflite::OperatorCodeT>();
    opcode->builtin_code = code;
    opcode->deprecated_builtin_code = code;
    auto op = std::make_unique<tflite::OperatorT>();
    op->opcode_index = model.operator_codes.size();
    op->inputs = std::move(inputs);
    op->outputs = {output};
    op->builtin_options.Set(std::move(options));
    model.operator_codes.push_back(std::move(opcode));
    graph.operators.push_back(std::move(op));
  }

  Expected<ExtendedModel> Load() {
    tflite::FinishModelBuffer(buffer, tflite::Model::Pack(buffer, &model));
    return ExtendedModel::CreateFromBuffer(
        BufferRef<uint8_t>(buffer.GetBufferPointer(), buffer.GetSize()));
  }

  tflite::ModelT model;
  flatbuffers::FlatBufferBuilder buffer;
};

Expected<internal::CompilerPlugin> LoadShapeTestPlugin(LiteRtOptions options) {
  const auto path =
      testing::GetLiteRtPath("vendors/arm_vulkan_ml/compiler");
  return internal::CompilerPlugin::FindPlugin("ArmVulkanML", {path}, nullptr,
                                               options);
}

TEST(ArmVulkanMLCompilerPluginPartitionTest, InfersBatchForSpatialReduction) {
  ShapeFoldFixture fixture;
  auto& graph = fixture.AddGraph();
  const auto input =
      fixture.AddTensor(graph, tflite::TensorType_FLOAT32, {1, 2, 2, 1});
  const auto filter =
      fixture.AddTensor(graph, tflite::TensorType_FLOAT32, {1, 1, 1, 1}, 0);
  const auto bias = fixture.AddTensor(graph, tflite::TensorType_FLOAT32, {1}, 0);
  const auto depthwise =
      fixture.AddTensor(graph, tflite::TensorType_FLOAT32, {1, 2, 2, 1});
  const auto activation =
      fixture.AddTensor(graph, tflite::TensorType_FLOAT32, {1, 2, 2, 1});
  const auto scaled =
      fixture.AddTensor(graph, tflite::TensorType_FLOAT32, {1, 2, 2, 1});
  const auto axes = fixture.AddTensor(graph, tflite::TensorType_INT32, {2}, 0);
  const std::array<int32_t, 2> spatial_axes{1, 2};
  auto& axes_data = fixture.model.buffers[graph.tensors[axes]->buffer]->data;
  axes_data.resize(sizeof(spatial_axes));
  std::memcpy(axes_data.data(), spatial_axes.data(), axes_data.size());
  const auto reduced = fixture.AddTensor(graph, tflite::TensorType_FLOAT32, {1, 1});
  const auto shape = fixture.AddTensor(graph, tflite::TensorType_INT32, {2});
  const auto begin = fixture.AddTensor(graph, tflite::TensorType_INT32, {1}, 0);
  const auto one = fixture.AddTensor(graph, tflite::TensorType_INT32, {1}, 1);
  const auto batch = fixture.AddTensor(graph, tflite::TensorType_INT32, {});
  const auto scalar = fixture.AddTensor(graph, tflite::TensorType_INT32, {}, 1);
  const auto packed = fixture.AddTensor(graph, tflite::TensorType_INT32, {4});
  const auto output =
      fixture.AddTensor(graph, tflite::TensorType_FLOAT32, {1, 1, 1, 1});

  tflite::DepthwiseConv2DOptionsT conv_options;
  conv_options.stride_h = conv_options.stride_w = conv_options.depth_multiplier =
      1;
  fixture.AddOp(graph, tflite::BuiltinOperator_DEPTHWISE_CONV_2D,
                {input, filter, bias}, depthwise, conv_options);
  fixture.AddOp(graph, tflite::BuiltinOperator_LOGISTIC, {depthwise}, activation,
                tflite::BuiltinOptionsUnion{});
  fixture.AddOp(graph, tflite::BuiltinOperator_MUL, {depthwise, activation},
                scaled, tflite::MulOptionsT{});
  fixture.AddOp(graph, tflite::BuiltinOperator_MEAN, {scaled, axes}, reduced,
                tflite::ReducerOptionsT{});
  tflite::ShapeOptionsT shape_options;
  shape_options.out_type = tflite::TensorType_INT32;
  fixture.AddOp(graph, tflite::BuiltinOperator_SHAPE, {reduced}, shape,
                shape_options);
  tflite::StridedSliceOptionsT slice_options;
  slice_options.shrink_axis_mask = 1;
  fixture.AddOp(graph, tflite::BuiltinOperator_STRIDED_SLICE,
                {shape, begin, one, one}, batch, slice_options);
  tflite::PackOptionsT pack_options;
  pack_options.values_count = 4;
  fixture.AddOp(graph, tflite::BuiltinOperator_PACK,
                {batch, scalar, scalar, scalar}, packed, pack_options);
  fixture.AddOp(graph, tflite::BuiltinOperator_RESHAPE, {reduced, packed},
                output, tflite::ReshapeOptionsT{});
  graph.inputs = {input};
  graph.outputs = {output};

  LITERT_ASSERT_OK_AND_ASSIGN(auto model, fixture.Load());
  auto options = CreateJitPlugin(/*enable_float_fallback=*/true);
  LITERT_ASSERT_OK_AND_ASSIGN(auto plugin,
                              LoadShapeTestPlugin(options.options.get()));
  auto& subgraph = model.Get()->Subgraph(0);
  LITERT_ASSERT_OK(internal::TransformModel(plugin, *model.Get()));
  ASSERT_EQ(subgraph.Ops().size(), 5);
  const Op reshape(subgraph.Ops().back());
  ASSERT_EQ(reshape.Code(), kLiteRtOpCodeTflReshape);
  LITERT_ASSERT_OK_AND_ASSIGN(auto dims,
                              reshape.Inputs()[1].WeightsData<int32_t>());
  EXPECT_EQ((std::vector<int32_t>(dims.begin(), dims.end())),
            (std::vector<int32_t>{-1, 1, 1, 1}));
  LITERT_ASSERT_OK_AND_ASSIGN(auto selected, plugin.Partition(&subgraph, ""));
  EXPECT_TRUE(std::any_of(selected.begin(), selected.end(), [&](const auto& op) {
    return op.first == reshape.Get();
  }));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto bytes, internal::SerializeModel(std::move(*model.Get())));
  auto tflite_model = tflite::FlatBufferModel::BuildFromBuffer(
      reinterpret_cast<const char*>(bytes.Data()), bytes.Size());
  ASSERT_NE(tflite_model, nullptr);
  tflite::ops::builtin::BuiltinRefOpResolver resolver;
  std::unique_ptr<tflite::Interpreter> interpreter;
  ASSERT_EQ(tflite::InterpreterBuilder(*tflite_model, resolver)(&interpreter),
            kTfLiteOk);
  for (int batch_size : {1, 2}) {
    ASSERT_EQ(interpreter->ResizeInputTensor(0, {batch_size, 2, 2, 1}),
              kTfLiteOk);
    ASSERT_EQ(interpreter->AllocateTensors(), kTfLiteOk);
    std::fill_n(interpreter->typed_input_tensor<float>(0), batch_size * 4, 1.f);
    ASSERT_EQ(interpreter->Invoke(), kTfLiteOk);
    EXPECT_EQ(interpreter->output_tensor(0)->dims->data[0], batch_size);
  }
  graph.outputs.push_back(shape);
  fixture.buffer.Clear();
  LITERT_ASSERT_OK_AND_ASSIGN(auto exposed_shape, fixture.Load());
  LITERT_ASSERT_OK(internal::TransformModel(plugin, *exposed_shape.Get()));
  EXPECT_EQ(exposed_shape.Get()->Subgraph(0).Ops().size(), 8);
}

TEST(ArmVulkanMLCompilerPluginPartitionTest, SelectsSupportedOperations) {
  auto jit_plugin = CreateJitPlugin();
  auto model = testing::LoadTestFileModel("arm_vulkan_ml_conv2d_int8.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));
  LiteRtOpListT selected_ops;

  LITERT_ASSERT_OK(jit_plugin.plugin.Api()->compiler_plugin_partition(
      jit_plugin.plugin.Get(), nullptr, subgraph.Get(), &selected_ops));

  EXPECT_FALSE(selected_ops.Values().empty());
  for (const auto& [op, partition_index] : selected_ops.Values()) {
    EXPECT_EQ(partition_index, 0);
    EXPECT_EQ(op->OpCode(), kLiteRtOpCodeTflConv2d);
  }
}

TEST(ArmVulkanMLCompilerPluginCompileTest,
     OwnsExecutableAfterModelDestruction) {
  auto jit_plugin = CreateJitPlugin();
  LiteRtCompiledResult compiled = nullptr;
  {
    auto model = testing::LoadTestFileModel("arm_vulkan_ml_conv2d_int8.tflite");
    LITERT_ASSERT_OK(jit_plugin.plugin.Api()->compiler_plugin_compile(
        jit_plugin.plugin.Get(), nullptr, model.Get(), &compiled));
  }
  ASSERT_NE(compiled, nullptr);
  LiteRtParamIndex count = 0;
  LITERT_ASSERT_OK(
      jit_plugin.plugin.Api()->get_num_compiled_result_calls(compiled, &count));
  EXPECT_EQ(count, 1);
  LiteRtJitExecutable handle = nullptr;
  LITERT_ASSERT_OK(jit_plugin.plugin.Api()->get_compiled_result_handle(
      compiled, 0, &handle));
  ASSERT_NE(handle, nullptr);
  auto artifact =
      reinterpret_cast<arm_vulkan_ml::ArmVulkanMLJitExecutable*>(handle)
          ->partition;
  jit_plugin.plugin.Api()->destroy_compiled_result(compiled);
  ASSERT_TRUE(artifact);
  ASSERT_FALSE(artifact->spirv.empty());
  EXPECT_EQ(artifact->spirv[0], 0x07230203);
  ASSERT_GE(artifact->constants.size(), 4);
  EXPECT_EQ(artifact->constants[0].bytes.size(), 54);
  EXPECT_EQ(artifact->inputs.size(), 1);
  EXPECT_EQ(artifact->outputs.size(), 1);
}

TEST(ArmVulkanMLCompilerPluginCompileTest,
     RejectsUnimplementedRatherThanEmptySuccess) {
  auto jit_plugin = CreateJitPlugin();
  auto model = testing::LoadTestFileModel("simple_topk_op.tflite");
  LiteRtCompiledResult compiled = nullptr;
  EXPECT_EQ(jit_plugin.plugin.Api()->compiler_plugin_compile(
                jit_plugin.plugin.Get(), nullptr, model.Get(), &compiled),
            kLiteRtStatusErrorUnsupported);
  EXPECT_EQ(compiled, nullptr);
  auto subgraph = model.Subgraph(0);
  ASSERT_TRUE(subgraph);
  LiteRtOpListT selected;
  LITERT_ASSERT_OK(jit_plugin.plugin.Api()->compiler_plugin_partition(
      jit_plugin.plugin.Get(), nullptr, subgraph->Get(), &selected));
  EXPECT_TRUE(selected.Values().empty());
}

TEST(ArmVulkanMLCompilerPluginPartitionTest, RejectsUnsupportedOperation) {
  auto jit_plugin = CreateJitPlugin();
  auto model = testing::LoadTestFileModel("simple_topk_op.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));
  LiteRtOpListT selected_ops;

  LITERT_ASSERT_OK(jit_plugin.plugin.Api()->compiler_plugin_partition(
      jit_plugin.plugin.Get(), nullptr, subgraph.Get(), &selected_ops));

  EXPECT_TRUE(selected_ops.Values().empty());
}

TEST(ArmVulkanMLCompilerPluginPartitionTest, GatesFloatFallbackBehindOption) {
  auto model = testing::LoadTestFileModel("add_simple.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));

  {
    auto disabled_plugin = CreateJitPlugin(/*enable_float_fallback=*/false);
    LiteRtOpListT selected_ops;
    LITERT_ASSERT_OK(disabled_plugin.plugin.Api()->compiler_plugin_partition(
        disabled_plugin.plugin.Get(), nullptr, subgraph.Get(), &selected_ops));
    EXPECT_TRUE(selected_ops.Values().empty());

    LiteRtCompiledResult compiled = nullptr;
    EXPECT_EQ(
        disabled_plugin.plugin.Api()->compiler_plugin_compile(
            disabled_plugin.plugin.Get(), nullptr, model.Get(), &compiled),
        kLiteRtStatusErrorUnsupported);
    EXPECT_EQ(compiled, nullptr);
  }

  {
    auto enabled_plugin = CreateJitPlugin(/*enable_float_fallback=*/true);
    LiteRtOpListT selected_ops;
    LITERT_ASSERT_OK(enabled_plugin.plugin.Api()->compiler_plugin_partition(
        enabled_plugin.plugin.Get(), nullptr, subgraph.Get(), &selected_ops));
    EXPECT_FALSE(selected_ops.Values().empty());

    LiteRtCompiledResult compiled = nullptr;
    LITERT_ASSERT_OK(enabled_plugin.plugin.Api()->compiler_plugin_compile(
        enabled_plugin.plugin.Get(), nullptr, model.Get(), &compiled));
    ASSERT_NE(compiled, nullptr);
    LiteRtJitExecutable handle = nullptr;
    LITERT_ASSERT_OK(enabled_plugin.plugin.Api()->get_compiled_result_handle(
        compiled, 0, &handle));
    ASSERT_NE(handle, nullptr);
    auto artifact =
        reinterpret_cast<arm_vulkan_ml::ArmVulkanMLJitExecutable*>(handle)
            ->partition;
    ASSERT_TRUE(artifact);
    EXPECT_NE(std::find(artifact->profiles.begin(), artifact->profiles.end(),
                        "PRO-FP"),
              artifact->profiles.end());
    enabled_plugin.plugin.Api()->destroy_compiled_result(compiled);
  }
}

TEST(ArmVulkanMLCompilerPluginPartitionTest,
     CompilesQuantizedSoftmaxProFpWithoutFloatFallback) {
  tflite::ModelT model_t;
  model_t.version = 3;
  model_t.buffers.push_back(std::make_unique<tflite::BufferT>());
  auto opcode = std::make_unique<tflite::OperatorCodeT>();
  opcode->builtin_code = tflite::BuiltinOperator_SOFTMAX;
  opcode->version = 2;
  model_t.operator_codes.push_back(std::move(opcode));
  auto sg = std::make_unique<tflite::SubGraphT>();
  auto add_tensor = [&](float scale, int64_t zp) {
    auto t = std::make_unique<tflite::TensorT>();
    t->type = tflite::TensorType_INT8;
    t->shape = {1, 8};
    t->quantization = std::make_unique<tflite::QuantizationParametersT>();
    t->quantization->scale = {scale};
    t->quantization->zero_point = {zp};
    sg->tensors.push_back(std::move(t));
    return static_cast<int>(sg->tensors.size() - 1);
  };
  const int in = add_tensor(0.05f, 0);
  const int out = add_tensor(1.0f / 256.0f, -128);
  auto op = std::make_unique<tflite::OperatorT>();
  op->opcode_index = 0;
  op->inputs = {in};
  op->outputs = {out};
  tflite::SoftmaxOptionsT opts;
  opts.beta = 1.0f;
  op->builtin_options.Set(opts);
  sg->operators.push_back(std::move(op));
  sg->inputs = {in};
  sg->outputs = {out};
  model_t.subgraphs.push_back(std::move(sg));
  flatbuffers::FlatBufferBuilder builder;
  tflite::FinishModelBuffer(builder, tflite::Model::Pack(builder, &model_t));
  auto model = ExtendedModel::CreateFromBuffer(
      BufferRef<uint8_t>(builder.GetBufferPointer(), builder.GetSize()));
  ASSERT_TRUE(model);
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model->Subgraph(0));
  auto disabled_plugin = CreateJitPlugin(/*enable_float_fallback=*/false);
  LiteRtOpListT selected_ops;
  LITERT_ASSERT_OK(disabled_plugin.plugin.Api()->compiler_plugin_partition(
      disabled_plugin.plugin.Get(), nullptr, subgraph.Get(), &selected_ops));
  EXPECT_EQ(selected_ops.Values().size(), 1);

  LiteRtCompiledResult compiled = nullptr;
  LITERT_ASSERT_OK(disabled_plugin.plugin.Api()->compiler_plugin_compile(
      disabled_plugin.plugin.Get(), nullptr, model->Get(), &compiled));
  ASSERT_NE(compiled, nullptr);
  LiteRtJitExecutable handle = nullptr;
  LITERT_ASSERT_OK(disabled_plugin.plugin.Api()->get_compiled_result_handle(
      compiled, 0, &handle));
  ASSERT_NE(handle, nullptr);
  auto artifact =
      reinterpret_cast<arm_vulkan_ml::ArmVulkanMLJitExecutable*>(handle)
          ->partition;
  ASSERT_TRUE(artifact);
  EXPECT_NE(
      std::find(artifact->profiles.begin(), artifact->profiles.end(), "PRO-FP"),
      artifact->profiles.end());
  disabled_plugin.plugin.Api()->destroy_compiled_result(compiled);
}

TEST(ArmVulkanMLCompilerPluginPartitionTest, ValidatesArgumentsAndJitMode) {
  auto jit_plugin = CreateJitPlugin();
  LiteRtOpListT selected_ops;
  EXPECT_EQ(jit_plugin.plugin.Api()->compiler_plugin_partition(
                nullptr, nullptr, nullptr, &selected_ops),
            kLiteRtStatusErrorInvalidArgument);

  auto model = testing::LoadTestFileModel(
      "single_add_default_a8w8_recipe_quantized.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));
  EXPECT_EQ(jit_plugin.plugin.Api()->compiler_plugin_partition(
                nullptr, nullptr, subgraph.Get(), &selected_ops),
            kLiteRtStatusErrorInvalidArgument);
}

TEST(ArmVulkanMLCompilerPluginApiTest,
     MetadataCompatibilityByteCodeCallInfoAndDumpTimings) {
  EXPECT_EQ(LiteRtCompilerPluginQueryInterface(
                kLiteRtCompilerPluginInterfaceBasic, {1, 0, 0}, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LiteRtInterface raw_iface = nullptr;
  EXPECT_EQ(LiteRtCompilerPluginQueryInterface(
                kLiteRtCompilerPluginInterfaceBasic, {0, 1, 0}, &raw_iface),
            kLiteRtStatusErrorUnsupported);
  LITERT_ASSERT_OK(LiteRtCompilerPluginQueryInterface(
      kLiteRtCompilerPluginInterfaceBasic, {1, 0, 0}, &raw_iface));
  ASSERT_NE(raw_iface, nullptr);

  auto jit_plugin = CreateJitPlugin();
  const auto* api = jit_plugin.plugin.Api();
  LiteRtCompilerPlugin handle = jit_plugin.plugin.Get();

  EXPECT_EQ(api->get_compiler_plugin_version(nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LiteRtApiVersion version{};
  LITERT_ASSERT_OK(api->get_compiler_plugin_version(&version));
  EXPECT_EQ(version.major, LITERT_API_VERSION_MAJOR);
  EXPECT_EQ(version.minor, LITERT_API_VERSION_MINOR);
  EXPECT_EQ(version.patch, LITERT_API_VERSION_PATCH);

  EXPECT_STREQ(api->get_compiler_plugin_soc_manufacturer(), "ArmVulkanML");

  const char* sdk_version = nullptr;
  EXPECT_EQ(api->get_compiler_plugin_sdk_version(nullptr, &sdk_version),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiler_plugin_sdk_version(handle, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LITERT_ASSERT_OK(api->get_compiler_plugin_sdk_version(handle, &sdk_version));
  EXPECT_STREQ(sdk_version, "TFSC-2.0.0/TOSA.001000.1-direct-v1");

  EXPECT_EQ(api->create_compiler_plugin(LrtGetCompilerContext(), nullptr,
                                        nullptr, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  LiteRtHwAccelerators hw = kLiteRtHwAcceleratorNone;
  EXPECT_EQ(api->get_compiler_plugin_supported_hardware(nullptr, &hw),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiler_plugin_supported_hardware(handle, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LITERT_ASSERT_OK(api->get_compiler_plugin_supported_hardware(handle, &hw));
  EXPECT_EQ(hw, kLiteRtHwAcceleratorNpu);

  LiteRtParamIndex num_models = 0;
  EXPECT_EQ(api->get_num_compiler_plugin_supported_models(nullptr, &num_models),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_num_compiler_plugin_supported_models(handle, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LITERT_ASSERT_OK(
      api->get_num_compiler_plugin_supported_models(handle, &num_models));
  EXPECT_EQ(num_models, 1);

  const char* soc_model = nullptr;
  EXPECT_EQ(
      api->get_compiler_plugin_supported_soc_model(nullptr, 0, &soc_model),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiler_plugin_supported_soc_model(handle, 0, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiler_plugin_supported_soc_model(handle, 1, &soc_model),
            kLiteRtStatusErrorIndexOOB);
  LITERT_ASSERT_OK(
      api->get_compiler_plugin_supported_soc_model(handle, 0, &soc_model));
  EXPECT_STREQ(soc_model, "Generic");

  LiteRtTransformation* transformations = nullptr;
  LiteRtParamIndex num_patterns = 99;
  EXPECT_EQ(api->register_all_transformations(nullptr, &transformations,
                                              &num_patterns),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->register_all_transformations(handle, nullptr, &num_patterns),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      api->register_all_transformations(handle, &transformations, nullptr),
      kLiteRtStatusErrorInvalidArgument);
  LITERT_ASSERT_OK(api->register_all_transformations(handle, &transformations,
                                                     &num_patterns));
  ASSERT_EQ(num_patterns, 1);
  ASSERT_NE(transformations, nullptr);
  EXPECT_STREQ(transformations[0].name, "FoldReshapeShape");

  LITERT_EXPECT_OK(api->check_compiler_compatibility(
      {LITERT_API_VERSION_MAJOR, 0, 0}, handle, nullptr, nullptr, "Generic"));
  EXPECT_EQ(
      api->check_compiler_compatibility({LITERT_API_VERSION_MAJOR + 99, 0, 0},
                                        handle, nullptr, nullptr, "Generic"),
      kLiteRtStatusErrorUnsupportedCompilerVersion);

  // Plugin created with null options does not have JIT enabled and rejects
  // partition and compile calls cleanly.
  LiteRtCompilerPlugin non_jit = nullptr;
  LITERT_ASSERT_OK(api->create_compiler_plugin(LrtGetCompilerContext(),
                                               &non_jit, nullptr, nullptr));
  ASSERT_NE(non_jit, nullptr);
  auto model = testing::LoadTestFileModel("arm_vulkan_ml_conv2d_int8.tflite");
  LITERT_ASSERT_OK_AND_ASSIGN(auto subgraph, model.Subgraph(0));
  LiteRtOpListT selected_ops;
  EXPECT_EQ(api->compiler_plugin_partition(non_jit, nullptr, subgraph.Get(),
                                           &selected_ops),
            kLiteRtStatusErrorUnsupported);
  LiteRtCompiledResult non_jit_result = nullptr;
  EXPECT_EQ(
      api->compiler_plugin_compile(non_jit, nullptr, nullptr, &non_jit_result),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->compiler_plugin_compile(non_jit, nullptr, model.Get(),
                                         &non_jit_result),
            kLiteRtStatusErrorUnsupported);
  api->destroy_compiler_plugin(non_jit);

  // Exercise dump_op_timings = true across both partition and compile, then
  // verify compiled result bytecode, call info, and bounds checking.
  auto timed_opts = Options::Create();
  ASSERT_TRUE(timed_opts);
  auto arm_opts = timed_opts->GetOptions<arm_vulkan_ml::ArmVulkanMLOptions>();
  ASSERT_TRUE(arm_opts);
  LITERT_ASSERT_OK(arm_opts->SetEnableJustInTime(true));
  LITERT_ASSERT_OK(arm_opts->SetDumpOpTimings(true));
  auto env = Environment::Create({});
  ASSERT_TRUE(env);
  auto c_timed_opts =
      internal::LiteRtOptionsPtrBuilder::Build(*timed_opts, env->GetHolder());
  ASSERT_TRUE(c_timed_opts);
  auto timed_plugin = StaticallyLinkedPlugin::Create(
      LrtGetCompilerContext(), nullptr, c_timed_opts->get());
  ASSERT_TRUE(timed_plugin);

  LiteRtOpListT timed_ops;
  LITERT_ASSERT_OK(timed_plugin->Api()->compiler_plugin_partition(
      timed_plugin->Get(), nullptr, subgraph.Get(), &timed_ops));
  EXPECT_FALSE(timed_ops.Values().empty());

  LiteRtCompiledResult compiled = nullptr;
  LITERT_ASSERT_OK(timed_plugin->Api()->compiler_plugin_compile(
      timed_plugin->Get(), nullptr, model.Get(), &compiled));
  ASSERT_NE(compiled, nullptr);

  LiteRtParamIndex num_byte_code = 0;
  EXPECT_EQ(api->get_compiled_result_num_byte_code(nullptr, &num_byte_code),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiled_result_num_byte_code(compiled, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  LITERT_ASSERT_OK(
      api->get_compiled_result_num_byte_code(compiled, &num_byte_code));
  EXPECT_EQ(num_byte_code, 1);

  const void* byte_code = nullptr;
  size_t byte_code_size = 99;
  EXPECT_EQ(api->get_compiled_result_byte_code(nullptr, 0, &byte_code,
                                               &byte_code_size),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      api->get_compiled_result_byte_code(compiled, 0, nullptr, &byte_code_size),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(
      api->get_compiled_result_byte_code(compiled, 0, &byte_code, nullptr),
      kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiled_result_byte_code(compiled, 1, &byte_code,
                                               &byte_code_size),
            kLiteRtStatusErrorIndexOOB);
  LITERT_ASSERT_OK(api->get_compiled_result_byte_code(compiled, 0, &byte_code,
                                                      &byte_code_size));
  EXPECT_EQ(byte_code_size, 0u);

  const void* call_info = nullptr;
  size_t call_info_size = 0;
  LiteRtParamIndex bc_idx = 99;
  EXPECT_EQ(api->get_compiled_result_call_info(nullptr, 0, &call_info,
                                               &call_info_size, &bc_idx),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiled_result_call_info(compiled, 0, nullptr,
                                               &call_info_size, &bc_idx),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiled_result_call_info(compiled, 0, &call_info, nullptr,
                                               &bc_idx),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiled_result_call_info(compiled, 0, &call_info,
                                               &call_info_size, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiled_result_call_info(compiled, 1, &call_info,
                                               &call_info_size, &bc_idx),
            kLiteRtStatusErrorIndexOOB);
  LITERT_ASSERT_OK(api->get_compiled_result_call_info(
      compiled, 0, &call_info, &call_info_size, &bc_idx));
  EXPECT_EQ(std::string(static_cast<const char*>(call_info), call_info_size),
            "arm_vulkan_ml_0");
  EXPECT_EQ(bc_idx, 0);

  LiteRtJitExecutable exec_handle = nullptr;
  EXPECT_EQ(api->get_compiled_result_handle(nullptr, 0, &exec_handle),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiled_result_handle(compiled, 0, nullptr),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_compiled_result_handle(compiled, 1, &exec_handle),
            kLiteRtStatusErrorIndexOOB);
  EXPECT_EQ(api->get_num_compiled_result_calls(nullptr, &num_byte_code),
            kLiteRtStatusErrorInvalidArgument);
  EXPECT_EQ(api->get_num_compiled_result_calls(compiled, nullptr),
            kLiteRtStatusErrorInvalidArgument);

  api->destroy_compiled_result(compiled);
}

}  // namespace
}  // namespace litert
