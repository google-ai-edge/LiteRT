// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Runs a model with a custom operator that only this test knows about. The
// operator is registered through the environment, so nothing in the delegate
// refers to it.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "ml_drift/common/op_api.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/tensor_handle.h"  // from @ml_drift
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "ml_drift_delegate/delegate/ml_drift_custom_op_registry.h"
#include "tflite/schema/schema_generated.h"
#include "tflite/version.h"

namespace litert::ml_drift {
namespace {

constexpr char kCustomScaleName[] = "litert_custom_scale";

// output = alpha * input
class CustomScaleOp : public ::ml_drift::OpBase<CustomScaleOp> {
 public:
  MLD_OP_ATTRS(MLD_OP_ATTR(float, alpha, 1.0f);)

  absl::Status Build(::ml_drift::GpuModelBuilder& graph,
                     const std::vector<::ml_drift::TensorHandle>& inputs,
                     Attrs& attrs,
                     std::vector<::ml_drift::TensorHandle>& outputs) const {
    if (inputs.size() != 1) {
      return absl::InvalidArgumentError("CustomScaleOp expects 1 input.");
    }
    auto* op = AppendNewOp(graph, attrs);
    AddSrcTensor(graph, op, "src", inputs[0]);
    outputs = graph.AddTensors({inputs[0].tensor_desc});
    AddDstTensor(graph, op, "dst", outputs[0]);
    op->tensor_to_grid_ = ::ml_drift::TensorToGrid::kWBToX_HDToY_SToZ;

    const bool has_batch =
        outputs[0].tensor_desc.HasAxis(::ml_drift::Axis::kBatch);
    const std::string coords = has_batch ? "X, Y, S, B" : "X, Y, S";
    std::string c = "MAIN_FUNCTION($0) {\n";
    if (has_batch) {
      c += "  int linear_xb = ucl::GetGlobalId<0>();\n";
      c += "  int X = linear_xb / args.dst.Batch();\n";
      c += "  int B = linear_xb % args.dst.Batch();\n";
    } else {
      c += "  int X = ucl::GetGlobalId<0>();\n";
    }
    c += "  int Y = ucl::GetGlobalId<1>();\n";
    c += "  int S = ucl::GetGlobalId<2>();\n";
    c += "  if (X >= args.dst.Width() || Y >= args.dst.Height() ||\n";
    c += "      S >= args.dst.Slices()) return;\n";
    c += "  float4 value = ucl::Convert<float4>(args.src.Read(" + coords +
         ")) * ucl::Init<float4>(args.alpha);\n";
    c += "  args.dst.Write(ucl::Convert<args.dst::type>(value), " + coords +
         ");\n";
    c += "}\n";
    op->code_ = std::move(c);
    return absl::OkStatus();
  }
};

// An operator that cannot be built, for example because it does not support
// the shape of its input.
class FailingBuildOp : public ::ml_drift::OpBase<FailingBuildOp> {
 public:
  absl::Status Build(::ml_drift::GpuModelBuilder& graph,
                     const std::vector<::ml_drift::TensorHandle>& inputs,
                     Attrs& attrs,
                     std::vector<::ml_drift::TensorHandle>& outputs) const {
    return absl::UnimplementedError("Rejected by the test.");
  }
};

// Reads `alpha` from the FlexBuffer map in the custom options of the node.
absl::StatusOr<::ml_drift::OpAttrs> ReadCustomScaleAttrs(
    absl::Span<const uint8_t> custom_options) {
  if (custom_options.empty()) {
    return absl::InvalidArgumentError("Missing custom options.");
  }
  // The bytes come from the model file, so check them before reading.
  if (!flexbuffers::VerifyBuffer(custom_options.data(),
                                 custom_options.size())) {
    return absl::InvalidArgumentError("Malformed custom options.");
  }
  const auto root =
      flexbuffers::GetRoot(custom_options.data(), custom_options.size());
  if (!root.IsMap()) {
    return absl::InvalidArgumentError("Custom options are not a map.");
  }
  const auto alpha = root.AsMap()["alpha"];
  if (!alpha.IsNumeric()) {
    return absl::InvalidArgumentError("Missing or non-numeric alpha.");
  }
  return ::ml_drift::OpAttrs{{"alpha", alpha.AsFloat()}};
}

// Builds a model with one custom `litert_custom_scale` node whose custom
// options are a FlexBuffer map holding `alpha`. Input and output are float32
// [1, h, w, c].
std::vector<uint8_t> CreateCustomScaleModel(
    int h, int w, int c, float alpha, const char* name = kCustomScaleName) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<tflite::OperatorCode>> opcodes = {
      tflite::CreateOperatorCode(
          builder, /*deprecated_builtin_code=*/tflite::BuiltinOperator_CUSTOM,
          builder.CreateString(name), /*version=*/1,
          /*builtin_code=*/tflite::BuiltinOperator_CUSTOM)};

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers = {
      tflite::CreateBuffer(builder)};  // Buffer 0 is empty.

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  tensors.push_back(tflite::CreateTensor(
      builder, builder.CreateVector<int32_t>({1, h, w, c}),
      tflite::TensorType_FLOAT32, /*buffer=*/0, builder.CreateString("input")));
  tensors.push_back(
      tflite::CreateTensor(builder, builder.CreateVector<int32_t>({1, h, w, c}),
                           tflite::TensorType_FLOAT32, /*buffer=*/0,
                           builder.CreateString("output")));

  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Float("alpha", alpha); });
  fbb.Finish();

  std::vector<flatbuffers::Offset<tflite::Operator>> operators = {
      tflite::CreateOperator(
          builder, /*opcode_index=*/0, builder.CreateVector<int32_t>({0}),
          builder.CreateVector<int32_t>({1}), tflite::BuiltinOptions_NONE,
          /*builtin_options=*/0, builder.CreateVector(fbb.GetBuffer()),
          tflite::CustomOptionsFormat_FLEXBUFFERS)};

  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs = {
      tflite::CreateSubGraph(builder, builder.CreateVector(tensors),
                             builder.CreateVector<int32_t>({0}),
                             builder.CreateVector<int32_t>({1}),
                             builder.CreateVector(operators),
                             builder.CreateString("main"))};

  builder.Finish(
      tflite::CreateModel(builder, TFLITE_SCHEMA_VERSION,
                          builder.CreateVector(opcodes),
                          builder.CreateVector(subgraphs),
                          builder.CreateString("Custom scale test model"),
                          builder.CreateVector(buffers)),
      tflite::ModelIdentifier());
  return std::vector<uint8_t>(builder.GetBufferPointer(),
                              builder.GetBufferPointer() + builder.GetSize());
}

constexpr int kHeight = 2;
constexpr int kWidth = 3;
constexpr int kChannels = 5;
constexpr float kModelAlpha = 2.5f;

// Creates an environment that carries `registry` (may be nullptr).
litert::Expected<litert::Environment> CreateEnvironment(
    const MlDriftCustomOpRegistry* registry) {
  std::vector<litert::EnvironmentOptions::Option> env_options;
  if (registry != nullptr) {
    env_options.push_back(
        {litert::EnvironmentOptions::Tag::kMlDriftCustomOpRegistry,
         static_cast<const void*>(registry)});
  }
  return litert::Environment::Create(litert::EnvironmentOptions(env_options));
}

// Compiles the model for the GPU. No GPU option is set apart from the
// precision. `env` has to outlive the returned model.
litert::Expected<litert::CompiledModel> Compile(
    litert::Environment& env, const std::vector<uint8_t>& model,
    bool use_fp32) {
  auto options = litert::Options::Create();
  if (!options) {
    return options.Error();
  }
  options->SetHardwareAccelerators(litert::HwAccelerators::kGpu);
  auto gpu_options = options->GetGpuOptions();
  if (!gpu_options) {
    return gpu_options.Error();
  }
  gpu_options->SetPrecision(use_fp32 ? litert::GpuOptions::Precision::kFp32
                                     : litert::GpuOptions::Precision::kFp16);
  return litert::CompiledModel::Create(
      env, litert::BufferRef<uint8_t>(model.data(), model.size()), *options);
}

// Returns whether the model compiles with `registry` (may be nullptr).
bool Compiles(const MlDriftCustomOpRegistry* registry,
              const std::vector<uint8_t>& model) {
  auto env = CreateEnvironment(registry);
  if (!env) {
    return false;
  }
  return Compile(*env, model, /*use_fp32=*/true).HasValue();
}

// Runs the model and expects `output == expected_alpha * input`.
void RunAndExpectScale(const MlDriftCustomOpRegistry& registry, bool use_fp32,
                       float expected_alpha,
                       const char* name = kCustomScaleName) {
  std::srand(0);
  std::vector<float> input(kHeight * kWidth * kChannels);
  for (float& v : input) {
    v = static_cast<float>(std::rand()) / RAND_MAX - 0.5f;
  }
  const std::vector<uint8_t> model =
      CreateCustomScaleModel(kHeight, kWidth, kChannels, kModelAlpha, name);

  auto env = CreateEnvironment(&registry);
  ASSERT_TRUE(env);
  auto compiled_model = Compile(*env, model, use_fp32);
  ASSERT_TRUE(compiled_model);

  auto input_buffers = compiled_model->CreateInputBuffers();
  ASSERT_TRUE(input_buffers);
  auto output_buffers = compiled_model->CreateOutputBuffers();
  ASSERT_TRUE(output_buffers);
  ASSERT_EQ(input_buffers->size(), 1);
  ASSERT_EQ(output_buffers->size(), 1);

  ASSERT_TRUE((*input_buffers)[0].Write<float>(absl::MakeConstSpan(input)));
  ASSERT_TRUE(compiled_model->Run(*input_buffers, *output_buffers));

  std::vector<float> actual(input.size());
  ASSERT_TRUE((*output_buffers)[0].Read<float>(absl::MakeSpan(actual)));

  const float tolerance = use_fp32 ? 1e-5f : 2e-3f;
  for (size_t i = 0; i < input.size(); ++i) {
    EXPECT_NEAR(actual[i], expected_alpha * input[i], tolerance)
        << "at index " << i;
  }
}

TEST(ReadCustomScaleAttrsTest, RejectsMalformedCustomOptions) {
  // Too short to be a FlexBuffer.
  const std::vector<uint8_t> truncated = {0x01};
  EXPECT_FALSE(ReadCustomScaleAttrs(truncated).ok());

  // A valid FlexBuffer whose root is not a map.
  flexbuffers::Builder not_a_map;
  not_a_map.Float(2.5f);
  not_a_map.Finish();
  EXPECT_FALSE(ReadCustomScaleAttrs(not_a_map.GetBuffer()).ok());

  // A map without `alpha`.
  flexbuffers::Builder no_alpha;
  no_alpha.Map([&]() { no_alpha.Float("beta", 2.5f); });
  no_alpha.Finish();
  EXPECT_FALSE(ReadCustomScaleAttrs(no_alpha.GetBuffer()).ok());

  // A map whose `alpha` is not a number.
  flexbuffers::Builder wrong_type;
  wrong_type.Map([&]() { wrong_type.String("alpha", "2.5"); });
  wrong_type.Finish();
  EXPECT_FALSE(ReadCustomScaleAttrs(wrong_type.GetBuffer()).ok());
}

TEST(ReadCustomScaleAttrsTest, ReadsAlpha) {
  flexbuffers::Builder fbb;
  fbb.Map([&]() { fbb.Float("alpha", 2.5f); });
  fbb.Finish();
  EXPECT_TRUE(ReadCustomScaleAttrs(fbb.GetBuffer()).ok());
}

TEST(MlDriftCustomOpRegistryGpuTest, RunsRegisteredOpFp32) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry
                  .Register<CustomScaleOp>(kCustomScaleName,
                                           {.read_attrs = ReadCustomScaleAttrs})
                  .ok());
  RunAndExpectScale(registry, /*use_fp32=*/true, kModelAlpha);
}

TEST(MlDriftCustomOpRegistryGpuTest, RunsRegisteredOpFp16) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry
                  .Register<CustomScaleOp>(kCustomScaleName,
                                           {.read_attrs = ReadCustomScaleAttrs})
                  .ok());
  RunAndExpectScale(registry, /*use_fp32=*/false, kModelAlpha);
}

TEST(MlDriftCustomOpRegistryGpuTest, UsesDefaultAttrsWithoutReader) {
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry.Register<CustomScaleOp>(kCustomScaleName).ok());
  // Nothing reads `alpha` from the model, so the op keeps its default of 1.
  RunAndExpectScale(registry, /*use_fp32=*/true, /*expected_alpha=*/1.0f);
}

// A registered operator may have the name of a built-in IR operation, here
// "reshape". It must run as the registered operator. Note that this test also
// passes without the name prefix that the bridge adds, so the prefix itself is
// covered by the bridge unit test.
TEST(MlDriftCustomOpRegistryGpuTest, RunsOpNamedLikeBuiltInIrOp) {
  constexpr char kName[] = "reshape";
  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(
      registry
          .Register<CustomScaleOp>(kName, {.read_attrs = ReadCustomScaleAttrs})
          .ok());
  RunAndExpectScale(registry, /*use_fp32=*/true, kModelAlpha, kName);
}

TEST(MlDriftCustomOpRegistryGpuTest, FailsWhenOpIsNotRegistered) {
  const std::vector<uint8_t> model =
      CreateCustomScaleModel(kHeight, kWidth, kChannels, kModelAlpha);

  MlDriftCustomOpRegistry registry;
  EXPECT_FALSE(Compiles(&registry, model));
  EXPECT_FALSE(Compiles(/*registry=*/nullptr, model));
}

TEST(MlDriftCustomOpRegistryGpuTest, FailsWhenAttrReaderFails) {
  const std::vector<uint8_t> model =
      CreateCustomScaleModel(kHeight, kWidth, kChannels, kModelAlpha);

  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(
      registry
          .Register<CustomScaleOp>(
              kCustomScaleName, {.read_attrs = [](absl::Span<const uint8_t>)
                                     -> absl::StatusOr<::ml_drift::OpAttrs> {
                return absl::InvalidArgumentError("Rejected by the test.");
              }})
          .ok());
  EXPECT_FALSE(Compiles(&registry, model));
}

TEST(MlDriftCustomOpRegistryGpuTest, FailsWhenBuildFails) {
  const std::vector<uint8_t> model =
      CreateCustomScaleModel(kHeight, kWidth, kChannels, kModelAlpha);

  MlDriftCustomOpRegistry registry;
  ASSERT_TRUE(registry.Register<FailingBuildOp>(kCustomScaleName).ok());
  EXPECT_FALSE(Compiles(&registry, model));
}

}  // namespace
}  // namespace litert::ml_drift
