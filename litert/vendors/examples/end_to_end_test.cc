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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/c/litert_common.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/cc/litert_api_types.h"
#include "litert/cc/litert_buffer_ref.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_model.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_runtime_options.h"
#include "litert/compiler/plugin/compiler_plugin.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/model/model_serialize.h"
#include "litert/test/common.h"
#include "litert/test/matchers.h"

namespace litert::example {
namespace {

using ::litert::testing::GetLiteRtPath;
using ::litert::testing::GetTestFilePath;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::FloatEq;
using ::testing::Pointwise;
using ::testing::SizeIs;

static constexpr absl::string_view kLibsPath = "vendors/examples";
static constexpr absl::string_view kModel = "one_mul.tflite";

TEST(ExampleEndToEndTest, JIT) {
  const auto libs_path = GetLiteRtPath(kLibsPath);
  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          libs_path,
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          libs_path,
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(litert::EnvironmentOptions(
                    absl::MakeConstSpan(environment_options))));
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto cm, CompiledModel::Create(env, GetTestFilePath(kModel),
                                     HwAccelerators::kNpu));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers,
                              cm.CreateInputBuffers(cm.DefaultSignatureKey()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffers,
                              cm.CreateOutputBuffers(cm.DefaultSignatureKey()));
  LITERT_ASSERT_OK(input_buffers[0].Write<float>({1.0f, 2.0f, 3.0f, 4.0f}));
  LITERT_ASSERT_OK(input_buffers[1].Write<float>({1.0f, 2.0f, 3.0f, 4.0f}));
  LITERT_ASSERT_OK(
      cm.Run(cm.DefaultSignatureKey(), input_buffers, output_buffers));
  std::vector<float> output(4);
  LITERT_ASSERT_OK(output_buffers[0].Read(absl::MakeSpan(output)));
  EXPECT_THAT(output, ElementsAre(1.0f, 4.0f, 9.0f, 16.0f));
}

TEST(ExampleEndToEndTest, JitHandleExecution) {
  const auto libs_path = GetLiteRtPath(kLibsPath);
  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          libs_path,
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          libs_path,
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(litert::EnvironmentOptions(
                    absl::MakeConstSpan(environment_options))));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto cm, CompiledModel::Create(env, GetTestFilePath(kModel),
                                     HwAccelerators::kNpu));
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers,
                              cm.CreateInputBuffers(cm.DefaultSignatureKey()));
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffers,
                              cm.CreateOutputBuffers(cm.DefaultSignatureKey()));
  LITERT_ASSERT_OK(input_buffers[0].Write<float>({2.0f, 2.0f, 2.0f, 2.0f}));
  LITERT_ASSERT_OK(input_buffers[1].Write<float>({1.0f, 2.0f, 3.0f, 4.0f}));
  LITERT_ASSERT_OK(
      cm.Run(cm.DefaultSignatureKey(), input_buffers, output_buffers));
  std::vector<float> output(4);
  LITERT_ASSERT_OK(output_buffers[0].Read(absl::MakeSpan(output)));
  EXPECT_THAT(output, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
}

// The models return x * y and the input y, or x * y twice.
TEST(ExampleEndToEndTest, JitTensorListedMoreThanOnce) {
  const auto libs_path = GetLiteRtPath(kLibsPath);
  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          libs_path,
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          libs_path,
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(litert::EnvironmentOptions(
                    absl::MakeConstSpan(environment_options))));

  const std::pair<absl::string_view, std::vector<float>> kModels[] = {
      {"passthrough_output_tensor.tflite", {10.0f, 20.0f}},
      {"duplicate_output_tensor.tflite", {10.0f, 40.0f}},
  };
  for (const auto& [model, second_output] : kModels) {
    SCOPED_TRACE(model);
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto cm, CompiledModel::Create(env, GetTestFilePath(model),
                                       HwAccelerators::kNpu));
    LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers, cm.CreateInputBuffers());
    LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffers, cm.CreateOutputBuffers());
    LITERT_ASSERT_OK(input_buffers[0].Write<float>({1.0f, 2.0f}));
    LITERT_ASSERT_OK(input_buffers[1].Write<float>({10.0f, 20.0f}));
    for (auto& output_buffer : output_buffers) {
      LITERT_ASSERT_OK(output_buffer.Write<float>({-1.0f, -1.0f}));
    }
    LITERT_ASSERT_OK(cm.Run(input_buffers, output_buffers));
    std::vector<float> output(2);
    LITERT_ASSERT_OK(output_buffers[0].Read(absl::MakeSpan(output)));
    EXPECT_THAT(output, ElementsAre(10.0f, 40.0f));
    LITERT_ASSERT_OK(output_buffers[1].Read(absl::MakeSpan(output)));
    EXPECT_THAT(output, ElementsAreArray(second_output));
  }
}

TEST(ExampleEndToEndTest, SelectedSignaturesWithMultiSubgraphModel) {
  const auto libs_path = GetLiteRtPath(kLibsPath);
  const std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          libs_path,
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          libs_path,
      },
  };
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto env, litert::Environment::Create(litert::EnvironmentOptions(
                    absl::MakeConstSpan(environment_options))));

  LiteRtModel raw_model = nullptr;
  LITERT_ASSERT_OK(LiteRtCreateModelFromFile(
      env.Get(), GetTestFilePath("cst_multi_subgraph.tflite").c_str(),
      &raw_model));
  char* signatures[] = {const_cast<char*>("sig_0"), const_cast<char*>("sig_1")};
  OwningBufferRef<uint8_t> serialized_model;
  auto [data, size, offset] = serialized_model.GetWeak();
  const LiteRtModelSerializationOptions serialization_options = {
      /*bytecode_alignment=*/64};
  LITERT_ASSERT_OK(LiteRtSerializeModelWithSignatures(
      raw_model, &data, &size, &offset, /*destroy_model=*/true, signatures,
      /*num_signatures=*/2, serialization_options));

  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  options.SetHardwareAccelerators(HwAccelerators::kNpu);
  LITERT_ASSERT_OK_AND_ASSIGN(auto& runtime_options,
                              options.GetRuntimeOptions());
  const StringView selected_signatures[] = {"sig_1"};
  LITERT_ASSERT_OK(runtime_options.SetSelectedSignatures(selected_signatures));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto cm, CompiledModel::Create(env, serialized_model, options));
  EXPECT_EQ(cm.GetNumSignatures(), 1);
  LITERT_ASSERT_OK_AND_ASSIGN(auto signature_keys, cm.GetSignatureKeys());
  EXPECT_THAT(signature_keys, ElementsAre("sig_1"));

  LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers,
                              cm.CreateInputBuffers("sig_1"));
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffers,
                              cm.CreateOutputBuffers("sig_1"));
  LITERT_ASSERT_OK(input_buffers[0].Write<float>({10.0f, 20.0f, 30.0f, 40.0f}));
  LITERT_ASSERT_OK(cm.Run("sig_1", input_buffers, output_buffers));
  std::vector<float> output(4);
  LITERT_ASSERT_OK(output_buffers[0].Read(absl::MakeSpan(output)));
  EXPECT_THAT(output, ElementsAre(10.0f, 40.0f, 90.0f, 160.0f));
}

class CompiledModelPeer : public CompiledModel {
 public:
  using CompiledModel::Create;
};

Expected<Environment> CreateExampleEnvironment(
    absl::string_view compiler_cache_dir = "") {
  const auto libs_path = GetLiteRtPath(kLibsPath);
  std::vector<litert::EnvironmentOptions::Option> environment_options = {
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          libs_path,
      },
      litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
          libs_path,
      },
  };
  if (!compiler_cache_dir.empty()) {
    environment_options.push_back(litert::EnvironmentOptions::Option{
        litert::EnvironmentOptions::Tag::kCompilerCacheDir,
        std::string(compiler_cache_dir)});
  }
  return litert::Environment::Create(
      litert::EnvironmentOptions(absl::MakeConstSpan(environment_options)));
}

// Adds a second signature, "unused", that aliases the first one, and returns
// the key of the first one.
std::string AddAliasSignature(LiteRtModelT& model) {
  LiteRtSignatureT& signature = *model.Signatures().front();
  std::vector<LiteRtTensor> inputs;
  std::vector<LiteRtTensor> outputs;
  for (size_t i = 0; i < signature.InputNames().size(); ++i) {
    inputs.push_back(signature.GetInputTensor(i));
  }
  for (size_t i = 0; i < signature.OutputNames().size(); ++i) {
    outputs.push_back(signature.GetOutputTensor(i));
  }
  std::string key(signature.Key());
  model.EmplaceSignature(&signature.GetSubgraph(), signature.InputNames(),
                         inputs, signature.OutputNames(), outputs, "unused");
  return key;
}

// JIT-compiles `model` for the example NPU with only `signature_key` selected.
Expected<CompiledModel> CompileWithSelectedSignature(
    const Environment& env, Model& model, absl::string_view signature_key) {
  LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
  options.SetHardwareAccelerators(HwAccelerators::kNpu | HwAccelerators::kCpu);
  LITERT_ASSIGN_OR_RETURN(auto& runtime_options, options.GetRuntimeOptions());
  const StringView selected[] = {signature_key};
  LITERT_RETURN_IF_ERROR(runtime_options.SetSelectedSignatures(selected));
  return CompiledModelPeer::Create(env, model.Get(), options);
}

// Dispatch ops are the only custom ops in the test models.
int NumDispatchOps(const LiteRtSubgraphT& subgraph) {
  return absl::c_count_if(subgraph.Ops(), [](const LiteRtOp op) {
    return op->OpCode() == kLiteRtOpCodeTflCustom;
  });
}

// 2x2 max pool with stride 2 of a 1x16x16x4 tensor, times `scale`.
std::vector<float> MaxPool2x2Times(const std::vector<float>& x, float scale) {
  constexpr int kH = 16, kW = 16, kC = 4;
  std::vector<float> result;
  for (int h = 0; h < kH / 2; ++h) {
    for (int w = 0; w < kW / 2; ++w) {
      for (int c = 0; c < kC; ++c) {
        float max = x[((2 * h) * kW + 2 * w) * kC + c];
        for (int dh = 0; dh < 2; ++dh) {
          for (int dw = 0; dw < 2; ++dw) {
            max = std::max(max, x[((2 * h + dh) * kW + 2 * w + dw) * kC + c]);
          }
        }
        result.push_back(max * scale);
      }
    }
  }
  return result;
}

// Runs `cm` on tfl_while_region.tflite twice, so that buffers are registered
// and released again: two iterations square x twice, then main multiplies by
// the original x.
void ExpectWhileModelRuns(CompiledModel& cm, absl::string_view signature_key) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers,
                              cm.CreateInputBuffers(signature_key));
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffers,
                              cm.CreateOutputBuffers(signature_key));
  ASSERT_THAT(input_buffers, SizeIs(2));
  LITERT_ASSERT_OK(input_buffers[0].Write<int32_t>({2}));
  LITERT_ASSERT_OK(input_buffers[1].Write<float>({1.0f, 2.0f, 3.0f, 4.0f}));
  for (int run = 0; run < 2; ++run) {
    LITERT_ASSERT_OK(cm.Run(signature_key, input_buffers, output_buffers));
    std::vector<float> output(4);
    LITERT_ASSERT_OK(output_buffers[0].Read(absl::MakeSpan(output)));
    EXPECT_THAT(output, ElementsAre(1.0f, 32.0f, 243.0f, 1024.0f));
  }
}

// main: WHILE(cond, body) -> MUL, with the MULs in main and in the WHILE body
// offloaded. With a signature selected, the body's dispatch op only runs if the
// body is made active. Input x feeds both the CPU WHILE and an offloaded MUL.
TEST(ExampleEndToEndTest, JitWithSignatureSelectionOnControlFlowModel) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateExampleEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto model,
      Model::CreateFromFile(env, GetTestFilePath("tfl_while_region.tflite")));
  LiteRtModelT& model_impl = *model.Get();
  ASSERT_EQ(model_impl.NumSubgraphs(), 3);
  const std::string signature_key = AddAliasSignature(model_impl);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto cm, CompileWithSelectedSignature(env, model, signature_key));

  ASSERT_EQ(model_impl.Signatures().size(), 1);
  EXPECT_EQ(model_impl.Signatures().front()->Key(), signature_key);
  ASSERT_EQ(model_impl.NumSubgraphs(), 3);
  EXPECT_EQ(NumDispatchOps(model_impl.Subgraph(0)), 1);
  EXPECT_EQ(NumDispatchOps(model_impl.Subgraph(2)), 1);
  ExpectWhileModelRuns(cm, signature_key);
}

// As above, but compiled ahead of time, so no compiler plugin runs.
TEST(ExampleEndToEndTest, AotWithSignatureSelectionOnControlFlowModel) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateExampleEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto source, internal::LoadModelFromFile(
                       GetTestFilePath("tfl_while_region.tflite")));
  const std::string libs_path = GetLiteRtPath(kLibsPath);
  const absl::string_view plugin_paths[] = {libs_path};
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto plugins, internal::CompilerPlugin::LoadPlugins(plugin_paths));
  ASSERT_THAT(plugins, SizeIs(1));
  internal::ApplyPluginsResult result;
  LITERT_ASSERT_OK(internal::ApplyPlugin(plugins.front(), *source,
                                         /*soc_model=*/"",
                                         /*subgraphs_to_partition=*/{},
                                         result));
  ASSERT_EQ(NumDispatchOps(source->Subgraph(2)), 1);
  const std::string signature_key(source->Signatures().front()->Key());
  LITERT_ASSERT_OK_AND_ASSIGN(auto serialized,
                              internal::SerializeModel(std::move(*source)));
  LITERT_ASSERT_OK_AND_ASSIGN(auto model,
                              Model::CreateFromBuffer(env, serialized));

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto cm, CompileWithSelectedSignature(env, model, signature_key));
  ExpectWhileModelRuns(cm, signature_key);
}

// As above, but JIT compiled twice with a compilation cache: the second
// compiled model is loaded from the cache.
TEST(ExampleEndToEndTest, CachedJitWithSignatureSelectionOnControlFlowModel) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto cache_dir,
                              ::litert::testing::UniqueTestDirectory::Create());
  LITERT_ASSERT_OK_AND_ASSIGN(auto env,
                              CreateExampleEnvironment(cache_dir.Str()));
  for (const bool cache_hit : {false, true}) {
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto model,
        Model::CreateFromFile(env, GetTestFilePath("tfl_while_region.tflite")));
    const std::string signature_key = AddAliasSignature(*model.Get());
    LITERT_ASSERT_OK_AND_ASSIGN(
        auto cm, CompileWithSelectedSignature(env, model, signature_key));
    // The compiler plugin, which partitions `model`, only runs on a miss.
    EXPECT_EQ(NumDispatchOps(model.Get()->Subgraph(0)), cache_hit ? 0 : 1);
    ASSERT_NO_FATAL_FAILURE(ExpectWhileModelRuns(cm, signature_key));
  }
}

// Runs `cm` on npu_call_region.tflite and checks that it computes
// MaxPool2x2Times(x, 0.5).
void ExpectNpuCallRegionModelRuns(CompiledModel& cm,
                                  absl::string_view signature_key) {
  std::vector<float> x(16 * 16 * 4);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = static_cast<float>((i * 53) % 97) - 40.0f;
  }
  const std::vector<float> y(8 * 8 * 4, 0.5f);
  LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers,
                              cm.CreateInputBuffers(signature_key));
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffers,
                              cm.CreateOutputBuffers(signature_key));
  ASSERT_THAT(input_buffers, SizeIs(2));
  LITERT_ASSERT_OK(input_buffers[0].Write<float>(absl::MakeConstSpan(x)));
  LITERT_ASSERT_OK(input_buffers[1].Write<float>(absl::MakeConstSpan(y)));
  LITERT_ASSERT_OK(cm.Run(signature_key, input_buffers, output_buffers));
  std::vector<float> output(y.size());
  LITERT_ASSERT_OK(output_buffers[0].Read(absl::MakeSpan(output)));
  EXPECT_THAT(output, Pointwise(FloatEq(), MaxPool2x2Times(x, 0.5f)));
}

// main: standard composite ("unsupported.composite") whose decomposition has
// 3 MULs. Example plugin's partition_v2 only selects "odml.rms_norm"
// composites, so it declines "unsupported.composite", LiteRT inlines it,
// partition_v2 runs a second time and selects the 3 MULs, and compile_v2
// compiles the resulting entry.
TEST(ExampleEndToEndTest, JitCompositeModelWithV2Plugin) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateExampleEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto model,
      Model::CreateFromFile(env,
                            GetTestFilePath("unsupported_composite.tflite")));
  LiteRtModelT& model_impl = *model.Get();
  ASSERT_EQ(model_impl.NumSubgraphs(), 2);

  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  options.SetHardwareAccelerators(HwAccelerators::kNpu | HwAccelerators::kCpu);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto cm, CompiledModelPeer::Create(env, model.Get(), options));

  EXPECT_EQ(model_impl.NumSubgraphs(), 1);
  ASSERT_THAT(model_impl.Subgraph(0).Ops(), SizeIs(1));
  EXPECT_EQ(model_impl.Subgraph(0).Ops().front()->OpCode(),
            kLiteRtOpCodeTflCustom);

  constexpr size_t kNumElements = 128 * 128;
  std::vector<float> arg0(kNumElements, 2.0f);
  std::vector<float> arg1(kNumElements, 3.0f);
  // Decomp computes: t0 = a0 * a1; t1 = a0 * t0; out = t0 * t1 = a0^3 * a1^2.
  const std::vector<float> expected(kNumElements, 72.0f);

  LITERT_ASSERT_OK_AND_ASSIGN(auto input_buffers, cm.CreateInputBuffers());
  LITERT_ASSERT_OK_AND_ASSIGN(auto output_buffers, cm.CreateOutputBuffers());
  ASSERT_THAT(input_buffers, SizeIs(2));
  LITERT_ASSERT_OK(input_buffers[0].Write<float>(absl::MakeConstSpan(arg0)));
  LITERT_ASSERT_OK(input_buffers[1].Write<float>(absl::MakeConstSpan(arg1)));
  LITERT_ASSERT_OK(cm.Run(input_buffers, output_buffers));
  std::vector<float> output(kNumElements);
  LITERT_ASSERT_OK(output_buffers[0].Read(absl::MakeSpan(output)));
  EXPECT_THAT(output, Pointwise(FloatEq(), expected));
}

// main: npu_call(body: REDUCE_WINDOW -> MUL). The example plugin implements
// compiler_plugin_compile_v2, so it is given the npu_call body with its
// REDUCE_WINDOW, but it cannot compile REDUCE_WINDOW: compilation fails after
// the model was partitioned. The compiled model must fall back to the original
// model and run it on CPU.
TEST(ExampleEndToEndTest, JitFallsBackToOriginalModelWhenCompilationFails) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateExampleEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto model,
      Model::CreateFromFile(env, GetTestFilePath("npu_call_region.tflite")));
  LiteRtModelT& model_impl = *model.Get();
  LITERT_ASSERT_OK_AND_ASSIGN(auto options, Options::Create());
  options.SetHardwareAccelerators(HwAccelerators::kNpu | HwAccelerators::kCpu);
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto cm, CompiledModelPeer::Create(env, model.Get(), options));

  // The caller-visible model was partitioned before compilation failed (the
  // npu_call became a dispatch op without byte code), so it only runs because
  // the compiled model fell back to the original model.
  EXPECT_EQ(NumDispatchOps(model_impl.Subgraph(0)), 1);
  ExpectNpuCallRegionModelRuns(cm, cm.DefaultSignatureKey());
}

// As above, with one of two signatures selected: the caller-visible model is
// pruned, so the fallback must prune a fresh copy of the original model too.
TEST(ExampleEndToEndTest,
     JitWithSignatureSelectionFallsBackWhenCompilationFails) {
  LITERT_ASSERT_OK_AND_ASSIGN(auto env, CreateExampleEnvironment());
  LITERT_ASSERT_OK_AND_ASSIGN(
      auto model,
      Model::CreateFromFile(env, GetTestFilePath("npu_call_region.tflite")));
  LiteRtModelT& model_impl = *model.Get();
  const std::string signature_key = AddAliasSignature(model_impl);

  LITERT_ASSERT_OK_AND_ASSIGN(
      auto cm, CompileWithSelectedSignature(env, model, signature_key));

  ASSERT_EQ(model_impl.Signatures().size(), 1);
  EXPECT_EQ(model_impl.Signatures().front()->Key(), signature_key);
  EXPECT_EQ(NumDispatchOps(model_impl.Subgraph(0)), 1);
  ExpectNpuCallRegionModelRuns(cm, signature_key);
}

}  // namespace
}  // namespace litert::example
