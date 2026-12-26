// Copyright 2025 Google LLC.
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
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/parse.h"  // from @com_google_absl
#include "absl/flags/reflection.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/ats/common.h"
#include "litert/ats/compile_fixture.h"
#include "litert/ats/configure.h"
#include "litert/ats/executor.h"
#include "litert/ats/inference_fixture.h"
#include "litert/ats/register.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/c/options/litert_gpu_options.h"
#include "litert/cc/internal/litert_detail.h"
#include "litert/cc/internal/litert_rng.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_apple_coreai_options.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "litert/cc/options/litert_samsung_options.h"
#include "litert/core/filesystem.h"
#include "litert/core/model/model.h"
#include "litert/core/model/model_load.h"
#include "litert/core/util/flatbuffer_tools.h"
#include "litert/test/common.h"
#include "litert/test/generators/common.h"
#include "litert/test/generators/generators.h"
#include "litert/test/generators/reference_evaluator.h"
#include "litert/test/simple_buffer.h"
#include "litert/tools/flags/vendors/apple_coreai_flags.h"
#include "tflite/schema/schema_generated.h"

// Simple validating logic for the registration of ATS tests. We cannot use
// gtest constructs for this.

namespace litert::testing {
namespace {

// Regression generator whose Reference() evaluates Graph() via
// ReferenceEvaluator, verifying that AtsInferenceTest runs custom references
// before NPU JIT mutates Graph() in-place into custom dispatch ops (opcode 32).
template <typename Rank, typename T, typename OpCode>
class GraphRefBinaryNoBroadcast : public BinaryNoBroadcast<Rank, T, OpCode> {
 public:
  using Base = BinaryNoBroadcast<Rank, T, OpCode>;
  using Ptr = std::unique_ptr<GraphRefBinaryNoBroadcast>;

  static constexpr absl::string_view Name() {
    return "GraphRefBinaryNoBroadcast";
  }

  template <typename Rng>
  static Expected<Ptr> Create(Rng& rng) {
    LITERT_ASSIGN_OR_RETURN(auto base, Base::Create(rng));
    return std::make_unique<GraphRefBinaryNoBroadcast>(std::move(*base));
  }

  explicit GraphRefBinaryNoBroadcast(Base&& base) : Base(std::move(base)) {}

  Expected<void> Reference(const VarBuffers& inputs,
                           VarBuffers& outputs) const override {
    return ReferenceEvaluator::Evaluate(this->Graph(), inputs, outputs);
  }
};

Expected<AtsConf> NpuInferenceOptions() {
  absl::FlagSaver saver;
  absl::SetFlag(&FLAGS_dispatch_dir, GetLiteRtPath("vendors/examples/"));
  absl::SetFlag(&FLAGS_plugin_dir, GetLiteRtPath("vendors/examples/"));
  absl::SetFlag(&FLAGS_backend, "npu");
  absl::SetFlag(&FLAGS_soc_manufacturer, "ExampleSocManufacturer");
  return AtsConf::ParseFlagsAndDoSetup();
}

Expected<AtsConf> CpuInferenceOptions() {
  absl::FlagSaver saver;
  absl::SetFlag(&FLAGS_backend, "cpu");
  return AtsConf::ParseFlagsAndDoSetup();
}

Expected<void> CheckGpuInferenceOptions() {
  struct PriorityCase {
    absl::string_view flag_value;
    LiteRtGpuPriority expected;
  };
  constexpr PriorityCase kCases[] = {
      {"default", kLiteRtGpuPriorityDefault},
      {"low", kLiteRtGpuPriorityLow},
      {"normal", kLiteRtGpuPriorityNormal},
      {"high", kLiteRtGpuPriorityHigh},
  };
  for (const auto& tc : kCases) {
    absl::FlagSaver saver;
    absl::SetFlag(&FLAGS_backend, "gpu");
    absl::SetFlag(&FLAGS_gpu_priority, std::string(tc.flag_value));
    LITERT_ASSIGN_OR_RETURN(auto conf, AtsConf::ParseFlagsAndDoSetup());
    LITERT_ASSIGN_OR_RETURN(auto opts, conf.CreateTargetOptions());
    LITERT_ASSIGN_OR_RETURN(auto& gpu_opts, opts.GetGpuOptions());
    LiteRtGpuPriority priority = kLiteRtGpuPriorityDefault;
    LITERT_RETURN_IF_ERROR(
        LrtGetGpuOptionsGpuPriority(&priority, gpu_opts.Get()));
    LITERT_ENSURE(priority == tc.expected,
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Unexpected GPU priority parsed from --gpu_priority.");
  }
  {
    absl::FlagSaver saver;
    absl::SetFlag(&FLAGS_backend, "gpu");
    absl::SetFlag(&FLAGS_gpu_priority, "invalid");
    auto conf = AtsConf::ParseFlagsAndDoSetup();
    LITERT_ENSURE(
        !conf.HasValue() &&
            conf.Error().Status() == kLiteRtStatusErrorInvalidArgument,
        Error(kLiteRtStatusErrorRuntimeFailure),
        "Expected invalid --gpu_priority to fail with InvalidArgument.");
  }
  return {};
}

Expected<AtsConf> CompileOptions(absl::string_view models_out) {
  absl::FlagSaver saver;
  absl::SetFlag(&FLAGS_dispatch_dir, GetLiteRtPath("vendors/examples/"));
  absl::SetFlag(&FLAGS_plugin_dir, GetLiteRtPath("vendors/examples/"));
  absl::SetFlag(&FLAGS_compile_mode, true);
  absl::SetFlag(&FLAGS_soc_manufacturer, "ExampleSocManufacturer");
  absl::SetFlag(&FLAGS_backend, "npu");
  absl::SetFlag(&FLAGS_models_out, std::string(models_out));
  return AtsConf::ParseFlagsAndDoSetup();
}

Expected<AtsConf> DumpModelsOnlyOptions(absl::string_view models_out) {
  absl::FlagSaver saver;
  absl::SetFlag(&FLAGS_dispatch_dir, "");
  absl::SetFlag(&FLAGS_plugin_dir, "");
  absl::SetFlag(&FLAGS_compile_mode, true);
  absl::SetFlag(&FLAGS_dump_models_only, true);
  absl::SetFlag(&FLAGS_backend, "npu");
  absl::SetFlag(&FLAGS_models_out, std::string(models_out));
  return AtsConf::ParseFlagsAndDoSetup();
}

class ScopedEnvVar {
 public:
  explicit ScopedEnvVar(std::string name) : name_(std::move(name)) {
    if (const char* prev = std::getenv(name_.c_str())) {
      prev_ = std::string(prev);
    }
  }
  ~ScopedEnvVar() {
    if (prev_.has_value()) {
      setenv(name_.c_str(), prev_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }
  void Set(const char* value) const {
    if (value == nullptr) {
      unsetenv(name_.c_str());
    } else {
      setenv(name_.c_str(), value, /*overwrite=*/1);
    }
  }

 private:
  std::string name_;
  std::optional<std::string> prev_;
};

Expected<void> CheckNpuDispatchEnvAndDumpFlags() {
  ScopedEnvVar runtime_dir("LITERT_RUNTIME_LIB_DIR");
  ScopedEnvVar dyld_dir("DYLD_LIBRARY_PATH");

  // 1. LITERT_RUNTIME_LIB_DIR takes precedence and skips leading/empty entries.
  {
    absl::FlagSaver saver;
    runtime_dir.Set(":/runtime_dir1:/runtime_dir2");
    dyld_dir.Set("/dyld_dir");
    absl::SetFlag(&FLAGS_backend, "npu");
    absl::SetFlag(&FLAGS_dispatch_dir, "");
    LITERT_ASSIGN_OR_RETURN(auto conf, AtsConf::ParseFlagsAndDoSetup());
    LITERT_ENSURE(conf.DispatchDir() == "/runtime_dir1",
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected first non-empty LITERT_RUNTIME_LIB_DIR entry.");
  }

  // 2. Empty LITERT_RUNTIME_LIB_DIR falls back to DYLD_LIBRARY_PATH.
  {
    absl::FlagSaver saver;
    runtime_dir.Set("");
    dyld_dir.Set(":/dyld_dir:/other_dir");
    absl::SetFlag(&FLAGS_backend, "npu");
    absl::SetFlag(&FLAGS_dispatch_dir, "");
    LITERT_ASSIGN_OR_RETURN(auto conf, AtsConf::ParseFlagsAndDoSetup());
    LITERT_ENSURE(conf.DispatchDir() == "/dyld_dir",
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected fallback to first non-empty DYLD_LIBRARY_PATH.");
  }

  // 3. Explicit --dispatch_dir overrides env vars.
  {
    absl::FlagSaver saver;
    runtime_dir.Set("/runtime_dir");
    dyld_dir.Set("/dyld_dir");
    absl::SetFlag(&FLAGS_backend, "npu");
    absl::SetFlag(&FLAGS_dispatch_dir, "/explicit_dir");
    LITERT_ASSIGN_OR_RETURN(auto conf, AtsConf::ParseFlagsAndDoSetup());
    LITERT_ENSURE(conf.DispatchDir() == "/explicit_dir",
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected explicit --dispatch_dir to override env vars.");
  }

  // 4. Env fallback is skipped in --compile_mode.
  {
    absl::FlagSaver saver;
    runtime_dir.Set("/runtime_dir");
    dyld_dir.Set("/dyld_dir");
    absl::SetFlag(&FLAGS_backend, "npu");
    absl::SetFlag(&FLAGS_dispatch_dir, "");
    absl::SetFlag(&FLAGS_plugin_dir, GetLiteRtPath("vendors/examples/"));
    absl::SetFlag(&FLAGS_soc_manufacturer, "ExampleSocManufacturer");
    absl::SetFlag(&FLAGS_compile_mode, true);
    LITERT_ASSIGN_OR_RETURN(auto conf, AtsConf::ParseFlagsAndDoSetup());
    LITERT_ENSURE(conf.DispatchDir().empty(),
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected --compile_mode to skip NPU env dispatch fallback.");
  }

  // 5. Standalone --dump_models_only (without --compile_mode) enables
  // CompileMode(), skips plugin loading & env fallback, and skips CSV output.
  {
    LITERT_ASSIGN_OR_RETURN(auto tmp_dir, UniqueTestDirectory::Create());
    const std::string csv_path = internal::Join({tmp_dir.Str(), "unused.csv"});
    absl::FlagSaver saver;
    runtime_dir.Set("/runtime_dir");
    dyld_dir.Set("/dyld_dir");
    absl::SetFlag(&FLAGS_backend, "npu");
    absl::SetFlag(&FLAGS_dispatch_dir, "");
    absl::SetFlag(&FLAGS_plugin_dir, "");
    absl::SetFlag(&FLAGS_compile_mode, false);
    absl::SetFlag(&FLAGS_dump_models_only, true);
    absl::SetFlag(&FLAGS_models_out, tmp_dir.Str());
    absl::SetFlag(&FLAGS_csv, csv_path);
    LITERT_ASSIGN_OR_RETURN(auto conf, AtsConf::ParseFlagsAndDoSetup());
    LITERT_ENSURE(conf.CompileMode() && conf.DumpModelsOnly() &&
                      !conf.Plugin().has_value() && conf.DispatchDir().empty(),
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Unexpected standalone --dump_models_only configuration.");
    AtsCompileTest::Capture empty_cap;
    conf.Csv(empty_cap);
    LITERT_ENSURE(!internal::Exists(csv_path),
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected --dump_models_only to skip CSV output.");
  }

  // 6. --dump_models_only requires --models_out.
  {
    absl::FlagSaver saver;
    absl::SetFlag(&FLAGS_backend, "npu");
    absl::SetFlag(&FLAGS_dump_models_only, true);
    absl::SetFlag(&FLAGS_models_out, "");
    auto conf = AtsConf::ParseFlagsAndDoSetup();
    LITERT_ENSURE(!conf.HasValue() && conf.Error().Status() ==
                                          kLiteRtStatusErrorInvalidArgument,
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected --dump_models_only without --models_out to fail.");
  }

  return {};
}

Expected<void> CheckAppleCoreAiOptions() {
  absl::FlagSaver saver;
  absl::SetFlag(&FLAGS_backend, "npu");
  absl::SetFlag(
      &FLAGS_apple_coreai_compute_unit,
      litert::apple_coreai::AppleCoreAiOptions::ComputeUnit::kNeuralEngine);
  LITERT_ASSIGN_OR_RETURN(auto conf, AtsConf::ParseFlagsAndDoSetup());
  LITERT_ASSIGN_OR_RETURN(auto opts, conf.CreateTargetOptions());
  LITERT_ASSIGN_OR_RETURN(
      auto& coreai_opts,
      opts.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
  LITERT_ASSIGN_OR_RETURN(auto compute_unit, coreai_opts.GetComputeUnit());
  LITERT_ENSURE(
      compute_unit ==
          litert::apple_coreai::AppleCoreAiOptions::ComputeUnit::kNeuralEngine,
      Error(kLiteRtStatusErrorRuntimeFailure),
      "Unexpected Apple CoreAI compute unit parsed from "
      "--apple_coreai_compute_unit.");
  return {};
}

Expected<void> CheckSamsungSocModelDefault() {
  absl::FlagSaver saver;
  absl::SetFlag(&FLAGS_backend, "npu");
  absl::SetFlag(&FLAGS_soc_model, "E9955");
  LITERT_ASSIGN_OR_RETURN(auto conf, AtsConf::ParseFlagsAndDoSetup());
  LITERT_ASSIGN_OR_RETURN(auto opts, conf.CreateTargetOptions());
  LITERT_ASSIGN_OR_RETURN(auto& samsung_opts,
                          opts.GetOptions<litert::samsung::SamsungOptions>());
  LITERT_ASSIGN_OR_RETURN(auto soc_model, samsung_opts.GetSocModel());
  LITERT_ENSURE(
      absl::string_view(soc_model).empty(),
      Error(kLiteRtStatusErrorRuntimeFailure),
      "Expected unset --samsung_soc_model to leave SamsungOptions SoC model "
      "empty so --soc_model takes effect.");
  return {};
}

Expected<AtsConf> AotNpuInferenceOptions(absl::string_view aot_models_dir) {
  absl::FlagSaver saver;
  absl::SetFlag(&FLAGS_dispatch_dir, GetLiteRtPath("vendors/examples/"));
  absl::SetFlag(&FLAGS_plugin_dir, "");
  absl::SetFlag(&FLAGS_backend, "npu");
  absl::SetFlag(&FLAGS_aot_models_dir, std::string(aot_models_dir));
  return AtsConf::ParseFlagsAndDoSetup();
}

Expected<void> CheckExtraModelBoundedInputs() {
  auto model = std::make_unique<LiteRtModelT>();
  auto& sg = model->EmplaceSubgraph();
  auto add_tensor = [&](LiteRtElementType type,
                        std::initializer_list<int32_t> dims) -> LiteRtTensorT& {
    auto& t = sg.EmplaceTensor();
    t.SetType(MakeRankedTensorType(type, dims));
    return t;
  };
  auto add_op = [&](LiteRtOpCode code,
                    std::initializer_list<LiteRtTensorT*> ins,
                    LiteRtTensorT& out) -> LiteRtOpT& {
    auto& op = sg.EmplaceOp();
    op.SetOpCode(code);
    for (auto* in : ins) internal::AttachInput(in, op);
    internal::AttachOutput(&out, op);
    return op;
  };

  // Input 0: INT32 token_ids -> EmbeddingLookup (vocab_size=17).
  auto& token_ids = add_tensor(kLiteRtElementTypeInt32, {64});
  auto& emb_out = add_tensor(kLiteRtElementTypeFloat32, {64, 16});
  add_op(kLiteRtOpCodeTflEmbeddingLookup,
         {&token_ids, &add_tensor(kLiteRtElementTypeFloat32, {17, 16})},
         emb_out);

  // Input 1: INT64 gather_ids -> Cast -> Reshape -> Gather (axis=1, dim=23).
  auto& gather_ids = add_tensor(kLiteRtElementTypeInt64, {8, 8});
  auto& cast_out = add_tensor(kLiteRtElementTypeInt32, {8, 8});
  auto& reshape_out = add_tensor(kLiteRtElementTypeInt32, {64});
  auto& gather_out = add_tensor(kLiteRtElementTypeFloat32, {5, 64, 16});
  add_op(kLiteRtOpCodeTflCast, {&gather_ids}, cast_out);
  add_op(kLiteRtOpCodeTflReshape, {&cast_out}, reshape_out);
  auto& gather_op = add_op(
      kLiteRtOpCodeTflGather,
      {&add_tensor(kLiteRtElementTypeFloat32, {5, 23, 16}), &reshape_out},
      gather_out);
  internal::TflOptions gather_opts;
  gather_opts.type = tflite::BuiltinOptions_GatherOptions;
  gather_opts.Set(tflite::GatherOptionsT{{}, /*axis=*/1});
  internal::SetTflOptions(gather_op, std::move(gather_opts));

  // Input 2: INT64 attention_mask with dynamic batch dim {-1, 64} ->
  // Cast(FLOAT32) (resolved to {1, 64} and fallback to [0, 2)).
  auto& attention_mask = add_tensor(kLiteRtElementTypeInt64, {-1, 64});
  auto& mask_out = add_tensor(kLiteRtElementTypeFloat32, {-1, 64});
  add_op(kLiteRtOpCodeTflCast, {&attention_mask}, mask_out);

  sg.Inputs() = {&token_ids, &gather_ids, &attention_mask};
  sg.Outputs() = {&emb_out, &gather_out, &mask_out};

  ExtraModel extra_model(std::move(model));
  DefaultDevice device(42);
  RandomTensorDataBuilder data_builder;
  LITERT_ASSIGN_OR_RETURN(auto inputs,
                          extra_model.MakeInputs(device, data_builder));
  auto in_bounds = [](auto span, int64_t upper) {
    return std::all_of(span.begin(), span.end(),
                       [upper](auto v) { return v >= 0 && v < upper; });
  };
  LITERT_ENSURE(inputs.size() == 3 && inputs[2].Span<int64_t>().size() == 64 &&
                    in_bounds(inputs[0].Span<int32_t>(), 17) &&
                    in_bounds(inputs[1].Span<int64_t>(), 23) &&
                    in_bounds(inputs[2].Span<int64_t>(), 2),
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Out-of-bounds generated integer input.");
  return {};
}

Expected<void> CheckResolveRelativeDir() {
  LITERT_ENSURE(
      ResolveRelativeDir(".", "C:\\temp\\test123") == "C:\\temp\\test123",
      Error(kLiteRtStatusErrorRuntimeFailure),
      "Expected '.' to resolve to base_dir.");
  LITERT_ENSURE(ResolveRelativeDir("", "C:\\temp\\test123").empty(),
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected empty dir to stay empty.");
  LITERT_ENSURE(ResolveRelativeDir("C:\\abs\\path", "C:\\temp\\test123") ==
                    "C:\\abs\\path",
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected Windows drive-letter path to stay unchanged.");
  LITERT_ENSURE(
      ResolveRelativeDir("c:\\abs\\path", "C:\\temp\\test123") ==
          "c:\\abs\\path",
      Error(kLiteRtStatusErrorRuntimeFailure),
      "Expected lowercase Windows drive-letter path to stay unchanged.");
  LITERT_ENSURE(ResolveRelativeDir("\\abs\\path", "C:\\temp\\test123") ==
                    "\\abs\\path",
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected Windows drive-rooted path to stay unchanged.");
  LITERT_ENSURE(ResolveRelativeDir("/abs/path", "/base") == "/abs/path",
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected POSIX absolute path to stay unchanged.");
  LITERT_ENSURE(ResolveRelativeDir("\\\\server\\share", "C:\\temp\\test123") ==
                    "\\\\server\\share",
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected Windows UNC path to stay unchanged.");
  LITERT_ENSURE(
      ResolveRelativeDir("libs", "") == "libs",
      Error(kLiteRtStatusErrorRuntimeFailure),
      "Expected non-empty dir with empty base_dir to stay unchanged.");
  LITERT_ENSURE(ResolveRelativeDir("C:rel", "C:\\temp\\test123") == "C:rel",
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected Windows drive-relative path to stay unchanged.");
  LITERT_ENSURE(
      ResolveRelativeDir("c:rel", "C:\\temp\\test123") == "c:rel",
      Error(kLiteRtStatusErrorRuntimeFailure),
      "Expected lowercase Windows drive-relative path to stay unchanged.");
  LITERT_ENSURE(ResolveRelativeDir("1:foo", "/base") == "/base/1:foo",
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected non-alpha colon prefix to be treated as relative.");
  LITERT_ENSURE(
      ResolveRelativeDir("a", "/base") == "/base/a",
      Error(kLiteRtStatusErrorRuntimeFailure),
      "Expected single-character relative path to join onto base_dir.");
  LITERT_ENSURE(ResolveRelativeDir("libs", "/base") == "/base/libs",
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected relative subdirectory to join onto base_dir.");
  LITERT_ENSURE(
      ResolveRelativeDir("libs", "/base/") == "/base/libs",
      Error(kLiteRtStatusErrorRuntimeFailure),
      "Expected trailing separator on base_dir to normalize on join.");
  return {};
}

Expected<void> CheckAts() {
  LITERT_RETURN_IF_ERROR(CheckGpuInferenceOptions());
  LITERT_RETURN_IF_ERROR(CheckResolveRelativeDir());
  LITERT_RETURN_IF_ERROR(CheckNpuDispatchEnvAndDumpFlags());
  LITERT_RETURN_IF_ERROR(CheckAppleCoreAiOptions());
  LITERT_RETURN_IF_ERROR(CheckSamsungSocModelDefault());
  LITERT_RETURN_IF_ERROR(CheckExtraModelBoundedInputs());

  absl::SetFlag(&FLAGS_extra_models, {GetLiteRtPath("test/testdata/")});

  LITERT_ASSIGN_OR_RETURN(auto dir, UniqueTestDirectory::Create());
  LITERT_ASSIGN_OR_RETURN(auto dump_dir, UniqueTestDirectory::Create());

  size_t test_id = 0;

  AtsInferenceTest::Capture i_cap;
  AtsCompileTest::Capture c_cap;

  LITERT_ASSIGN_OR_RETURN(auto cpu_inference_options, CpuInferenceOptions());
  LITERT_ASSIGN_OR_RETURN(auto compile_options, CompileOptions(dir.Str()));
  LITERT_ASSIGN_OR_RETURN(auto dump_options,
                          DumpModelsOnlyOptions(dump_dir.Str()));
  LITERT_ENSURE(dump_options.CompileMode() && dump_options.DumpModelsOnly() &&
                    !dump_options.Plugin().has_value(),
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Expected dump_models_only to skip C++ compiler plugin load.");
  LITERT_ASSIGN_OR_RETURN(auto npu_inference_options, NpuInferenceOptions());
  LITERT_ASSIGN_OR_RETURN(auto aot_npu_inference_options,
                          AotNpuInferenceOptions(dir.Str()));

  // Compile first so GTest registers and runs the CoreSingleOp_compile_*
  // suite before CoreSingleOp_inference_* suites that load its output.
  const size_t compile_test_id = test_id;
  {
    RegisterCombinations<AtsCompileTest, BinaryNoBroadcast, SizeListC<1>,
                         TypeList<float>, OpCodeListC<kLiteRtOpCodeTflSub>>(
        /*iters=*/1, test_id, compile_options, c_cap);
  }
  {
    size_t dump_test_id = compile_test_id;
    RegisterCombinations<AtsCompileTest, BinaryNoBroadcast, SizeListC<1>,
                         TypeList<float>, OpCodeListC<kLiteRtOpCodeTflSub>>(
        /*iters=*/1, dump_test_id, dump_options, c_cap);
  }

  // CPU
  {
    RegisterExtraModels<AtsInferenceTest>(test_id, cpu_inference_options,
                                          i_cap);
    RegisterCombinations<AtsInferenceTest, BinaryNoBroadcast, SizeListC<2>,
                         TypeList<float, int32_t>,
                         OpCodeListC<kLiteRtOpCodeTflAdd>>(
        /*iters=*/1, test_id, cpu_inference_options, i_cap);
    RegisterCombinations<AtsInferenceTest, BinaryNoBroadcast, SizeListC<1>,
                         TypeList<float>,
                         OpCodeListC<kLiteRtOpCodeTflSub, kLiteRtOpCodeTflAdd>>(
        /*iters=*/1, test_id, cpu_inference_options, i_cap);
  }

  // NPU (JIT + Mode 3 AOT Inference)

  {
    RegisterCombinations<AtsInferenceTest, BinaryNoBroadcast, SizeListC<1>,
                         TypeList<float>, OpCodeListC<kLiteRtOpCodeTflSub>>(
        /*iters=*/1, test_id, npu_inference_options, i_cap);
    RegisterCombinations<AtsInferenceTest, GraphRefBinaryNoBroadcast,
                         SizeListC<1>, TypeList<float>,
                         OpCodeListC<kLiteRtOpCodeTflSub>>(
        /*iters=*/1, test_id, npu_inference_options, i_cap);
  }
  {
    size_t aot_test_id = compile_test_id;
    RegisterCombinations<AtsInferenceTest, BinaryNoBroadcast, SizeListC<1>,
                         TypeList<float>, OpCodeListC<kLiteRtOpCodeTflSub>>(
        /*iters=*/1, aot_test_id, aot_npu_inference_options, i_cap);
  }

  const auto* ut = ::testing::UnitTest::GetInstance();
  // Note: the dump_models_only and Mode 3 AOT inference tests each use a
  // distinct AtsConf pointer, so they register distinct TestGroups (+2).
  LITERT_ENSURE((ut->total_test_count() == test_id + 2),
                Error(kLiteRtStatusErrorRuntimeFailure),
                "Unexpected number of tests.");

  GTEST_FLAG_SET(shuffle, false);
  LITERT_ENSURE(!RUN_ALL_TESTS(), Error(kLiteRtStatusErrorRuntimeFailure),
                "Failed to run all tests.");

  // Check inference capture.
  {
    const auto num_extra_models = std::count_if(
        i_cap.Rows().begin(), i_cap.Rows().end(), [](const auto& row) {
          return row.numerics.reference_type == ReferenceType::kCpu;
        });

    const auto num_precompiled =
        std::count_if(i_cap.Rows().begin(), i_cap.Rows().end(),
                      [](const auto& row) { return row.model.precompiled; });

    const auto num_fully_compiled = std::count_if(
        i_cap.Rows().begin(), i_cap.Rows().end(), [](const auto& row) {
          return row.compilation.status == CompilationStatus::kFullyCompiled;
        });

    const auto num_skipped = std::count_if(
        i_cap.Rows().begin(), i_cap.Rows().end(),
        [](const auto& row) { return row.run.status == RunStatus::kSkipped; });

    const auto i_cap_ok = std::all_of(
        i_cap.Rows().begin(), i_cap.Rows().end(),
        [](const auto& row) { return row.run.status != RunStatus::kError; });

    LITERT_ENSURE(i_cap_ok && i_cap.Rows().size() == test_id &&
                      num_extra_models == 2 && num_precompiled == 1 &&
                      num_fully_compiled == 3 && num_skipped == 1,
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Status capture contains errors.");
  }

  // Check compile capture.
  {
    const auto num_compiled = std::count_if(
        c_cap.Rows().begin(), c_cap.Rows().end(), [](const auto& row) {
          return row.compilation_detail.status ==
                 CompilationStatus::kFullyCompiled;
        });
    const auto num_not_requested = std::count_if(
        c_cap.Rows().begin(), c_cap.Rows().end(), [](const auto& row) {
          return row.compilation_detail.status ==
                 CompilationStatus::kNotRequested;
        });

    LITERT_ENSURE(
        c_cap.Rows().size() == 2 && num_compiled == 1 && num_not_requested == 1,
        Error(kLiteRtStatusErrorRuntimeFailure),
        "Unexpected compile capture statuses.");
  }

  // Check dump_models_only emitted an uncompiled .tflite without a plugin.
  {
    LITERT_ASSIGN_OR_RETURN(auto dumped_files,
                            internal::ListDir(dump_dir.Str()));
    LITERT_ENSURE(
        dumped_files.size() == 1 && EndsWith(dumped_files.front(), ".tflite"),
        Error(kLiteRtStatusErrorRuntimeFailure),
        "Expected one dumped .tflite file from dump_models_only.");
    LITERT_ASSIGN_OR_RETURN(auto out_files, internal::ListDir(dir.Str()));
    auto basename = [](absl::string_view path) {
      const size_t pos = path.rfind('/');
      return pos == absl::string_view::npos ? path : path.substr(pos + 1);
    };
    LITERT_ENSURE(out_files.size() == 1 && basename(dumped_files.front()) ==
                                               basename(out_files.front()),
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected dumped filename to match compiled report_id.");
    LITERT_ASSIGN_OR_RETURN(auto dumped_model,
                            internal::LoadModelFromFile(dumped_files.front()));
    LITERT_ENSURE(!internal::HasAnyCompiled(*dumped_model),
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected dumped model to remain uncompiled.");
  }

  i_cap.Print(std::cerr);
  i_cap.Csv(std::cerr);
  c_cap.Print(std::cerr);
  c_cap.Csv(std::cerr);

  // Check post-test saved models.
  {
    LITERT_ASSIGN_OR_RETURN(auto out_files, internal::ListDir(dir.Str()));
    LITERT_ENSURE(out_files.size() == 1,
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Unexpected number of output files.");

    const auto& out_file = out_files.front();
    LITERT_ENSURE(EndsWith(out_file, ".tflite"),
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Unexpected output file name.");

    // Check compiled file can be ran.
    LITERT_ASSIGN_OR_RETURN(auto model, internal::LoadModelFromFile(out_file));
    LITERT_ENSURE(internal::IsFullyCompiled(*model),
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Model is not fully compiled.")

    LITERT_ASSIGN_OR_RETURN(auto exec,
                            NpuCompiledModelExecutor::Create(
                                *model, npu_inference_options.TargetOptions(),
                                npu_inference_options.GetEnvironment()));
    const auto& subgraph = *model->Subgraphs()[0];
    LITERT_ASSIGN_OR_RETURN(
        auto inputs, SimpleBuffer::LikeSignature(subgraph.Inputs().begin(),
                                                 subgraph.Inputs().end()));
    LITERT_RETURN_IF_ERROR(exec.Run(inputs));
    LITERT_ENSURE(!aot_npu_inference_options.LoadAotModel("nonexistent_model"),
                  Error(kLiteRtStatusErrorRuntimeFailure),
                  "Expected error loading nonexistent AOT model.");
    const auto out_basename = [&out_file]() -> absl::string_view {
      const size_t pos = out_file.find_last_of("/\\");
      return pos == std::string::npos
                 ? absl::string_view(out_file)
                 : absl::string_view(out_file).substr(pos + 1);
    }();
    LITERT_ASSIGN_OR_RETURN(
        auto win_path_model,
        aot_npu_inference_options.LoadAotModel(
            std::string("C:\\temp\\aiedge_shared_models\\") +
            std::string(out_basename)));
    LITERT_ENSURE(
        internal::IsFullyCompiled(*win_path_model),
        Error(kLiteRtStatusErrorRuntimeFailure),
        "Expected Windows-path report_id to load compiled AOT model.");
  }

  return {};
}

}  // namespace
}  // namespace litert::testing

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  absl::ParseCommandLine(argc, argv);
  auto res = litert::testing::CheckAts();
  return !res;
}
