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

#include "litert/ats/configure.h"

#include <algorithm>
#include <chrono>  // NOLINT
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <regex>  // NOLINT
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/numbers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_replace.h"  // from @com_google_absl
#include "absl/strings/str_split.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/ats/common.h"
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_common.h"
#include "litert/c/options/litert_cpu_options.h"
#include "litert/cc/internal/litert_detail.h"
#include "litert/cc/litert_common.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_environment_options.h"
#include "litert/cc/litert_expected.h"
#include "litert/cc/litert_macros.h"
#include "litert/cc/litert_options.h"
#include "litert/cc/options/litert_apple_coreai_options.h"
#include "litert/cc/options/litert_arm_vulkan_ml_options.h"
#include "litert/cc/options/litert_gpu_options.h"
#include "litert/cc/options/litert_mediatek_options.h"
#include "litert/cc/options/litert_qualcomm_options.h"
#include "litert/cc/options/litert_samsung_options.h"
#include "litert/compiler/plugin/compiler_plugin.h"
#include "litert/core/filesystem.h"
#include "litert/core/model/model_load.h"
#include "litert/tools/flags/vendors/apple_coreai_flags.h"
#include "litert/tools/flags/vendors/arm_vulkan_ml_flags.h"
#include "litert/tools/flags/vendors/mediatek_flags.h"
#include "litert/tools/flags/vendors/qualcomm_flags.h"
#include "litert/tools/flags/vendors/samsung_flags.h"

ABSL_FLAG(std::optional<int>, data_seed, std::nullopt,
          "Seed for the buffer data generation.");

ABSL_FLAG(std::vector<std::string>, seeds, std::vector<std::string>({}),
          "Comma-separated test-generator/seed pairings in the form "
          "<generator_name>:<seed>. This seed will be "
          "used to generator the randomized parameters for all invocations of "
          "the respective test-generator.");

ABSL_FLAG(bool, quiet, false, "Minimize logging.");

ABSL_FLAG(std::string, backend, "cpu",
          "Which backend to use as the \"actual\".");

ABSL_FLAG(bool, cpu_hint_fully_delegated, true,
          "Whether to hint at fully delegating to a single delegate for CPU.");

ABSL_FLAG(bool, enable_ynnpack, false,
          "Whether to enable the YNNPACK CPU backend.");

ABSL_FLAG(bool, gpu_use_ir_model, true,
          "Whether to use the IR model for the GPU accelerator.");

ABSL_FLAG(std::string, gpu_priority, "default",
          "GPU priority when --backend=gpu. One of: default, low, normal, "
          "high.");

ABSL_FLAG(std::string, cpu_kernel_mode, "delegate",
          "CPU kernel mode for the \"actual\" backend when --backend=cpu. One "
          "of: delegate (XNNPACK, default), builtin (TFLite builtin kernels "
          "without delegates) or reference (TFLite reference kernels). The "
          "reference backend always uses the default mode.");

ABSL_FLAG(std::string, dispatch_dir, "",
          "Path to directory containing the dispatch library. Only relevant "
          "for NPU.");

ABSL_FLAG(std::string, plugin_dir, "",
          "Path to directory containing the compiler plugin library. Only "
          "relevant for NPU.");

ABSL_FLAG(
    std::vector<std::string>, dont_register, std::vector<std::string>{},
    "Regex for test selection. This is a negative search match; if the pattern "
    "can be found anywhere in the test name, the test is registered in GTest "
    "and marked SKIPPED so coverage stats remain complete.");

ABSL_FLAG(std::vector<std::string>, do_register, std::vector<std::string>{},
          "Regex for test selection. This is a positive search match; only "
          "tests matching at least one pattern are registered (non-matching "
          "tests are omitted from registration). "
          "This has lower priority over the dont_register filter.");

ABSL_FLAG(
    bool, f16_range_for_f32, false,
    "If true, will generate values f16 values stored as f32 for f32 tensors.");

ABSL_FLAG(std::vector<std::string>, extra_models, {},
          "Optional list of directories, or model files to add to the test.");

ABSL_FLAG(size_t, iters_per_test, 1, "Number of iterations per test.");

ABSL_FLAG(
    int, warmup_runs, -1,
    "Number of warmup runs before benchmark timing. If -1, automatically "
    "determined (GPU gets 3 for multi-iteration runs; CPU and NPU get 0).");

ABSL_FLAG(int64_t, max_ms_per_test, -1,
          "Maximum time in milliseconds to run each test, -1 means no limit "
          "and a default will be provided.");

ABSL_FLAG(bool, fail_on_timeout, false,
          "Whether to fail a test if it times out.");

ABSL_FLAG(std::string, csv, "",
          "If specified, a CSV file will be written to this path containing "
          "the results of the test run.");

ABSL_FLAG(bool, dump_report, false,
          "Whether to dump the report to the user after completion.");

ABSL_FLAG(bool, compile_mode, false,
          "Enable the AOT compilation flow. Uses the same input and generated "
          "models, but only runs the AOT (apply plugin) flow. Resulting "
          "artifacts can be saved via the `models_out` flag.");

ABSL_FLAG(bool, dump_models_only, false,
          "Serialize the registered uncompiled .tflite models to "
          "`--models_out` without loading a C++ compiler plugin. Intended for "
          "external (e.g. Python) AOT compiler drivers.");

ABSL_FLAG(std::string, models_out, "",
          "Where to save any side effect model artifacts.");

ABSL_FLAG(std::string, aot_models_dir, "",
          "Directory containing pre-compiled AOT .tflite models to execute on "
          "device.");

ABSL_FLAG(int32_t, limit, -1,
          "Limit the number of tests registered. -1 means no limit.");

ABSL_FLAG(std::string, soc_manufacturer, "",
          "The SOC manufacturer to target for compilation. Only relevant for "
          "NPU compilation.");

ABSL_FLAG(std::string, soc_model, "",
          "The SOC model to target for compilation. Only relevant for "
          "NPU compilation.");

namespace litert::test {

class GpuOptionsTestPeer {
 public:
  static LiteRtStatus SetUseIrModel(GpuOptions& options, bool use_ir_model) {
    return options.SetUseIrModel(use_ir_model);
  }
};

}  // namespace litert::test

namespace litert::testing {

namespace {

using ::litert::arm_vulkan_ml::UpdateArmVulkanMLOptionsFromFlags;
using litert::samsung::UpdateSamsungOptionsFromFlags;
using mediatek::UpdateMediatekOptionsFromFlags;
using qualcomm::UpdateQualcommOptionsFromFlags;

std::string FirstPathEntryFromEnv(const char* env_var) {
  const char* value = std::getenv(env_var);
  if (value == nullptr) {
    return "";
  }
  auto entries = absl::StrSplit(value, ':', absl::SkipEmpty());
  auto it = entries.begin();
  return it != entries.end() ? std::string(*it) : "";
}

Expected<AtsConf::SeedMap> ParseParamSeedMap() {
  const auto seed_flags = absl::GetFlag(FLAGS_seeds);
  AtsConf::SeedMap seeds;
  for (const auto& seed : seed_flags) {
    std::pair<std::string, std::string> seed_pair = absl::StrSplit(seed, ':');
    int seed_int;
    if (absl::SimpleAtoi(seed_pair.second, &seed_int)) {
      seeds.insert({seed_pair.first, seed_int});
    } else {
      return Error(kLiteRtStatusErrorInvalidArgument,
                   absl::StrFormat("Failed to parse seed %s", seed.c_str()));
    }
  }
  return seeds;
}

Expected<ExecutionBackend> ParseBackend() {
  const auto backend_flag = absl::GetFlag(FLAGS_backend);
  if (backend_flag == "cpu") {
    return ExecutionBackend::kCpu;
  } else if (backend_flag == "gpu") {
    return ExecutionBackend::kGpu;
  } else if (backend_flag == "npu") {
    return ExecutionBackend::kNpu;
  } else {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 absl::StrFormat("Unknown backend: %s", backend_flag.c_str()));
  }
}

Expected<LiteRtCpuKernelMode> ParseCpuKernelMode() {
  const auto mode_flag = absl::GetFlag(FLAGS_cpu_kernel_mode);
  if (mode_flag == "delegate" || mode_flag == "xnnpack") {
    return kLiteRtCpuKernelModeDelegate;
  } else if (mode_flag == "builtin") {
    return kLiteRtCpuKernelModeBuiltin;
  } else if (mode_flag == "reference") {
    return kLiteRtCpuKernelModeReference;
  }
  return Error(
      kLiteRtStatusErrorInvalidArgument,
      absl::StrFormat("Unknown cpu_kernel_mode: %s", mode_flag.c_str()));
}

Expected<GpuOptions::Priority> ParseGpuPriority() {
  const auto priority_flag = absl::GetFlag(FLAGS_gpu_priority);
  if (priority_flag == "default") {
    return GpuOptions::Priority::kDefault;
  } else if (priority_flag == "low") {
    return GpuOptions::Priority::kLow;
  } else if (priority_flag == "normal") {
    return GpuOptions::Priority::kNormal;
  } else if (priority_flag == "high") {
    return GpuOptions::Priority::kHigh;
  }
  return Error(
      kLiteRtStatusErrorInvalidArgument,
      absl::StrFormat("Unknown gpu_priority: %s", priority_flag.c_str()));
}

Expected<Options> ParseOptions(ExecutionBackend backend) {
  LITERT_ASSIGN_OR_RETURN(auto options, Options::Create());
  if (backend == ExecutionBackend::kNpu) {
    LITERT_ASSIGN_OR_RETURN(
        auto& qnn_opts,
        options.GetOptions<litert::qualcomm::QualcommOptions>());
    LITERT_RETURN_IF_ERROR(UpdateQualcommOptionsFromFlags(qnn_opts));
    LITERT_ASSIGN_OR_RETURN(
        auto& mediatek_opts,
        options.GetOptions<litert::mediatek::MediatekOptions>());
    LITERT_RETURN_IF_ERROR(UpdateMediatekOptionsFromFlags(mediatek_opts));
    LITERT_ASSIGN_OR_RETURN(
        auto& samsung_opts,
        options.GetOptions<litert::samsung::SamsungOptions>());
    LITERT_RETURN_IF_ERROR(UpdateSamsungOptionsFromFlags(samsung_opts));
    LITERT_ASSIGN_OR_RETURN(
        auto& arm_vulkan_ml_opts,
        options.GetOptions<litert::arm_vulkan_ml::ArmVulkanMLOptions>());
    LITERT_RETURN_IF_ERROR(
        UpdateArmVulkanMLOptionsFromFlags(arm_vulkan_ml_opts));
    LITERT_ASSIGN_OR_RETURN(
        auto& apple_coreai_opts,
        options.GetOptions<litert::apple_coreai::AppleCoreAiOptions>());
    LITERT_RETURN_IF_ERROR(
        litert::apple_coreai::UpdateAppleCoreAiOptionsFromFlags(
            apple_coreai_opts));
    options.SetHardwareAccelerators(HwAccelerators::kNpu);
  } else if (backend == ExecutionBackend::kCpu) {
    options.SetHardwareAccelerators(HwAccelerators::kCpu);
    LITERT_ASSIGN_OR_RETURN(auto& cpu_opts, options.GetCpuOptions());
    LITERT_RETURN_IF_ERROR(cpu_opts.SetHintFullyDelegatedToSingleDelegate(
        absl::GetFlag(FLAGS_cpu_hint_fully_delegated)));
    LITERT_RETURN_IF_ERROR(
        cpu_opts.SetEnableYNNPack(absl::GetFlag(FLAGS_enable_ynnpack)));
    LITERT_ASSIGN_OR_RETURN(auto kernel_mode, ParseCpuKernelMode());
    LITERT_RETURN_IF_ERROR(cpu_opts.SetKernelMode(kernel_mode));
  } else if (backend == ExecutionBackend::kGpu) {
    options.SetHardwareAccelerators(HwAccelerators::kGpu);
    LITERT_ASSIGN_OR_RETURN(auto& gpu_opts, options.GetGpuOptions());
    LITERT_RETURN_IF_ERROR(
        gpu_opts.SetHintFullyDelegatedToSingleDelegate(true));
    if (absl::GetFlag(FLAGS_iters_per_test) > 1) {
      LITERT_RETURN_IF_ERROR(gpu_opts.EnableBenchmarkMode(true));
    }
    LITERT_ASSIGN_OR_RETURN(auto gpu_priority, ParseGpuPriority());
    LITERT_RETURN_IF_ERROR(gpu_opts.SetPriority(gpu_priority));
    LITERT_RETURN_IF_ERROR(test::GpuOptionsTestPeer::SetUseIrModel(
        gpu_opts, absl::GetFlag(FLAGS_gpu_use_ir_model)));
  }
  return options;
}

Expected<std::optional<internal::CompilerPlugin>> ParsePlugin(
    absl::string_view plugin_dir, absl::string_view soc_manufacturer,
    bool compile_mode, LiteRtOptions litert_options) {
  using R = std::optional<internal::CompilerPlugin>;
  if (!compile_mode) {
    return R(std::nullopt);
  }
  LITERT_ASSIGN_OR_RETURN(auto plugin, internal::CompilerPlugin::FindPlugin(
                                           soc_manufacturer, {plugin_dir},
                                           nullptr, litert_options));
  return R(std::move(plugin));
}

#if defined(_WIN32)
// Returns the directory containing the running executable. On Windows, remote
// test runners may launch the binary from a user home directory while staging
// the executable and runtime DLLs together in a temporary test directory.
std::string GetExecutableDir() {
  constexpr size_t kMaxWin32PathLength = 32768;
  std::string path(MAX_PATH, '\0');
  while (true) {
    const DWORD length = GetModuleFileNameA(nullptr, path.data(),
                                            static_cast<DWORD>(path.size()));
    if (length == 0) {
      return ".";
    }
    if (length < path.size()) {
      path.resize(length);
      break;
    }
    if (path.size() >= kMaxWin32PathLength) {
      return ".";
    }
    path.resize(path.size() * 2);
  }
  const size_t last_separator = path.find_last_of("\\/");
  if (last_separator == std::string::npos) {
    return ".";
  }
  if (last_separator == 0 ||
      (last_separator >= 2 &&
       absl::ascii_isalpha(path[last_separator - 2]) &&
       path[last_separator - 1] == ':')) {
    return path.substr(0, last_separator + 1);
  }
  return path.substr(0, last_separator);
}
#endif

void Setup(const AtsConf& options) {
  if (options.Quiet()) {
    LiteRtSetMinLoggerSeverity(LiteRtGetDefaultLogger(), LITERT_SILENT);
  }
}

}  // namespace

std::string ResolveRelativeDir(absl::string_view dir,
                               absl::string_view base_dir) {
  if (dir.empty() || base_dir.empty()) {
    return std::string(dir);
  }
  const bool has_root_or_drive_prefix =
      dir.front() == '/' || dir.front() == '\\' ||
      (dir.size() >= 2 && absl::ascii_isalpha(dir[0]) && dir[1] == ':');
  if (has_root_or_drive_prefix) {
    return std::string(dir);
  }
  if (dir == ".") {
    return std::string(base_dir);
  }
  return litert::internal::Join({base_dir, dir});
}

Expected<AtsConf> AtsConf::ParseFlagsAndDoSetup() {
  LITERT_ASSIGN_OR_RETURN(auto seeds, ParseParamSeedMap());
  LITERT_ASSIGN_OR_RETURN(auto backend, ParseBackend());
  std::vector<std::regex> neg_re;
  for (const auto& re : absl::GetFlag(FLAGS_dont_register)) {
    neg_re.push_back(std::regex(re, std::regex_constants::ECMAScript));
  }
  std::vector<std::regex> pos_re;
  for (const auto& re : absl::GetFlag(FLAGS_do_register)) {
    pos_re.push_back(std::regex(re, std::regex_constants::ECMAScript));
  }
  auto extra_models = absl::GetFlag(FLAGS_extra_models);
  auto data_seed = absl::GetFlag(FLAGS_data_seed);
  auto dispatch_dir = absl::GetFlag(FLAGS_dispatch_dir);
  auto plugin_dir = absl::GetFlag(FLAGS_plugin_dir);
  auto quiet = absl::GetFlag(FLAGS_quiet);
  auto iters_per_test = absl::GetFlag(FLAGS_iters_per_test);
  auto warmup_runs = absl::GetFlag(FLAGS_warmup_runs);
  auto max_ms_per_test = absl::GetFlag(FLAGS_max_ms_per_test);
  std::chrono::milliseconds max_ms_per_test_opt(std::chrono::seconds(10));
  if (max_ms_per_test > 0) {
    max_ms_per_test_opt = std::chrono::milliseconds(max_ms_per_test);
  }
  auto fail_on_timeout = absl::GetFlag(FLAGS_fail_on_timeout);
  auto csv = absl::GetFlag(FLAGS_csv);
  auto dump_report = absl::GetFlag(FLAGS_dump_report);
  auto compile_mode = absl::GetFlag(FLAGS_compile_mode);
  auto dump_models_only = absl::GetFlag(FLAGS_dump_models_only);
  auto models_out = absl::GetFlag(FLAGS_models_out);
  if (dump_models_only && models_out.empty()) {
    return Error(kLiteRtStatusErrorInvalidArgument,
                 "--dump_models_only requires --models_out to be set.");
  }
  auto aot_models_dir = absl::GetFlag(FLAGS_aot_models_dir);
  auto limit = absl::GetFlag(FLAGS_limit);
  auto soc_manufacturer = absl::GetFlag(FLAGS_soc_manufacturer);
  auto soc_model = absl::GetFlag(FLAGS_soc_model);
  LITERT_ASSIGN_OR_RETURN(auto target_options, ParseOptions(backend));
  LITERT_ASSIGN_OR_RETURN(auto reference_options, Options::Create());
  reference_options.SetHardwareAccelerators(HwAccelerators::kCpu);

  std::optional<Environment> environment;
  if (backend == ExecutionBackend::kGpu) {
    std::string full_path;
    if (const char* env_p = std::getenv("LITERT_RUNTIME_LIB_DIR")) {
      full_path = env_p;
    } else if (const char* dyld_p = std::getenv("DYLD_LIBRARY_PATH")) {
      full_path = dyld_p;
    } else if (const char* ld_p = std::getenv("LD_LIBRARY_PATH")) {
      full_path = ld_p;
    } else {
      // Default fallback for Bazel runfiles on macOS / Linux.
      static constexpr absl::string_view kRunfilesGpuPath =
          "third_party/odml/litert/litert/runtime/accelerators/gpu";
      if (litert::internal::Exists(kRunfilesGpuPath)) {
        full_path = std::string(kRunfilesGpuPath);
      }
    }
    std::vector<litert::EnvironmentOptions::Option> env_opts;
    if (!full_path.empty()) {
      // LiteRT only supports a single directory for kRuntimeLibraryDir,
      // so we only take the first path if there are multiple.
      if (auto pos = full_path.find(':'); pos != std::string::npos) {
        full_path = full_path.substr(0, pos);
      }
      LITERT_LOG(LITERT_INFO, "Setting GPU runtime library dir to: %s",
                 full_path.c_str());
      env_opts.push_back(litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kRuntimeLibraryDir,
          full_path,
      });
    }
    LITERT_ASSIGN_OR_RETURN(
        auto env,
        litert::Environment::Create(litert::EnvironmentOptions(env_opts)));
    environment = std::move(env);
  } else if (backend == ExecutionBackend::kNpu) {
    // For NPU inference (not compile/dump), fall back to runtime lib env vars.
    if (dispatch_dir.empty() && !compile_mode && !dump_models_only) {
      std::string env_dispatch_dir =
          FirstPathEntryFromEnv("LITERT_RUNTIME_LIB_DIR");
      if (env_dispatch_dir.empty()) {
        env_dispatch_dir = FirstPathEntryFromEnv("DYLD_LIBRARY_PATH");
      }
      if (!env_dispatch_dir.empty()) {
        dispatch_dir = std::move(env_dispatch_dir);
      }
    }
#if defined(_WIN32)
    const std::string exe_dir = GetExecutableDir();
    dispatch_dir = ResolveRelativeDir(dispatch_dir, exe_dir);
    plugin_dir = ResolveRelativeDir(plugin_dir, exe_dir);
#endif
    LITERT_LOG(LITERT_INFO, "Setting NPU dispatch dir to: %s",
               dispatch_dir.c_str());
    std::vector<litert::EnvironmentOptions::Option> env_opts = {
        litert::EnvironmentOptions::Option{
            litert::EnvironmentOptions::Tag::kDispatchLibraryDir,
            absl::string_view(dispatch_dir),
        }};
    if (!plugin_dir.empty()) {
      LITERT_LOG(LITERT_INFO, "Setting NPU compiler plugin dir to: %s",
                 plugin_dir.c_str());
      env_opts.push_back(litert::EnvironmentOptions::Option{
          litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir,
          absl::string_view(plugin_dir),
      });
    }
    LITERT_ASSIGN_OR_RETURN(
        auto env,
        litert::Environment::Create(litert::EnvironmentOptions(env_opts)));
    environment = std::move(env);
  } else {
    LITERT_ASSIGN_OR_RETURN(
        auto env, litert::Environment::Create(litert::EnvironmentOptions({})));
    environment = std::move(env);
  }

  internal::LiteRtOptionsPtr target_options_handle;
  std::optional<internal::CompilerPlugin> plugin;

  if (compile_mode && !dump_models_only) {
    LITERT_ASSIGN_OR_RETURN(target_options_handle,
                            internal::LiteRtOptionsPtrBuilder::Build(
                                target_options, environment->GetHolder()));
    LITERT_ASSIGN_OR_RETURN(
        plugin, ParsePlugin(plugin_dir, soc_manufacturer, compile_mode,
                            target_options_handle.get()));
  }

  AtsConf res(
      std::move(seeds), backend, quiet, dispatch_dir, plugin_dir,
      std::move(neg_re), std::move(pos_re), std::move(extra_models), data_seed,
      iters_per_test, warmup_runs, std::move(max_ms_per_test_opt),
      fail_on_timeout, dump_report, std::move(csv), compile_mode,
      dump_models_only, std::move(models_out), std::move(aot_models_dir), limit,
      std::move(plugin), std::move(soc_manufacturer), std::move(soc_model),
      std::move(target_options), std::move(reference_options),
      std::move(target_options_handle), std::move(*environment));
  Setup(res);
  return res;
}

Expected<LiteRtModelT::Ptr> AtsConf::LoadAotModel(
    absl::string_view name) const {
  if (const size_t pos = name.find_last_of("/\\");
      pos != absl::string_view::npos) {
    name.remove_prefix(pos + 1);
  }
  std::string file_name =
      absl::StrReplaceAll(name, {{"_inference_", "_compile_"}});
  if (!EndsWith(file_name, ".tflite")) {
    absl::StrAppend(&file_name, ".tflite");
  }
  return internal::LoadModelFromFile(
      internal::Join({aot_models_dir_, file_name}));
}

int AtsConf::GetSeedForParams(absl::string_view name) const {
  static constexpr int kDefaultSeed = 42;
  auto it = seeds_for_params_.find(name);
  if (it == seeds_for_params_.end()) {
    return kDefaultSeed;
  }
  return it->second;
}

bool AtsConf::MatchesDoRegister(absl::string_view name) const {
  return pos_re_.empty() ||
         std::any_of(pos_re_.begin(), pos_re_.end(), [&name](const auto& re) {
           return std::regex_search(name.data(), name.data() + name.size(), re);
         });
}

bool AtsConf::ShouldRegister(const std::string& name) const {
  return ShouldRegister(absl::string_view(name));
};

bool AtsConf::ShouldRegister(absl::string_view name) const {
  if (!MatchesDoRegister(name)) {
    return false;
  }
  const bool exclude =
      std::any_of(neg_re_.begin(), neg_re_.end(), [&name](const auto& re) {
        return std::regex_search(name.data(), name.data() + name.size(), re);
      });
  return !exclude;
}

Expected<Options> AtsConf::CreateTargetOptions() const {
  return ParseOptions(backend_);
}

}  // namespace litert::testing
