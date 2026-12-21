// Copyright 2026 Google LLC.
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

#include "litert/vendors/google_tensor/hooks/power_trace_hook.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl

namespace litert::google_tensor {
namespace {

// RAII guard for setting and restoring a process environment variable.
class ScopedEnvVar {
 public:
  ScopedEnvVar(std::string name, absl::string_view value)
      : name_(std::move(name)) {
    if (const char* existing = std::getenv(name_.c_str());
        existing != nullptr) {
      previous_value_ = std::string(existing);
    }
    setenv(name_.c_str(), std::string(value).c_str(), /*overwrite=*/1);
  }

  ~ScopedEnvVar() {
    if (previous_value_.has_value()) {
      setenv(name_.c_str(), previous_value_->c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  std::string name_;
  std::optional<std::string> previous_value_;
};

std::string MakeTempFilePath(absl::string_view filename) {
  std::string path = absl::StrCat(::testing::TempDir(), "/", filename);
  std::remove(path.c_str());
  return path;
}

bool FileExists(const std::string& path) {
  std::ifstream file(path);
  return file.is_open();
}

std::string ReadFileContents(const std::string& path) {
  std::ifstream file(path);
  std::stringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

std::string MakeInlineConfig(absl::string_view dump_path, bool enabled = true) {
  return absl::StrCat("power_config { dump_power_metrics: ",
                      enabled ? "true" : "false", " power_dump_path: \"",
                      dump_path, "\" }");
}

using ScopedPowerTraceContext =
    std::unique_ptr<PowerTraceContext, decltype(&DestroyPowerTraceContext)>;

ScopedPowerTraceContext MakeContext() {
  return ScopedPowerTraceContext(CreatePowerTraceContext(),
                                 DestroyPowerTraceContext);
}

void RunSession(PowerTraceContext* context, int inference_count) {
  HandlePowerRuntimeStart(context);
  for (int i = 0; i < inference_count; ++i) {
    HandlePowerRuntimeStop(context);
  }
  HandlePowerStopAndProcess(context);
}

// Stub DSO exposes non-contiguous, reordered TPU rail IDs (0 and 10) with
// combined energy step 300 + 200 = 500 uWs per read.
TEST(PowerTraceHookTest, ParsesConfigAndDumpsNonContiguousTpuRailDelta) {
  const std::string dump_path =
      MakeTempFilePath("power_trace_hook_delta_dump.txt");
  ScopedEnvVar hook_args("LITERT_VENDOR_HOOK_ARGS",
                         MakeInlineConfig(dump_path));

  ScopedPowerTraceContext context = MakeContext();
  RunSession(context.get(), /*inference_count=*/2);

  ASSERT_TRUE(FileExists(dump_path));
  EXPECT_EQ(ReadFileContents(dump_path),
            "Average TPU Energy consumed per inference(uJ): 250.000\n"
            "Total Energy (uJ): 500\n"
            "Inference count: 2\n");
}

TEST(PowerTraceHookTest, ParsesConfigFromFilePath) {
  const std::string config_path =
      MakeTempFilePath("power_trace_hook_config.textproto");
  const std::string dump_path =
      MakeTempFilePath("power_trace_hook_file_config_dump.txt");
  {
    std::ofstream config_file(config_path);
    ASSERT_TRUE(config_file.is_open());
    config_file << "power_config {\n"
                << "  dump_power_metrics: true\n"
                << "  power_dump_path: \"" << dump_path << "\"\n"
                << "}\n";
  }

  ScopedEnvVar hook_args("LITERT_VENDOR_HOOK_ARGS", config_path);
  ScopedPowerTraceContext context = MakeContext();
  RunSession(context.get(), /*inference_count=*/1);

  ASSERT_TRUE(FileExists(dump_path));
  EXPECT_EQ(ReadFileContents(dump_path),
            "Average TPU Energy consumed per inference(uJ): 500.000\n"
            "Total Energy (uJ): 500\n"
            "Inference count: 1\n");
}

TEST(PowerTraceHookTest, SkipsDumpWhenZeroInferencesRecorded) {
  const std::string dump_path =
      MakeTempFilePath("power_trace_hook_zero_inferences.txt");
  ScopedEnvVar hook_args("LITERT_VENDOR_HOOK_ARGS",
                         MakeInlineConfig(dump_path));

  ScopedPowerTraceContext context = MakeContext();
  RunSession(context.get(), /*inference_count=*/0);

  EXPECT_FALSE(FileExists(dump_path));
}

TEST(PowerTraceHookTest, SkipsDumpWhenDumpPowerMetricsDisabled) {
  const std::string dump_path =
      MakeTempFilePath("power_trace_hook_disabled.txt");
  ScopedEnvVar hook_args("LITERT_VENDOR_HOOK_ARGS",
                         MakeInlineConfig(dump_path, /*enabled=*/false));

  ScopedPowerTraceContext context = MakeContext();
  RunSession(context.get(), /*inference_count=*/1);

  EXPECT_FALSE(FileExists(dump_path));
}

TEST(PowerTraceHookTest, SupportsMultipleSessionsOnSameContext) {
  const std::string dump_path_1 =
      MakeTempFilePath("power_trace_hook_session_1.txt");
  const std::string dump_path_2 =
      MakeTempFilePath("power_trace_hook_session_2.txt");

  ScopedPowerTraceContext context = MakeContext();
  {
    ScopedEnvVar hook_args("LITERT_VENDOR_HOOK_ARGS",
                           MakeInlineConfig(dump_path_1));
    RunSession(context.get(), /*inference_count=*/1);
  }
  {
    ScopedEnvVar hook_args("LITERT_VENDOR_HOOK_ARGS",
                           MakeInlineConfig(dump_path_2));
    RunSession(context.get(), /*inference_count=*/2);
  }

  ASSERT_TRUE(FileExists(dump_path_1));
  EXPECT_EQ(ReadFileContents(dump_path_1),
            "Average TPU Energy consumed per inference(uJ): 500.000\n"
            "Total Energy (uJ): 500\n"
            "Inference count: 1\n");
  ASSERT_TRUE(FileExists(dump_path_2));
  EXPECT_EQ(ReadFileContents(dump_path_2),
            "Average TPU Energy consumed per inference(uJ): 250.000\n"
            "Total Energy (uJ): 500\n"
            "Inference count: 2\n");
}

class PowerTraceHookErrorModeTest
    : public ::testing::TestWithParam<std::string> {};

TEST_P(PowerTraceHookErrorModeTest, SkipsDumpOnHalError) {
  const std::string& mode = GetParam();
  const std::string dump_path =
      MakeTempFilePath(absl::StrCat("power_trace_hook_", mode, ".txt"));
  ScopedEnvVar test_mode("ODPM_TEST_MODE", mode);
  ScopedEnvVar hook_args("LITERT_VENDOR_HOOK_ARGS",
                         MakeInlineConfig(dump_path));

  ScopedPowerTraceContext context = MakeContext();
  RunSession(context.get(), /*inference_count=*/1);

  EXPECT_FALSE(FileExists(dump_path));
}

INSTANTIATE_TEST_SUITE_P(
    OdpmErrors, PowerTraceHookErrorModeTest,
    ::testing::Values("missing_rail", "no_tpu_rail", "fail_get_rails",
                      "excess_rails", "fail_get_energy", "excess_energy_rails",
                      "fail_second_energy", "decreasing_energy"));

}  // namespace
}  // namespace litert::google_tensor
