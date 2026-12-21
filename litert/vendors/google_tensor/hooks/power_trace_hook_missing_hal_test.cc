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

#include <stdlib.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>

#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "litert/vendors/google_tensor/hooks/power_trace_hook.h"

namespace litert::google_tensor {
namespace {

TEST(PowerTraceHookMissingHalTest, SkipsDumpWhenHalLibraryUnavailable) {
  const std::string dump_path =
      absl::StrCat(::testing::TempDir(), "/power_trace_hook_missing_hal.txt");
  std::remove(dump_path.c_str());

  const std::string config = absl::StrCat(
      "power_config { dump_power_metrics: true power_dump_path: \"", dump_path,
      "\" }");
  ASSERT_EQ(setenv("LITERT_VENDOR_HOOK_ARGS", config.c_str(), /*overwrite=*/1),
            0);

  std::unique_ptr<PowerTraceContext, decltype(&DestroyPowerTraceContext)>
      context(CreatePowerTraceContext(), DestroyPowerTraceContext);
  HandlePowerRuntimeStart(context.get());
  HandlePowerRuntimeStop(context.get());
  HandlePowerStopAndProcess(context.get());

  EXPECT_FALSE(std::ifstream(dump_path).is_open());
  unsetenv("LITERT_VENDOR_HOOK_ARGS");
}

}  // namespace
}  // namespace litert::google_tensor
