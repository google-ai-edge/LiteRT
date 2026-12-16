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

// What the compiler plugin itself reports under the diffusion partition
// policy. The decisions behind it are tested without the plugin in
// diffusion_lowering_test.

#include <cstdlib>
#include <filesystem>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"
#include "litert/vendors/nvidia/windows_compat.h"

namespace {

using ::litert::nvidia::kDiffusionLoweringVersion;
using ::litert::nvidia::kPartitionPolicyEnv;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::MatchesRegex;
using ::testing::Not;

constexpr char kAotCacheDir[] = "LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR";

// Sets a variable (unsets it for null) for the duration of a test and
// restores it.
class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name); old != nullptr) {
      had_value_ = true;
      old_value_ = old;
    }
    if (value == nullptr) {
      unsetenv(name);
    } else {
      setenv(name, value, /*overwrite=*/1);
    }
  }
  ~ScopedEnv() {
    if (had_value_) {
      setenv(name_, old_value_.c_str(), /*overwrite=*/1);
    } else {
      unsetenv(name_);
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  const char* name_;
  bool had_value_ = false;
  std::string old_value_;
};

class DiffusionPluginTest : public testing::Test {
 protected:
  void SetUp() override {
    LiteRtInterface raw_interface = nullptr;
    ASSERT_EQ(LiteRtCompilerPluginQueryInterface(
                  kLiteRtCompilerPluginInterfaceBasic,
                  {LITERT_COMPILER_PLUGIN_ABI_VERSION_MAJOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_MINOR,
                   LITERT_COMPILER_PLUGIN_ABI_VERSION_PATCH},
                  &raw_interface),
              kLiteRtStatusOk);
    api_ = static_cast<const LiteRtCompilerPluginInterface_V1*>(raw_interface);
    ASSERT_NE(api_, nullptr);
  }

  // The SDK version of a plugin created under `policy` (null: unset), with
  // `aot_cache_dir` as the AOT directory (null: none).
  std::string SdkVersion(const char* policy, const char* aot_cache_dir) {
    ScopedEnv policy_env(kPartitionPolicyEnv, policy);
    ScopedEnv aot_env(kAotCacheDir, aot_cache_dir);
    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) {
      return "";
    }
    const char* sdk = nullptr;
    EXPECT_EQ(api_->get_compiler_plugin_sdk_version(plugin, &sdk),
              kLiteRtStatusOk);
    std::string version = sdk == nullptr ? "" : sdk;
    api_->destroy_compiler_plugin(plugin);
    return version;
  }

  const LiteRtCompilerPluginInterface_V1* api_ = nullptr;
};

TEST_F(DiffusionPluginTest, SdkVersionEndsWithTheLoweringVersion) {
  const std::string suffix =
      " diffusion-schema=" + std::to_string(kDiffusionLoweringVersion);
  const std::string aot_dir = testing::TempDir();

  // Without an AOT directory the string names no configuration: the policy
  // adds its version and nothing else.
  const std::string unset = SdkVersion(nullptr, nullptr);
  EXPECT_THAT(unset, MatchesRegex("TensorRT-RTX via NvInfer headers "
                                  "[0-9]+\\.[0-9]+\\.[0-9]+ "
                                  "cache-schema=[0-9]+"));
  EXPECT_EQ(SdkVersion("diffusion", nullptr), unset + suffix);

  // With one, the string carries the configuration, and the version still
  // closes it.
  const std::string with_dir = SdkVersion("diffusion", aot_dir.c_str());
  EXPECT_THAT(with_dir, EndsWith(suffix));
  EXPECT_NE(with_dir, unset + suffix);
}

TEST_F(DiffusionPluginTest, OtherPoliciesReportNoLoweringVersion) {
  const std::string aot_dir = testing::TempDir();
  const std::string unset = SdkVersion(nullptr, nullptr);
  ASSERT_FALSE(unset.empty());
  for (const char* policy : {static_cast<const char*>(nullptr), "", "all",
                             "safe", "gemma4", "qwen3_5", "compute"}) {
    SCOPED_TRACE(policy == nullptr ? "<unset>" : policy);
    // Without an AOT directory every policy reports the same string.
    EXPECT_EQ(SdkVersion(policy, nullptr), unset);
    EXPECT_THAT(SdkVersion(policy, aot_dir.c_str()),
                Not(HasSubstr("diffusion-schema")));
  }
}

TEST_F(DiffusionPluginTest, GemmShiftVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_shift(litert::nvidia::kDiffusionGemmShiftEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string shift0;
  std::string shift8;
  {
    ScopedEnv s(litert::nvidia::kDiffusionGemmShiftEnv, "0");
    shift0 = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionGemmShiftEnv, "8");
    shift8 = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, shift0);
  EXPECT_NE(base, shift8);
  EXPECT_NE(shift0, shift8);
}

TEST_F(DiffusionPluginTest, DenseWeightsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_dense(litert::nvidia::kDiffusionDenseWeightsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string dense_on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionDenseWeightsEnv, "1");
    dense_on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, dense_on);
}

TEST_F(DiffusionPluginTest, Fp16AttentionVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_attn(litert::nvidia::kDiffusionFp16AttentionEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string attn_on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16AttentionEnv, "1");
    attn_on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, attn_on);
}

TEST_F(DiffusionPluginTest, HybridInputsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_hybrid(litert::nvidia::kDiffusionHybridInputsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string hybrid_on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionHybridInputsEnv, "1");
    hybrid_on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, hybrid_on);
}

TEST_F(DiffusionPluginTest, FoldInt8WeightsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_fold(litert::nvidia::kDiffusionFoldInt8WeightsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string fold_on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFoldInt8WeightsEnv, "1");
    fold_on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, fold_on);
}

}  // namespace
