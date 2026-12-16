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

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/internal/litert_compiler_context.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_op_code.h"
#include "litert/core/model/model.h"
#include "litert/vendors/c/litert_compiler_plugin.h"
#include "litert/vendors/c/litert_compiler_plugin_api.h"
#include "litert/vendors/nvidia/bytecode.h"
#include "litert/vendors/nvidia/compiler/diffusion_lowering.h"
#include "litert/vendors/nvidia/windows_compat.h"
#include "tflite/schema/schema_generated.h"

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

  std::vector<uint8_t> CompileSimpleAdd(const char* policy,
                                        const char* shared_weights) {
    ScopedEnv policy_env(kPartitionPolicyEnv, policy);
    ScopedEnv aot_env(kAotCacheDir, nullptr);
    ScopedEnv fp16_env("LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS", "0");
    ScopedEnv shared_env("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS",
                         shared_weights);

    LiteRtModelT model;
    auto& graph = model.EmplaceSubgraph();
    auto& lhs = graph.EmplaceTensor();
    lhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 4}));
    lhs.SetName("lhs");
    graph.Inputs().push_back(&lhs);
    auto& rhs = graph.EmplaceTensor();
    rhs.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 4}));
    rhs.SetName("rhs");
    graph.Inputs().push_back(&rhs);
    auto& out = graph.EmplaceTensor();
    out.SetType(MakeRankedTensorType(kLiteRtElementTypeFloat32, {1, 4}));
    out.SetName("out");
    graph.Outputs().push_back(&out);

    auto& add = graph.EmplaceOp();
    add.SetOpCode(kLiteRtOpCodeTflAdd);
    tflite::BuiltinOptionsUnion options;
    tflite::AddOptionsT add_opts;
    add_opts.fused_activation_function = tflite::ActivationFunctionType_NONE;
    options.Set(std::move(add_opts));
    litert::internal::SetTflOptions(add, std::move(options));
    litert::internal::AttachInput(&lhs, add);
    litert::internal::AttachInput(&rhs, add);
    litert::internal::AttachOutput(&out, add);

    LiteRtCompilerPlugin plugin = nullptr;
    EXPECT_EQ(api_->create_compiler_plugin(LrtGetCompilerContext(), &plugin,
                                           nullptr, nullptr),
              kLiteRtStatusOk);
    if (plugin == nullptr) {
      return {};
    }
    LiteRtCompiledResult result = nullptr;
    EXPECT_EQ(api_->compiler_plugin_compile(plugin, nullptr, &model, &result),
              kLiteRtStatusOk);
    std::vector<uint8_t> bytecode;
    if (result != nullptr) {
      const void* data = nullptr;
      size_t size = 0;
      EXPECT_EQ(api_->get_compiled_result_byte_code(result, 0, &data, &size),
                kLiteRtStatusOk);
      if (data != nullptr && size > 0) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        bytecode.assign(bytes, bytes + size);
      }
      api_->destroy_compiled_result(result);
    }
    api_->destroy_compiler_plugin(plugin);
    return bytecode;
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
  // The number diffusion.md states.
  EXPECT_THAT(SdkVersion("diffusion", nullptr),
              EndsWith(" diffusion-schema=15"));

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

TEST_F(DiffusionPluginTest, Fp16AttentionVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_attn(litert::nvidia::kDiffusionFp16AttentionEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string attn_off;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16AttentionEnv, "0");
    attn_off = SdkVersion("diffusion", aot_dir.c_str());
  }
  std::string attn_on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16AttentionEnv, "1");
    attn_on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, attn_off);
  EXPECT_NE(base, attn_on);
  EXPECT_NE(attn_off, attn_on);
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
  std::string fold_off;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFoldInt8WeightsEnv, "0");
    fold_off = SdkVersion("diffusion", aot_dir.c_str());
  }
  std::string fold_on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFoldInt8WeightsEnv, "1");
    fold_on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, fold_off);
  EXPECT_NE(base, fold_on);
  EXPECT_NE(fold_off, fold_on);
}

TEST_F(DiffusionPluginTest, Fp8QdqVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_qdq(litert::nvidia::kDiffusionFp8QdqEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string qdq_off;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8QdqEnv, "0");
    qdq_off = SdkVersion("diffusion", aot_dir.c_str());
  }
  std::string qdq_on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8QdqEnv, "1");
    qdq_on = SdkVersion("diffusion", aot_dir.c_str());
  }
  std::string qdq_narrow;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8QdqEnv, "narrow");
    qdq_narrow = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, qdq_off);
  EXPECT_NE(base, qdq_on);
  EXPECT_NE(base, qdq_narrow);
  EXPECT_NE(qdq_off, qdq_on);
  EXPECT_NE(qdq_off, qdq_narrow);
  EXPECT_NE(qdq_on, qdq_narrow);
}

TEST_F(DiffusionPluginTest, Fp16ConvVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_conv(litert::nvidia::kDiffusionFp16ConvEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string conv_off;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16ConvEnv, "0");
    conv_off = SdkVersion("diffusion", aot_dir.c_str());
  }
  std::string conv_on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16ConvEnv, "1");
    conv_on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, conv_off);
  EXPECT_NE(base, conv_on);
  EXPECT_NE(conv_off, conv_on);
}

// FP16 islands is a candidate, off unless set: the key of an engine built
// without the variable is the key it had, and each value has its own.
TEST_F(DiffusionPluginTest, Fp16IslandsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_islands(litert::nvidia::kDiffusionFp16IslandsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string off;
  std::string on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16IslandsEnv, "0");
    off = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16IslandsEnv, "1");
    on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, off);
  EXPECT_NE(base, on);
  EXPECT_NE(off, on);
  // Unset again, the key is the one it was.
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

// NCHW twins is a candidate, off unless set: as for FP16 islands.
TEST_F(DiffusionPluginTest, NchwTwinsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_twins(litert::nvidia::kDiffusionNchwTwinsEnv, nullptr);
  ScopedEnv unset_islands(litert::nvidia::kDiffusionFp16IslandsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string off;
  std::string on;
  std::string both;
  std::string islands_only;
  {
    ScopedEnv s(litert::nvidia::kDiffusionNchwTwinsEnv, "0");
    off = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionNchwTwinsEnv, "1");
    on = SdkVersion("diffusion", aot_dir.c_str());
    ScopedEnv islands(litert::nvidia::kDiffusionFp16IslandsEnv, "1");
    both = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv islands(litert::nvidia::kDiffusionFp16IslandsEnv, "1");
    islands_only = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, off);
  EXPECT_NE(base, on);
  EXPECT_NE(off, on);
  // The two candidates are told apart, alone and together.
  EXPECT_NE(on, islands_only);
  EXPECT_NE(both, on);
  EXPECT_NE(both, islands_only);
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

// Shared FP8 Q/DQ is a candidate, off unless set: the key of an engine built
// without the variable is the key it had, and each of its values has its own.
TEST_F(DiffusionPluginTest, Fp8QdqSharedVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_shared(litert::nvidia::kDiffusionFp8QdqSharedEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string off;
  std::string one_quantize;
  std::string quantize_per_product;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8QdqSharedEnv, "0");
    off = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8QdqSharedEnv, "1");
    one_quantize = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8QdqSharedEnv, "2");
    quantize_per_product = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, off);
  EXPECT_NE(base, one_quantize);
  EXPECT_NE(base, quantize_per_product);
  EXPECT_NE(off, one_quantize);
  EXPECT_NE(off, quantize_per_product);
  EXPECT_NE(one_quantize, quantize_per_product);
  // Unset again, the key is the one it was.
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

// Dynamic per-row FP8 inputs is a candidate, off unless set: the key of an
// engine built without the variable is the key it had, and each of its values
// has its own.
TEST_F(DiffusionPluginTest, Fp8DynamicInputsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_dyn(litert::nvidia::kDiffusionFp8DynamicInputsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string off;
  std::string one_quantize;
  std::string quantize_per_product;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8DynamicInputsEnv, "0");
    off = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8DynamicInputsEnv, "1");
    one_quantize = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp8DynamicInputsEnv, "2");
    quantize_per_product = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, off);
  EXPECT_NE(base, one_quantize);
  EXPECT_NE(base, quantize_per_product);
  EXPECT_NE(off, one_quantize);
  EXPECT_NE(off, quantize_per_product);
  EXPECT_NE(one_quantize, quantize_per_product);
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

// INT8 products is a candidate, off unless set: the key of an engine built
// without the variable is the key it had, and each of its values has its own.
TEST_F(DiffusionPluginTest, Int8ProductsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_int8(litert::nvidia::kDiffusionInt8ProductsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string off;
  std::string all;
  std::string shared_only;
  std::string half_dequant;
  {
    ScopedEnv s(litert::nvidia::kDiffusionInt8ProductsEnv, "0");
    off = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionInt8ProductsEnv, "1");
    all = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionInt8ProductsEnv, "2");
    shared_only = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionInt8ProductsEnv, "4");
    half_dequant = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, off);
  EXPECT_NE(base, all);
  EXPECT_NE(base, shared_only);
  EXPECT_NE(base, half_dequant);
  EXPECT_NE(off, all);
  EXPECT_NE(off, shared_only);
  EXPECT_NE(off, half_dequant);
  EXPECT_NE(all, shared_only);
  EXPECT_NE(all, half_dequant);
  EXPECT_NE(shared_only, half_dequant);
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

TEST_F(DiffusionPluginTest, Fp16RuntimeFcVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_var(litert::nvidia::kDiffusionFp16RuntimeFcEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string off;
  std::string on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16RuntimeFcEnv, "0");
    off = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionFp16RuntimeFcEnv, "1");
    on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, off);
  EXPECT_NE(base, on);
  EXPECT_NE(off, on);
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

TEST_F(DiffusionPluginTest, GroupNormVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_var(litert::nvidia::kDiffusionGroupNormEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::vector<std::string> keys = {base};
  for (const char* val : {"core", "native", "native32"}) {
    ScopedEnv s(litert::nvidia::kDiffusionGroupNormEnv, val);
    keys.push_back(SdkVersion("diffusion", aot_dir.c_str()));
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    for (size_t j = i + 1; j < keys.size(); ++j) {
      EXPECT_NE(keys[i], keys[j]) << "i=" << i << " j=" << j;
    }
  }
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

TEST_F(DiffusionPluginTest, HalfScoresVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_var(litert::nvidia::kDiffusionHalfScoresEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string off;
  std::string on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionHalfScoresEnv, "0");
    off = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionHalfScoresEnv, "1");
    on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, off);
  EXPECT_NE(base, on);
  EXPECT_NE(off, on);
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

TEST_F(DiffusionPluginTest, NarrowProductsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_var(litert::nvidia::kDiffusionNarrowProductsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::vector<std::string> keys = {base};
  for (const char* val : {"0", "int8", "fp8"}) {
    ScopedEnv s(litert::nvidia::kDiffusionNarrowProductsEnv, val);
    keys.push_back(SdkVersion("diffusion", aot_dir.c_str()));
  }
  for (size_t i = 0; i < keys.size(); ++i) {
    for (size_t j = i + 1; j < keys.size(); ++j) {
      EXPECT_NE(keys[i], keys[j]) << "i=" << i << " j=" << j;
    }
  }
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

TEST_F(DiffusionPluginTest, FoldInt4WeightsVariableChangesTheCacheKey) {
  const std::string aot_dir = testing::TempDir();
  ScopedEnv unset_var(litert::nvidia::kDiffusionFoldInt4WeightsEnv, nullptr);
  const std::string base = SdkVersion("diffusion", aot_dir.c_str());
  std::string off;
  std::string on;
  {
    ScopedEnv s(litert::nvidia::kDiffusionFoldInt4WeightsEnv, "0");
    off = SdkVersion("diffusion", aot_dir.c_str());
  }
  {
    ScopedEnv s(litert::nvidia::kDiffusionFoldInt4WeightsEnv, "1");
    on = SdkVersion("diffusion", aot_dir.c_str());
  }
  EXPECT_NE(base, off);
  EXPECT_NE(base, on);
  EXPECT_NE(off, on);
  EXPECT_EQ(SdkVersion("diffusion", aot_dir.c_str()), base);
}

TEST_F(DiffusionPluginTest, DiffusionPolicyMarksBytecodeToShareProcessArena) {
  const std::vector<uint8_t> diffusion_bytes =
      CompileSimpleAdd("diffusion", nullptr);
  ASSERT_FALSE(diffusion_bytes.empty());
  auto diffusion_parsed = litert::nvidia::ParseTensorRtBytecode(
      diffusion_bytes.data(), diffusion_bytes.size());
  ASSERT_TRUE(diffusion_parsed.HasValue())
      << diffusion_parsed.Error().Message();
  EXPECT_TRUE(diffusion_parsed->ShareProcessArena());
  EXPECT_EQ(diffusion_parsed->flags,
            litert::nvidia::kTensorRtBytecodeFlagShareProcessArena);

  for (const char* policy : {static_cast<const char*>(nullptr), "all"}) {
    for (const char* shared_weights :
         {static_cast<const char*>(nullptr), "0"}) {
      SCOPED_TRACE(std::string(policy == nullptr ? "<unset>" : policy) +
                   " shared=" +
                   (shared_weights == nullptr ? "<unset>" : shared_weights));
      const std::vector<uint8_t> bytes =
          CompileSimpleAdd(policy, shared_weights);
      ASSERT_FALSE(bytes.empty());
      auto parsed =
          litert::nvidia::ParseTensorRtBytecode(bytes.data(), bytes.size());
      ASSERT_TRUE(parsed.HasValue()) << parsed.Error().Message();
      EXPECT_FALSE(parsed->ShareProcessArena());
      EXPECT_EQ(parsed->flags, 0u);
    }
  }
}

}  // namespace
