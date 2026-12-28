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

#include "litert/vendors/nvidia/compiler/weight_store_policy.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::nvidia {
namespace {

using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::IsNull;
using ::testing::Not;

WeightStoreRequirements AllMet() {
  WeightStoreRequirements met;
  met.aot_cache_dir = true;
  met.model_path = true;
  met.store_enabled = true;
  met.weight_holders = true;
  met.shared_weights = true;
  return met;
}

TEST(WeightStorePolicyTest, NothingIsMissingWhenAllIsMet) {
  EXPECT_THAT(MissingWeightStoreRequirement(AllMet()), IsNull());
}

// The model path is set and the cache directory is not. Shared weights are
// then off by default as well, and the answer must still be the directory.
TEST(WeightStorePolicyTest, ModelPathWithoutCacheDirNamesTheCacheDir) {
  WeightStoreRequirements met = AllMet();
  met.aot_cache_dir = false;
  met.shared_weights = false;

  const char* missing = MissingWeightStoreRequirement(met);
  ASSERT_THAT(missing, Not(IsNull()));
  EXPECT_THAT(std::string(missing),
              AllOf(HasSubstr("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR"),
                    Not(HasSubstr("SHARED_WEIGHTS"))));
}

TEST(WeightStorePolicyTest, NothingMetNamesTheCacheDir) {
  const char* missing =
      MissingWeightStoreRequirement(WeightStoreRequirements());
  ASSERT_THAT(missing, Not(IsNull()));
  EXPECT_THAT(std::string(missing),
              HasSubstr("LITERT_NVIDIA_TENSORRT_AOT_CACHE_DIR"));
}

TEST(WeightStorePolicyTest, EachOtherRequirementIsNamedWhenItAloneIsMissing) {
  {
    WeightStoreRequirements met = AllMet();
    met.model_path = false;
    const char* missing = MissingWeightStoreRequirement(met);
    ASSERT_THAT(missing, Not(IsNull()));
    EXPECT_THAT(std::string(missing),
                AllOf(HasSubstr("LITERT_NVIDIA_TENSORRT_AOT_MODEL_PATH"),
                      HasSubstr("G4MODEL"), HasSubstr("diffusion")));
  }
  {
    WeightStoreRequirements met = AllMet();
    met.store_enabled = false;
    const char* missing = MissingWeightStoreRequirement(met);
    ASSERT_THAT(missing, Not(IsNull()));
    EXPECT_THAT(std::string(missing),
                HasSubstr("LITERT_NVIDIA_TENSORRT_WEIGHT_STORE=0"));
  }
  {
    WeightStoreRequirements met = AllMet();
    met.weight_holders = false;
    const char* missing = MissingWeightStoreRequirement(met);
    ASSERT_THAT(missing, Not(IsNull()));
    EXPECT_THAT(std::string(missing), HasSubstr("weights manager"));
  }
  {
    WeightStoreRequirements met = AllMet();
    met.shared_weights = false;
    const char* missing = MissingWeightStoreRequirement(met);
    ASSERT_THAT(missing, Not(IsNull()));
    EXPECT_THAT(std::string(missing),
                HasSubstr("LITERT_NVIDIA_TENSORRT_SHARED_WEIGHTS=0"));
  }
}

TEST(WeightStorePolicyTest, ErrorNamesSignatureCountAndWhatIsMissing) {
  WeightStoreRequirements met = AllMet();
  met.aot_cache_dir = false;
  const char* missing = MissingWeightStoreRequirement(met);
  ASSERT_THAT(missing, Not(IsNull()));

  EXPECT_THAT(MoeWithoutWeightStoreError("decode", 24, missing),
              AllOf(HasSubstr("`decode`"), HasSubstr("24 \"moe\" ops"),
                    HasSubstr(missing)));
}

TEST(WeightStorePolicyTest, ErrorOfAnUnnamedSignatureSaysSo) {
  EXPECT_THAT(MoeWithoutWeightStoreError("", 1, "nothing"),
              HasSubstr("`(unnamed)`"));
}

}  // namespace
}  // namespace litert::nvidia
