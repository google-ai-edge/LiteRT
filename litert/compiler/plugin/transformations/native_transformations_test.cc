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

#include "litert/compiler/plugin/transformations/native_transformations.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "litert/c/options/litert_compiler_options.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/compiler/plugin/transformations/split_cache_attention_transformation.h"

namespace litert::internal {
namespace {

using ::testing::IsEmpty;
using ::testing::SizeIs;

TEST(NativeTransformationsTest, DefaultOptionsRegisterNothing) {
  EXPECT_THAT(GetNativeTransformations(LiteRtCompilerOptionsT{}), IsEmpty());
}

TEST(NativeTransformationsTest, StandardSplitCacheAttentionRegistersNothing) {
  LiteRtCompilerOptionsT options;
  options.split_cache_attention =
      kLiteRtCompilerOptionsSplitCacheAttentionStandard;
  EXPECT_THAT(GetNativeTransformations(options), IsEmpty());
}

TEST(NativeTransformationsTest, TransposedSplitCacheAttention) {
  LiteRtCompilerOptionsT options;
  options.split_cache_attention =
      kLiteRtCompilerOptionsSplitCacheAttentionTransposed;
  const auto transformations = GetNativeTransformations(options);
  ASSERT_THAT(transformations, SizeIs(1));
  EXPECT_EQ(transformations[0].pattern,
            &SplitCacheAttentionTransposedTransformation);
  EXPECT_STREQ(transformations[0].name,
               "SplitCacheAttentionTransposedTransformation");
}

TEST(NativeTransformationsTest, AdaptiveSplitCacheAttention) {
  LiteRtCompilerOptionsT options;
  options.split_cache_attention =
      kLiteRtCompilerOptionsSplitCacheAttentionAdaptive;
  const auto transformations = GetNativeTransformations(options);
  ASSERT_THAT(transformations, SizeIs(1));
  EXPECT_EQ(transformations[0].pattern,
            &SplitCacheAttentionAdaptiveTransformation);
  EXPECT_STREQ(transformations[0].name,
               "SplitCacheAttentionAdaptiveTransformation");
}

}  // namespace
}  // namespace litert::internal
