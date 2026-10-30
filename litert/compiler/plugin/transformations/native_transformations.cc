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

#include <cstddef>
#include <vector>

#include "litert/c/options/litert_compiler_options.h"
#include "litert/compiler/plugin/litert_compiler_options.h"
#include "litert/compiler/plugin/transformations/split_cache_attention_transformation.h"
#include "litert/vendors/c/litert_compiler_plugin.h"

namespace litert::internal {
namespace {

// Higher than default vendor transformations (benefit 100) so the native
// split-cache attention rewrite runs before vendor-specific lowering passes.
constexpr size_t kSplitCacheAttentionBenefit = 105;

}  // namespace

std::vector<LiteRtTransformation> GetNativeTransformations(
    const LiteRtCompilerOptionsT& options) {
  std::vector<LiteRtTransformation> transformations;
  switch (options.split_cache_attention) {
    case kLiteRtCompilerOptionsSplitCacheAttentionStandard:
      break;
    case kLiteRtCompilerOptionsSplitCacheAttentionAdaptive:
      transformations.push_back({&SplitCacheAttentionAdaptiveTransformation,
                                 "SplitCacheAttentionAdaptiveTransformation",
                                 kSplitCacheAttentionBenefit});
      break;
    case kLiteRtCompilerOptionsSplitCacheAttentionTransposed:
      transformations.push_back({&SplitCacheAttentionTransposedTransformation,
                                 "SplitCacheAttentionTransposedTransformation",
                                 kSplitCacheAttentionBenefit});
      break;
  }
  return transformations;
}

}  // namespace litert::internal
