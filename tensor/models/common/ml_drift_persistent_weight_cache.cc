/* Copyright 2026 Google LLC.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "tensor/models/common/ml_drift_persistent_weight_cache.h"

#include <cstdint>
#include <cstdlib>
#if defined(__linux__)
#include <fstream>
#endif
#include <optional>
#include <string>

#if defined(__linux__)
#include "absl/strings/ascii.h"  // from @com_google_absl
#endif
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/gpu_info.h"  // from @ml_drift
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/weight_cache_hash.h"
#include "tensor/tensor.h"

namespace litert::tensor::models::common::ml_drift_cache_internal {
namespace {

std::optional<bool> GetEnvBool(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || value[0] == '\0') return std::nullopt;
  return absl::string_view(value) != "0";
}

}  // namespace

WeightCacheLoadMode GetWeightCacheLoadMode(const ml_drift::GpuInfo& gpu_info) {
  WeightCacheLoadMode mode;
  mode.map_data = GetEnvBool("LRT_WEIGHT_CACHE_MMAP").value_or(true);
  mode.zero_copy = mode.map_data &&
                   GetEnvBool("LRT_WEIGHT_CACHE_ZERO_COPY")
                       .value_or(gpu_info.IsPowerVR() || gpu_info.IsIntel() ||
                                 gpu_info.IsApple() || gpu_info.IsApiMetal());
  mode.verify_all_bytes =
      !mode.map_data || GetEnvBool("LRT_WEIGHT_CACHE_VERIFY").value_or(false);
  return mode;
}

std::string ResolveMlDriftWeightCacheModelToken(
    absl::string_view explicit_token, const DecoderLayout& layout,
    absl::Span<const TensorHandle> output_handles) {
  if (!explicit_token.empty()) {
    return std::string(explicit_token);
  }
  uint64_t h = weight_cache_internal::kFnvOffsetBasis;
  weight_cache_internal::HashDecoderLayoutAndWeights(layout, output_handles,
                                                     &h);
  return absl::StrFormat("fnv64:%016x", h == 0 ? uint64_t{1} : h);
}

std::optional<ParsedMoeWeightCacheKey> ExtractCompleteMoeWeightBaseName(
    absl::string_view key, ml_drift::DataType expected_scale_type,
    absl::FunctionRef<bool(absl::string_view)> has_key) {
  struct QuantizedSpec {
    absl::string_view w_tag;
    absl::string_view s_tag;
  };
  static constexpr QuantizedSpec kQuantizedSpecs[] = {
      {":moe_q4_w:", ":moe_q4_s:"},
      {":moe_q4_w:", ":moe_q4b64_s:"},
      {":moe_q4_w:", ":moe_q4b128_s:"},
      {":moe_q4_w:", ":moe_q4b256_s:"},
      {":moe_q8b32_w:", ":moe_q8b32_s:"},
      {":moe_i8_w:", ":moe_i8_s:"},
  };
  const int dtype_int = static_cast<int>(expected_scale_type);
  for (const QuantizedSpec& spec : kQuantizedSpecs) {
    const size_t pos = key.find(spec.w_tag);
    if (pos == absl::string_view::npos) continue;
    const absl::string_view base = key.substr(0, pos);
    const absl::string_view shape_suffix = key.substr(pos + spec.w_tag.size());
    if (base.empty() || shape_suffix.empty()) return std::nullopt;
    if (!has_key(absl::StrCat(base, spec.s_tag, dtype_int, ":",
                              shape_suffix))) {
      continue;
    }
    return ParsedMoeWeightCacheKey{.base_name = std::string(base),
                                   .is_quantized = true};
  }
  constexpr absl::string_view kFloatTag = ":moe_f_w:";
  if (const size_t pos = key.find(kFloatTag); pos != absl::string_view::npos) {
    const absl::string_view base = key.substr(0, pos);
    const absl::string_view rest = key.substr(pos + kFloatTag.size());
    const std::string expected_prefix = absl::StrCat(dtype_int, ":");
    if (base.empty() || !absl::StartsWith(rest, expected_prefix) ||
        rest.size() <= expected_prefix.size()) {
      return std::nullopt;
    }
    return ParsedMoeWeightCacheKey{.base_name = std::string(base),
                                   .is_quantized = false};
  }
  return std::nullopt;
}

std::string ProcessMemorySummary() {
#if !defined(__linux__)
  return "";
#else
  std::ifstream status("/proc/self/status");
  std::string line;
  std::string out;
  while (std::getline(status, line)) {
    for (const absl::string_view key :
         {"VmHWM:", "VmRSS:", "RssAnon:", "RssFile:"}) {
      if (absl::StartsWith(line, key)) {
        absl::StrAppend(&out, out.empty() ? "" : " ",
                        absl::StripAsciiWhitespace(line));
      }
    }
  }
  return out;
#endif
}

}  // namespace litert::tensor::models::common::ml_drift_cache_internal
