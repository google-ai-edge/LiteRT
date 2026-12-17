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

#include "tensor/models/qwen3_5/qwen3_5_runtime.h"

#include <string>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/qwen3_5/qwen3_5_config.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3_5 {

absl::StatusOr<Config> Qwen3_5RuntimeTraits::ParseConfig(
    absl::string_view config_json) {
  LRT_TENSOR_ASSIGN_OR_RETURN(Config config,
                              Config::FromHfConfigJson(config_json));
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  return config;
}

std::string Qwen3_5RuntimeTraits::FormatUserTurn(absl::string_view message) {
  // chat_template.jinja: user turns are trimmed; with `add_generation_prompt`
  // and `enable_thinking=False` the assistant turn opens with an empty think
  // block.
  return absl::StrCat(
      "<|im_start|>user\n", absl::StripAsciiWhitespace(message),
      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
}

}  // namespace litert::tensor::models::qwen3_5
