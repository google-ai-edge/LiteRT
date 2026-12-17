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

#include "tensor/models/qwen3/qwen3_runtime.h"

#include <string>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/models/qwen3/qwen3_config.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::qwen3 {

absl::StatusOr<Config> Qwen3RuntimeTraits::ParseConfig(
    absl::string_view config_json) {
  LRT_TENSOR_ASSIGN_OR_RETURN(Config config,
                              Config::FromHfConfigJson(config_json));
  LRT_TENSOR_RETURN_IF_ERROR(config.Validate());
  return config;
}

std::string Qwen3RuntimeTraits::FormatUserTurn(absl::string_view message) {
  // The template does not trim user content and emits no BOS token.
  return absl::StrCat(
      "<|im_start|>user\n", message,
      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
}

}  // namespace litert::tensor::models::qwen3
