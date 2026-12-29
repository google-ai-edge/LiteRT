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

// Scores a fixed set of Gemma 4 multiple-choice tasks using cached decode.

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_MOBILE_QUALITY_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_MOBILE_QUALITY_H_

#include <istream>
#include <string>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/gemma4/gemma4_runtime.h"

namespace litert::tensor::models::gemma4 {

// Reads 24 unique prompts, each prefixed by a letter A-D and a tab, with
// six rows per letter and at most 460 bytes per prompt. Calls predict with
// only the prompt. Returns '1' for an exact trimmed letter match and '0'
// otherwise, in row order. Errors contain no prompts or predictions.
absl::StatusOr<std::string> ScoreMobileTasks(
    std::istream& input,
    absl::FunctionRef<absl::StatusOr<std::string>(absl::string_view)> predict);

// Returns the greedy first answer token for a formatted Gemma prompt.
// Requires a BOS token and at least one further token within max_seq_len.
// Prefills up to 32 tokens, then feeds the remaining prompt through decode.
absl::StatusOr<int> PredictMobileToken(
    absl::Span<const int> tokens, int max_seq_len,
    absl::FunctionRef<absl::StatusOr<int>(absl::Span<const int>)> prefill,
    absl::FunctionRef<absl::StatusOr<int>(int)> decode);

// Returns the text of the first greedy answer token for a user message.
absl::StatusOr<std::string> PredictMobileAnswer(Gemma4Runtime& runtime,
                                                absl::string_view prompt);

}  // namespace litert::tensor::models::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_MODELS_GEMMA4_MOBILE_QUALITY_H_
