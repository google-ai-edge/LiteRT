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

#include "tensor/models/gemma4/mobile_quality.h"

#include <array>
#include <cstddef>
#include <istream>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/models/gemma4/gemma4_runtime.h"
#include "tensor/utils/macros.h"

namespace litert::tensor::models::gemma4 {
namespace {

// Strict RFC 3629 UTF-8 validation (rejects overlong sequences, UTF-16
// surrogates, and code points above U+10FFFF) matching `gguf_metadata.cc`,
// preventing invalid byte sequences from reaching `tokenizers_cpp` across FFI.
bool IsValidUtf8(absl::string_view s) {
  const auto byte = [s](size_t i) { return static_cast<unsigned char>(s[i]); };
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = byte(i);
    if (c < 0x80) {
      ++i;
      continue;
    }
    size_t len = 0;
    unsigned char lo = 0x80;
    unsigned char hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
      len = 2;
    } else if (c >= 0xE0 && c <= 0xEF) {
      len = 3;
      if (c == 0xE0) lo = 0xA0;
      if (c == 0xED) hi = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
      len = 4;
      if (c == 0xF0) lo = 0x90;
      if (c == 0xF4) hi = 0x8F;
    } else {
      return false;
    }
    if (s.size() - i < len || byte(i + 1) < lo || byte(i + 1) > hi) {
      return false;
    }
    for (size_t k = 2; k < len; ++k) {
      if ((byte(i + k) & 0xC0) != 0x80) return false;
    }
    i += len;
  }
  return true;
}

}  // namespace

absl::StatusOr<std::string> ScoreMobileTasks(
    std::istream& input,
    absl::FunctionRef<absl::StatusOr<std::string>(absl::string_view)> predict) {
  std::array<std::string, 24> rows;
  std::array<int, 4> counts = {};
  absl::flat_hash_set<std::string> seen;
  for (std::string& row : rows) {
    // Bound reads even for an unterminated line. Two bytes precede the prompt.
    char buffer[464];
    if (!input.getline(buffer, sizeof(buffer)) || input.eof()) {
      return absl::InvalidArgumentError("Missing or oversized task row");
    }
    row.assign(buffer, input.gcount() - 1);
    if (row.size() < 3) {
      return absl::InvalidArgumentError("Incomplete task row");
    }
    const absl::string_view prompt = absl::string_view(row).substr(2);
    for (unsigned char ch : prompt) {
      if (ch < 32 || ch == 127 || ch == '<' || ch == '>') {
        return absl::InvalidArgumentError("Invalid task character");
      }
    }
    if (!IsValidUtf8(prompt)) {
      return absl::InvalidArgumentError("Invalid UTF-8 in task prompt");
    }
    if (prompt.size() > 460 || row[1] != '\t' || row[0] < 'A' || row[0] > 'D' ||
        absl::StripAsciiWhitespace(prompt) != prompt ||
        !seen.emplace(prompt).second) {
      return absl::InvalidArgumentError("Invalid or duplicate task row");
    }
    ++counts[row[0] - 'A'];
  }
  if (input.peek() != std::istream::traits_type::eof() || input.bad() ||
      counts != std::array<int, 4>{6, 6, 6, 6}) {
    return absl::InvalidArgumentError("Expected 24 balanced tasks");
  }
  std::string correct;
  for (const auto& row : rows) {
    absl::StatusOr<std::string> answer =
        predict(absl::string_view(row).substr(2));
    if (!answer.ok()) {
      return absl::Status(answer.status().code(), "Task prediction failed");
    }
    const absl::string_view letter = absl::StripAsciiWhitespace(*answer);
    correct.push_back(letter.size() == 1 && letter[0] == row[0] ? '1' : '0');
  }
  return correct;
}

absl::StatusOr<int> PredictMobileToken(
    absl::Span<const int> tokens, int max_seq_len,
    absl::FunctionRef<absl::StatusOr<int>(absl::Span<const int>)> prefill,
    absl::FunctionRef<absl::StatusOr<int>(int)> decode) {
  if (max_seq_len < 2 || tokens.size() < 2 ||
      tokens.size() > static_cast<size_t>(max_seq_len) ||
      tokens.front() != kBosToken) {
    return absl::InvalidArgumentError("Invalid Gemma task tokenization");
  }
  // Reuse one prefix shape across questions without requiring the GPU to
  // compile multi-token writes into a nonempty KV cache. Teacher-force the
  // rest of the actual prompt; no padding or generated answers enter the KV.
  constexpr size_t kPrefix = 32;
  const size_t prefix = tokens.size() > kPrefix ? kPrefix : tokens.size() - 1;
  LRT_TENSOR_ASSIGN_OR_RETURN(int answer, prefill(tokens.first(prefix)));
  for (int token : tokens.subspan(prefix)) {
    LRT_TENSOR_ASSIGN_OR_RETURN(answer, decode(token));
  }
  return answer;
}

absl::StatusOr<std::string> PredictMobileAnswer(Gemma4Runtime& runtime,
                                                absl::string_view prompt) {
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const std::vector<int> tokens,
      runtime.Tokenize(Gemma4Runtime::FormatUserTurn(prompt)));
  LRT_TENSOR_ASSIGN_OR_RETURN(
      const int answer,
      PredictMobileToken(
          tokens, runtime.max_seq_len(),
          [&](absl::Span<const int> prefix) {
            return runtime.PrefillNextToken(prefix);
          },
          [&](int token) { return runtime.DecodeNextToken(token); }));
  return runtime.Detokenize(absl::MakeConstSpan(&answer, 1));
}

}  // namespace litert::tensor::models::gemma4
