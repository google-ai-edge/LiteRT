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

#ifndef THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_TOKENIZER_H_
#define THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_TOKENIZER_H_

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/gemma3/tokenizer.h"
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "include/tokenizers_cpp.h"  // from @tokenizers_cpp
#endif

namespace litert::tensor::examples::gemma4 {

// Returns the tokenizer file to load:
//
// - `tokenizer_path` if it is a file;
// - `tokenizer.model`, else `tokenizer.json`, in `tokenizer_path` if it is a
//   directory;
// - `tokenizer.model`, else `tokenizer.json`, in `weights_path` if it is a
//   directory, or next to it, if `tokenizer_path` is empty.
//
// `tokenizer.model` comes first because it loads faster than the much larger
// `tokenizer.json`. Both give the same token IDs.
absl::StatusOr<std::string> ResolveTokenizerPath(
    absl::string_view tokenizer_path, absl::string_view weights_path);

// Gemma 4 tokenizer, backed by either a SentencePiece model
// (`tokenizer.model`) or a Hugging Face tokenizer (`tokenizer.json`, which is
// what Hugging Face checkpoints ship).
//
// Thread-safe: the Hugging Face backend reuses internal buffers, so its calls
// are serialized.
//
// `Load` rejects a `tokenizer.json` that is malformed, nested deeper than 64
// levels or has no valid "model", but the Hugging Face backend still aborts
// the process instead of returning an error on other invalid tokenizers (e.g.
// with an unknown "normalizer" type), so only load trusted files.
class Gemma4Tokenizer {
 public:
  static constexpr int32_t kPadToken = GemmaTokenizerSP::kPadToken;
  static constexpr int32_t kEosToken = GemmaTokenizerSP::kEosToken;
  static constexpr int32_t kBosToken = GemmaTokenizerSP::kBosToken;

  // Movable, not copyable.
  Gemma4Tokenizer(Gemma4Tokenizer&&) = default;
  Gemma4Tokenizer& operator=(Gemma4Tokenizer&&) = default;

  // Loads the tokenizer that `ResolveTokenizerPath` finds. Files ending in
  // `.json` are Hugging Face tokenizers, other files SentencePiece models.
  static absl::StatusOr<Gemma4Tokenizer> Load(
      absl::string_view tokenizer_path, absl::string_view weights_path = "");

  // Encodes `text`, preceded by a single `kBosToken` if `add_bos`.
  //
  // Neither backend adds special tokens itself. Returns no token at all (not
  // even `kBosToken`) when encoding fails, e.g. when the Hugging Face backend
  // gets text that isn't valid UTF-8.
  std::vector<int32_t> Encode(absl::string_view text, bool add_bos) const;

  // Decodes `tokens` to text.
  std::string Decode(absl::Span<const int32_t> tokens) const;

  // Decodes a single token to text.
  std::string DecodeToken(int32_t token) const;

  // Returns the bytes that `token` stands for: its text, or the single byte of
  // a byte fallback token (`<0xHH>`), which can be part of a multi-byte UTF-8
  // character. Unlike `DecodeToken`, concatenating the bytes of the generated
  // tokens gives valid UTF-8 text. Returns an empty string for out of range
  // tokens.
  std::string TokenBytes(int32_t token) const;

 private:
  explicit Gemma4Tokenizer(std::unique_ptr<GemmaTokenizerSP> sentencepiece)
      : sentencepiece_(std::move(sentencepiece)) {}
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
  explicit Gemma4Tokenizer(std::unique_ptr<tokenizers::Tokenizer> huggingface)
      : mutex_(std::make_unique<absl::Mutex>()),
        huggingface_(std::move(huggingface)) {}
#endif

  // Exactly one of them is set.
  std::unique_ptr<GemmaTokenizerSP> sentencepiece_;
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
  // Serializes the calls to `huggingface_`. Held by pointer to keep the class
  // movable.
  std::unique_ptr<absl::Mutex> mutex_;
  std::unique_ptr<tokenizers::Tokenizer> huggingface_;
#endif
};

}  // namespace litert::tensor::examples::gemma4

#endif  // THIRD_PARTY_ODML_LITERT_TENSOR_EXAMPLES_GEMMA4_GEMMA4_TOKENIZER_H_
