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

#include "tensor/examples/gemma4/gemma4_tokenizer.h"

#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "tensor/examples/gemma3/tokenizer.h"
#include "tensor/utils/macros.h"
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
#include <cstddef>
#include <limits>

#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "third_party/json/include/nlohmann/json.hpp"
#include "include/tokenizers_cpp.h"  // from @tokenizers_cpp
#endif

namespace litert::tensor::examples::gemma4 {
namespace {

constexpr absl::string_view kSentencePieceFile = "tokenizer.model";
constexpr absl::string_view kHuggingFaceFile = "tokenizer.json";

bool IsFile(const std::filesystem::path& path) {
  std::error_code error;
  return std::filesystem::is_regular_file(path, error);
}

// Returns the tokenizer file in `dir`.
absl::StatusOr<std::string> FindTokenizerIn(const std::filesystem::path& dir) {
  for (const absl::string_view name : {kSentencePieceFile, kHuggingFaceFile}) {
    if (const std::filesystem::path path = dir / std::string(name);
        IsFile(path)) {
      return path.string();
    }
  }
  return absl::NotFoundError(absl::StrCat("Found neither ", kSentencePieceFile,
                                          " nor ", kHuggingFaceFile, " in '",
                                          dir.string(), "'."));
}

#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
// Largest `tokenizer.json` that `ReadFile` accepts. Gemma's is about 30 MiB.
constexpr std::streamoff kMaxTokenizerJsonBytes = std::streamoff{256} << 20;
static_assert(kMaxTokenizerJsonBytes <=
              std::numeric_limits<std::streamsize>::max());

absl::StatusOr<std::string> ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return absl::NotFoundError(absl::StrCat("Can't open '", path, "'."));
  }
  std::string contents;
  const auto read_error = [&path] {
    return absl::DataLossError(absl::StrCat("Can't read '", path, "'."));
  };
  const auto too_large_error = [&path] {
    return absl::InvalidArgumentError(absl::StrCat(
        "'", path, "' is larger than ", kMaxTokenizerJsonBytes, " bytes."));
  };
  if (file.seekg(0, std::ios::end)) {
    const std::streamoff size = file.tellg();
    if (size < 0 || !file.seekg(0)) {
      return read_error();
    }
    if (size > kMaxTokenizerJsonBytes) {
      return too_large_error();
    }
    contents.resize(static_cast<std::string::size_type>(size));
    if (!file.read(contents.data(), static_cast<std::streamsize>(size)) ||
        file.gcount() != size) {
      return read_error();
    }
    return contents;
  }
  // Non-seekable files (e.g. pipes).
  file.clear();
  char buffer[1 << 16];
  while (file.read(buffer, sizeof(buffer)) || file.gcount() > 0) {
    if (file.gcount() >
        kMaxTokenizerJsonBytes - static_cast<std::streamoff>(contents.size())) {
      return too_large_error();
    }
    contents.append(buffer, static_cast<std::string::size_type>(file.gcount()));
  }
  if (file.bad()) {
    return read_error();
  }
  return contents;
}

// Deepest nesting of arrays and objects that `TokenizerJsonChecker` accepts.
// serde_json, which parses `tokenizer.json` for tokenizers_cpp, fails past 127
// levels. Real tokenizers nest fewer than 10 levels.
constexpr int kMaxTokenizerJsonDepth = 64;

// Checks the parts of the `tokenizer.json` schema that tokenizers requires
// without building the JSON value. `tokenizers::Tokenizer::FromBlobJSON`
// aborts the process instead of failing when it can't parse its input, which
// this catches in most cases: e.g. a truncated, deeply nested or wrong JSON
// file, an unknown top-level member or a missing or malformed "model".
// Malformed components (e.g. a "normalizer" of an unknown type) still abort.
class TokenizerJsonChecker : public nlohmann::json_sax<nlohmann::json> {
 public:
  // Returns an error explaining why `json` isn't a tokenizer, if it isn't.
  static absl::Status Check(const std::string& json) {
    TokenizerJsonChecker checker;
    if (!nlohmann::json::sax_parse(json, &checker)) {
      return absl::InvalidArgumentError(checker.error_);
    }
    return checker.CheckModel();
  }

  bool null() override { return OnValue(Kind::kNull); }
  bool boolean(bool) override { return OnValue(Kind::kBoolean); }
  bool number_integer(number_integer_t) override {
    return OnValue(Kind::kNumber);
  }
  bool number_unsigned(number_unsigned_t) override {
    return OnValue(Kind::kNumber);
  }
  bool number_float(number_float_t, const string_t&) override {
    return OnValue(Kind::kNumber);
  }
  bool string(string_t& value) override {
    return OnValue(Kind::kString, &value);
  }
  bool binary(binary_t&) override { return Fail("unexpected binary value"); }
  bool start_object(std::size_t) override {
    return OnValue(Kind::kObject) && Enter();
  }
  bool key(string_t& name) override {
    if (depth_ == 1) {
      top_level_key_ = name;
    } else if (InModel()) {
      model_key_ = name;
    }
    return true;
  }
  bool end_object() override {
    --depth_;
    return true;
  }
  bool start_array(std::size_t) override {
    return OnValue(Kind::kArray) && Enter();
  }
  bool end_array() override {
    --depth_;
    return true;
  }
  bool parse_error(std::size_t position, const std::string&,
                   const nlohmann::detail::exception&) override {
    return Fail(absl::StrCat("invalid JSON at byte ", position));
  }

 private:
  enum class Kind {
    kAbsent,
    kNull,
    kBoolean,
    kNumber,
    kString,
    kObject,
    kArray
  };

  // The "model" members that tokenizers requires for some model type.
  struct Model {
    std::string type;  // Empty unless "type" is a string.
    Kind vocab = Kind::kAbsent;
    Kind merges = Kind::kAbsent;
    Kind unk_token = Kind::kAbsent;
    Kind continuing_subword_prefix = Kind::kAbsent;
    Kind max_input_chars_per_word = Kind::kAbsent;
  };

  bool Fail(std::string error) {
    error_ = std::move(error);
    return false;
  }

  bool Enter() {
    if (++depth_ > kMaxTokenizerJsonDepth) {
      return Fail(absl::StrCat("arrays and objects are nested deeper than ",
                               kMaxTokenizerJsonDepth, " levels"));
    }
    return true;
  }

  // Whether the next value is a member of the "model" object.
  bool InModel() const {
    return depth_ == 2 && has_model_ && top_level_key_ == "model";
  }

  // Called for every value, before `Enter` for arrays and objects.
  bool OnValue(const Kind kind, const string_t* const text = nullptr) {
    if (depth_ == 0) {
      return kind == Kind::kObject || Fail("expected a JSON object");
    }
    if (depth_ == 1) {
      return OnTopLevelValue(kind, text);
    }
    if (InModel()) {
      OnModelValue(kind, text);
    }
    return true;
  }

  bool OnTopLevelValue(const Kind kind, const string_t* const text) {
    const std::string& key = top_level_key_;
    if (key == "model") {
      // Like in tokenizers, the last "model" wins.
      model_ = Model();
      has_model_ = kind == Kind::kObject;
      return has_model_ || Fail("\"model\" isn't an object");
    }
    if (key == "version") {
      return (kind == Kind::kString && *text == "1.0") ||
             Fail("\"version\" isn't \"1.0\"");
    }
    if (key == "added_tokens") {
      return kind == Kind::kArray || Fail("\"added_tokens\" isn't an array");
    }
    if (key == "truncation" || key == "padding" || key == "normalizer" ||
        key == "pre_tokenizer" || key == "post_processor" || key == "decoder") {
      return kind == Kind::kObject || kind == Kind::kNull ||
             Fail(absl::StrCat("\"", key, "\" is neither an object nor null"));
    }
    // tokenizers doesn't skip the values of the members it doesn't know, which
    // makes serde_json fail.
    return Fail(absl::StrCat("unknown member \"", key, "\""));
  }

  void OnModelValue(const Kind kind, const string_t* const text) {
    const std::string& key = model_key_;
    if (key == "type") {
      model_.type = kind == Kind::kString ? *text : "";
    } else if (key == "vocab") {
      model_.vocab = kind;
    } else if (key == "merges") {
      model_.merges = kind;
    } else if (key == "unk_token") {
      model_.unk_token = kind;
    } else if (key == "continuing_subword_prefix") {
      model_.continuing_subword_prefix = kind;
    } else if (key == "max_input_chars_per_word") {
      model_.max_input_chars_per_word = kind;
    }
  }

  // Checks the members that tokenizers requires for the model type.
  absl::Status CheckModel() const {
    if (!has_model_) {
      return absl::InvalidArgumentError(
          "expected a JSON object with a \"model\" member");
    }
    const auto require = [this](const Kind actual, const Kind expected,
                                const absl::string_view member,
                                const absl::string_view what) {
      return actual == expected ? absl::OkStatus()
                                : absl::InvalidArgumentError(absl::StrCat(
                                      "the ", model_.type, " \"model\" has no ",
                                      what, " \"", member, "\""));
    };
    if (model_.type == "BPE") {
      LRT_TENSOR_RETURN_IF_ERROR(
          require(model_.vocab, Kind::kObject, "vocab", "object"));
      return require(model_.merges, Kind::kArray, "merges", "array");
    }
    if (model_.type == "Unigram") {
      return require(model_.vocab, Kind::kArray, "vocab", "array");
    }
    if (model_.type == "WordLevel" || model_.type == "WordPiece") {
      LRT_TENSOR_RETURN_IF_ERROR(
          require(model_.vocab, Kind::kObject, "vocab", "object"));
      LRT_TENSOR_RETURN_IF_ERROR(
          require(model_.unk_token, Kind::kString, "unk_token", "string"));
      if (model_.type == "WordPiece") {
        LRT_TENSOR_RETURN_IF_ERROR(
            require(model_.continuing_subword_prefix, Kind::kString,
                    "continuing_subword_prefix", "string"));
        return require(model_.max_input_chars_per_word, Kind::kNumber,
                       "max_input_chars_per_word", "number");
      }
      return absl::OkStatus();
    }
    return absl::InvalidArgumentError(
        "the \"type\" of \"model\" is none of BPE, Unigram, WordLevel and "
        "WordPiece");
  }

  int depth_ = 0;
  std::string top_level_key_;
  std::string model_key_;
  bool has_model_ = false;
  Model model_;
  std::string error_;
};

// Returns whether `text` is well-formed UTF-8 (no overlong encodings,
// surrogates or code points above U+10FFFF). The Hugging Face backend aborts
// the process on anything else.
bool IsValidUtf8(const absl::string_view text) {
  const auto* p = reinterpret_cast<const unsigned char*>(text.data());
  const unsigned char* const end = p + text.size();
  while (p < end) {
    const unsigned char lead = *p++;
    if (lead < 0x80) {
      continue;
    }
    // Number and range of the first of the continuation bytes.
    int num_continuation_bytes;
    unsigned char min = 0x80;
    unsigned char max = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) {
      num_continuation_bytes = 1;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
      num_continuation_bytes = 2;
      if (lead == 0xE0) {
        min = 0xA0;  // Overlong.
      } else if (lead == 0xED) {
        max = 0x9F;  // Surrogates.
      }
    } else if (lead >= 0xF0 && lead <= 0xF4) {
      num_continuation_bytes = 3;
      if (lead == 0xF0) {
        min = 0x90;  // Overlong.
      } else if (lead == 0xF4) {
        max = 0x8F;  // Above U+10FFFF.
      }
    } else {
      return false;
    }
    if (end - p < num_continuation_bytes || p[0] < min || p[0] > max) {
      return false;
    }
    for (int i = 1; i < num_continuation_bytes; ++i) {
      if ((p[i] & 0xC0) != 0x80) {
        return false;
      }
    }
    p += num_continuation_bytes;
  }
  return true;
}
#endif

}  // namespace

absl::StatusOr<std::string> ResolveTokenizerPath(
    const absl::string_view tokenizer_path,
    const absl::string_view weights_path) {
  if (tokenizer_path.empty()) {
    if (weights_path.empty()) {
      return absl::InvalidArgumentError(
          "Either a tokenizer or a weights path is needed to find the "
          "tokenizer.");
    }
    // The weights are a file or a directory (e.g. a sharded checkpoint).
    const std::filesystem::path weights{std::string(weights_path)};
    std::error_code error;
    return FindTokenizerIn(std::filesystem::is_directory(weights, error)
                               ? weights
                               : weights.parent_path());
  }
  const std::filesystem::path path{std::string(tokenizer_path)};
  std::error_code error;
  if (std::filesystem::is_directory(path, error)) {
    return FindTokenizerIn(path);
  }
  return path.string();
}

absl::StatusOr<Gemma4Tokenizer> Gemma4Tokenizer::Load(
    const absl::string_view tokenizer_path,
    const absl::string_view weights_path) {
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::string path,
                              ResolveTokenizerPath(tokenizer_path, weights_path));
  if (!absl::EndsWith(path, ".json")) {
    LRT_TENSOR_ASSIGN_OR_RETURN(GemmaTokenizerSP sentencepiece,
                                GemmaTokenizerSP::Load(path));
    return Gemma4Tokenizer(
        std::make_unique<GemmaTokenizerSP>(std::move(sentencepiece)));
  }

#ifndef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
  return absl::UnimplementedError(absl::StrCat(
      "Hugging Face tokenizer.json ('", path,
      "') requires tokenizers_cpp, which is not enabled in this build; "
      "pass a SentencePiece tokenizer.model instead."));
#else
  LRT_TENSOR_ASSIGN_OR_RETURN(const std::string json, ReadFile(path));
  if (json.empty()) {
    return absl::InvalidArgumentError(absl::StrCat("'", path, "' is empty."));
  }
  if (const absl::Status valid = TokenizerJsonChecker::Check(json);
      !valid.ok()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "'", path, "' isn't a Hugging Face tokenizer.json: ", valid.message(),
        "."));
  }
  // `FromBlobJSON` never returns null: it aborts on errors.
  std::unique_ptr<tokenizers::Tokenizer> huggingface =
      tokenizers::Tokenizer::FromBlobJSON(json);
  ABSL_LOG(INFO) << "Loaded Hugging Face tokenizer with "
                 << huggingface->GetVocabSize() << " tokens";
  return Gemma4Tokenizer(std::move(huggingface));
#endif
}

std::vector<int32_t> Gemma4Tokenizer::Encode(const absl::string_view text,
                                             const bool add_bos) const {
  if (sentencepiece_ != nullptr) {
    return sentencepiece_->Encode(std::string(text), add_bos);
  }
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
  if (!IsValidUtf8(text)) {
    ABSL_LOG(WARNING) << "Can't encode text that isn't valid UTF-8.";
    return {};
  }
  // `Encode` doesn't add the special tokens of the Hugging Face post-processor
  // (Gemma's doesn't add any anyway).
  std::vector<int32_t> ids;
  {
    absl::MutexLock lock(*mutex_);
    ids = huggingface_->Encode(std::string(text));
  }
  if (!add_bos) {
    return ids;
  }
  std::vector<int32_t> tokens;
  tokens.reserve(ids.size() + 1);
  tokens.push_back(kBosToken);
  tokens.insert(tokens.end(), ids.begin(), ids.end());
  return tokens;
#else
  return {};
#endif
}

std::string Gemma4Tokenizer::Decode(
    const absl::Span<const int32_t> tokens) const {
  if (tokens.empty()) {
    // tokenizers_cpp would pass a null pointer to Rust.
    return "";
  }
  const std::vector<int32_t> ids(tokens.begin(), tokens.end());
  if (sentencepiece_ != nullptr) {
    return sentencepiece_->Decode(ids);
  }
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
  absl::MutexLock lock(*mutex_);
  return huggingface_->Decode(ids);
#else
  return "";
#endif
}

std::string Gemma4Tokenizer::DecodeToken(const int32_t token) const {
  if (sentencepiece_ != nullptr) {
    return sentencepiece_->DecodeToken(token);
  }
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
  absl::MutexLock lock(*mutex_);
  return huggingface_->Decode({token});
#else
  return "";
#endif
}

std::string Gemma4Tokenizer::TokenBytes(const int32_t token) const {
  if (sentencepiece_ != nullptr) {
    return sentencepiece_->TokenBytes(token);
  }
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
  // Unknown tokens, including the IDs past the vocabulary, have no piece. Added
  // tokens can have IDs past `GetVocabSize()`.
  std::string piece;
  if (token >= 0) {
    // `DecodeToken` below takes the lock again, so only hold it here.
    absl::MutexLock lock(*mutex_);
    piece = huggingface_->IdToToken(token);
  }
  if (piece.empty()) {
    return "";
  }
  // Byte fallback tokens are spelled "<0xHH>", like in SentencePiece.
  if (const std::optional<char> byte = ParseByteFallbackPiece(piece);
      byte.has_value()) {
    return std::string(1, *byte);
  }
  return DecodeToken(token);
#else
  return "";
#endif
}

}  // namespace litert::tensor::examples::gemma4
