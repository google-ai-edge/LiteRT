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

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <string>
#include <thread>  // NOLINT
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/utils/matchers.h"
#include "sentencepiece_model.pb.h"  // from @sentencepiece

namespace litert::tensor::examples::gemma4 {
namespace {

#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
using ::absl_testing::IsOk;
using ::testing::Each;
#endif
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::sentencepiece::ModelProto;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

// A tiny tokenizer with the structure of Gemma's `tokenizer.json`: spaces
// become "▁", byte level BPE with byte fallback and no post-processor special
// tokens.
constexpr absl::string_view kTokenizerJson = R"json({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<pad>", "single_word": false, "lstrip": false,
     "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<eos>", "single_word": false, "lstrip": false,
     "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<bos>", "single_word": false, "lstrip": false,
     "rstrip": false, "normalized": false, "special": true},
    {"id": 3, "content": "<unk>", "single_word": false, "lstrip": false,
     "rstrip": false, "normalized": false, "special": true},
    {"id": 13, "content": "<|turn>", "single_word": false, "lstrip": false,
     "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {"type": "Replace", "pattern": {"String": " "},
                 "content": "\u2581"},
  "pre_tokenizer": {"type": "Split", "pattern": {"String": " "},
                    "behavior": "MergedWithPrevious", "invert": false},
  "post_processor": {
    "type": "TemplateProcessing",
    "single": [{"Sequence": {"id": "A", "type_id": 0}}],
    "pair": [{"Sequence": {"id": "A", "type_id": 0}},
             {"Sequence": {"id": "B", "type_id": 1}}],
    "special_tokens": {}
  },
  "decoder": {"type": "Sequence", "decoders": [
    {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
    {"type": "ByteFallback"},
    {"type": "Fuse"}
  ]},
  "model": {
    "type": "BPE", "dropout": null, "unk_token": "<unk>",
    "continuing_subword_prefix": null, "end_of_word_suffix": null,
    "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
    "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "h": 4, "i": 5,
              "\u2581": 6, "y": 7, "o": 8, "hi": 9, "\u2581y": 10,
              "\u2581yo": 11, "<0x7A>": 12, "<|turn>": 13, "<0xC3>": 14,
              "<0xA9>": 15},
    "merges": ["h i", "\u2581 y", "\u2581y o"]
  }
})json";

// Creates an empty directory for the test.
std::filesystem::path MakeTestDir(absl::string_view name) {
  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / std::string(name);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

void WriteFile(const std::filesystem::path& path, absl::string_view contents) {
  std::ofstream file(path, std::ios::binary);
  file << contents;
}

#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
TEST(Gemma4TokenizerTest, HuggingFaceTokenizerAddsBosOnce) {
  const std::filesystem::path dir = MakeTestDir("hf_bos");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load((dir / "tokenizer.json").string()));

  EXPECT_THAT(tokenizer.Encode("hi yo", /*add_bos=*/true),
              ElementsAre(Gemma4Tokenizer::kBosToken, 9, 11));
  EXPECT_THAT(tokenizer.Encode("hi yo", /*add_bos=*/false), ElementsAre(9, 11));
  // 'z' isn't in the vocabulary and falls back to its byte.
  EXPECT_THAT(tokenizer.Encode("hiz", /*add_bos=*/false), ElementsAre(9, 12));
}

TEST(Gemma4TokenizerTest, HuggingFaceTokenizerDecodes) {
  const std::filesystem::path dir = MakeTestDir("hf_decode");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load((dir / "tokenizer.json").string()));

  const int32_t tokens[] = {9, 11, 12};
  EXPECT_EQ(tokenizer.Decode(tokens), "hi yoz");
  EXPECT_EQ(tokenizer.DecodeToken(11), " yo");
}

TEST(Gemma4TokenizerTest, HuggingFaceTokenizerHandlesEmptyInputs) {
  const std::filesystem::path dir = MakeTestDir("hf_empty");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load((dir / "tokenizer.json").string()));

  EXPECT_THAT(tokenizer.Decode({}), IsEmpty());
  EXPECT_THAT(tokenizer.Encode("", /*add_bos=*/false), IsEmpty());
  EXPECT_THAT(tokenizer.Encode("", /*add_bos=*/true),
              ElementsAre(Gemma4Tokenizer::kBosToken));
}

TEST(Gemma4TokenizerTest, HuggingFaceTokenizerKeepsTurnMarkers) {
  const std::filesystem::path dir = MakeTestDir("hf_turn");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load((dir / "tokenizer.json").string()));

  // `FormatPrompt` relies on both: the marker text is decoded as is and
  // encoded back to its single token.
  EXPECT_EQ(tokenizer.DecodeToken(13), "<|turn>");
  EXPECT_THAT(tokenizer.Encode("<|turn>hi", /*add_bos=*/false),
              ElementsAre(13, 9));
}

// Generated tokens are printed one at a time: the bytes of a character split
// over byte fallback tokens must be kept as is until the character completes.
TEST(Gemma4TokenizerTest, HuggingFaceTokenBytesKeepMultiByteCharacters) {
  const std::filesystem::path dir = MakeTestDir("hf_token_bytes");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load((dir / "tokenizer.json").string()));

  // "é" (U+00E9, 0xC3 0xA9 in UTF-8) isn't in the vocabulary.
  ASSERT_THAT(tokenizer.Encode("\xC3\xA9", /*add_bos=*/false),
              ElementsAre(14, 15));
  EXPECT_EQ(tokenizer.TokenBytes(14), "\xC3");
  EXPECT_EQ(tokenizer.TokenBytes(15), "\xA9");
  EXPECT_NE(absl::StrCat(tokenizer.DecodeToken(14), tokenizer.DecodeToken(15)),
            "\xC3\xA9");

  EXPECT_EQ(tokenizer.TokenBytes(12), "z");
  EXPECT_EQ(tokenizer.TokenBytes(11), " yo");
  EXPECT_EQ(tokenizer.TokenBytes(13), "<|turn>");
  EXPECT_EQ(tokenizer.TokenBytes(-1), "");
  EXPECT_EQ(tokenizer.TokenBytes(16), "");
}

TEST(Gemma4TokenizerTest, LoadsTokenizerNextToTheWeights) {
  const std::filesystem::path dir = MakeTestDir("next_to_weights");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load(/*tokenizer_path=*/"",
                            (dir / "model.safetensors").string()));
  EXPECT_THAT(tokenizer.Encode("hi", /*add_bos=*/true),
              ElementsAre(Gemma4Tokenizer::kBosToken, 9));

  // A directory works too.
  EXPECT_THAT(Gemma4Tokenizer::Load(dir.string()), IsOk());
}

TEST(Gemma4TokenizerTest, HuggingFaceTokenizerRejectsInvalidUtf8) {
  const std::filesystem::path dir = MakeTestDir("hf_utf8");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load((dir / "tokenizer.json").string()));

  // Valid multi-byte sequences are encoded.
  EXPECT_THAT(tokenizer.Encode("\u2581yo", /*add_bos=*/false), ElementsAre(11));
  // Invalid ones return no token at all instead of aborting.
  for (const absl::string_view text : {
           absl::string_view("hi\xff"),            // Invalid byte.
           absl::string_view("hi\xe2\x96"),        // Truncated sequence.
           absl::string_view("\xc0\xaf"),          // Overlong encoding.
           absl::string_view("\xe0\x80\xaf"),      // Overlong encoding.
           absl::string_view("\xed\xa0\x80"),      // Surrogate.
           absl::string_view("\xf4\x90\x80\x80"),  // Above U+10FFFF.
           absl::string_view("\x80"),              // Lone continuation byte.
       }) {
    EXPECT_THAT(tokenizer.Encode(text, /*add_bos=*/true), IsEmpty());
  }
}

TEST(Gemma4TokenizerTest, HuggingFaceTokenizerIsThreadSafe) {
  const std::filesystem::path dir = MakeTestDir("hf_threads");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load((dir / "tokenizer.json").string()));

  std::vector<std::thread> threads;
  std::vector<int> num_errors(4, 0);
  for (size_t t = 0; t < num_errors.size(); ++t) {
    threads.emplace_back([&tokenizer, &errors = num_errors[t]] {
      for (int i = 0; i < 100; ++i) {
        errors += tokenizer.DecodeToken(11) != " yo";
        errors += tokenizer.Encode("hi", /*add_bos=*/false) !=
                  std::vector<int32_t>{9};
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  EXPECT_THAT(num_errors, Each(0));
}

TEST(Gemma4TokenizerTest, InvalidHuggingFaceTokenizerIsRejected) {
  const std::filesystem::path dir = MakeTestDir("hf_invalid");
  const std::filesystem::path path = dir / "tokenizer.json";
  for (const absl::string_view json : {
           absl::string_view("not json"),
           // Truncated.
           kTokenizerJson.substr(0, kTokenizerJson.size() / 2),
           absl::string_view(R"json([{"model": {}}])json"),
           // E.g. config.json.
           absl::string_view(R"json({"vocab_size": 14})json"),
           // "model" must be a top-level member.
           absl::string_view(R"json({"config": {"model": {}}})json"),
           absl::string_view(R"json("model")json"),
           absl::string_view(R"json({"model": null})json"),
           absl::string_view(R"json({"model": []})json"),
           absl::string_view(R"json({"model": {}})json"),
           absl::string_view(R"json({"model": {"type": 1}})json"),
           absl::string_view(R"json({"model": {"type": "Foo"}})json"),
           absl::string_view(
               R"json({"model": {"type": "BPE", "vocab": {}}})json"),
           absl::string_view(
               R"json({"model": {"type": "BPE", "vocab": [],
                                 "merges": []}})json"),
           absl::string_view(
               R"json({"model": {"type": "Unigram", "vocab": {}}})json"),
           absl::string_view(
               R"json({"model": {"type": "WordLevel", "vocab": {}}})json"),
           absl::string_view(
               R"json({"model": {"type": "WordPiece", "vocab": {},
                                 "unk_token": "[UNK]"}})json"),
           // The last "model" wins.
           absl::string_view(
               R"json({"model": {"type": "BPE", "vocab": {}, "merges": []},
                       "model": null})json"),
           absl::string_view(
               R"json({"version": "2.0",
                       "model": {"type": "BPE", "vocab": {},
                                 "merges": []}})json"),
           absl::string_view(
               R"json({"added_tokens": null,
                       "model": {"type": "BPE", "vocab": {},
                                 "merges": []}})json"),
           // tokenizers fails on unknown members.
           absl::string_view(
               R"json({"extra": 1,
                       "model": {"type": "BPE", "vocab": {},
                                 "merges": []}})json"),
           absl::string_view(
               R"json({"normalizer": "NFC",
                       "model": {"type": "BPE", "vocab": {},
                                 "merges": []}})json"),
       }) {
    WriteFile(path, json);
    EXPECT_THAT(Gemma4Tokenizer::Load(path.string()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("isn't a Hugging Face tokenizer.json")))
        << json;
  }
}

TEST(Gemma4TokenizerTest, MinimalHuggingFaceTokenizersAreLoaded) {
  const std::filesystem::path dir = MakeTestDir("hf_minimal");
  const std::filesystem::path path = dir / "tokenizer.json";
  for (const absl::string_view json : {
           absl::string_view(
               R"json({"model": {"type": "BPE", "vocab": {"a": 0},
                                 "merges": []}})json"),
           absl::string_view(
               R"json({"model": {"type": "Unigram",
                                 "vocab": [["a", 0.0]]}})json"),
           absl::string_view(
               R"json({"model": {"type": "WordLevel", "vocab": {"a": 0},
                                 "unk_token": "a"}})json"),
           absl::string_view(
               R"json({"model": {"type": "WordPiece", "vocab": {"a": 0},
                                 "unk_token": "a",
                                 "continuing_subword_prefix": "##",
                                 "max_input_chars_per_word": 100}})json"),
       }) {
    WriteFile(path, json);
    EXPECT_THAT(Gemma4Tokenizer::Load(path.string()), IsOk()) << json;
  }
}

// Returns a JSON object without "model" that nests arrays and objects `depth`
// levels deep in total.
std::string NestedJson(const int depth) {
  return "{\"normalizer\": {\"x\": " + std::string(depth - 2, '[') +
         std::string(depth - 2, ']') + "}}";
}

TEST(Gemma4TokenizerTest, DeeplyNestedHuggingFaceTokenizerIsRejected) {
  const std::filesystem::path dir = MakeTestDir("hf_nested");
  const std::filesystem::path path = dir / "tokenizer.json";

  WriteFile(path, NestedJson(64));
  EXPECT_THAT(Gemma4Tokenizer::Load(path.string()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("with a \"model\" member")));

  for (const std::string& json :
       {NestedJson(65),
        "{\"normalizer\": {\"x\": " + std::string(1'000'000, '[')}) {
    WriteFile(path, json);
    EXPECT_THAT(Gemma4Tokenizer::Load(path.string()),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         HasSubstr("nested deeper than 64 levels")));
  }
}
#else
TEST(Gemma4TokenizerTest,
     HuggingFaceTokenizerReturnsUnimplementedWithoutTokenizersCpp) {
  const std::filesystem::path dir = MakeTestDir("hf_unimplemented");
  WriteFile(dir / "tokenizer.json", kTokenizerJson);
  EXPECT_THAT(Gemma4Tokenizer::Load((dir / "tokenizer.json").string()),
              StatusIs(absl::StatusCode::kUnimplemented));
}
#endif  // LITERT_GEMMA4_WITH_TOKENIZERS_CPP

// Writes a SentencePiece model with the special tokens and pieces of
// `kTokenizerJson`, which give the same token IDs.
void WriteSentencePieceModel(const std::filesystem::path& path) {
  ModelProto model;
  const auto add_piece = [&model](const std::string& piece,
                                  const ModelProto::SentencePiece::Type type,
                                  const float score = 0.0f) {
    ModelProto::SentencePiece* sentence_piece = model.add_pieces();
    sentence_piece->set_piece(piece);
    sentence_piece->set_type(type);
    sentence_piece->set_score(score);
  };
  add_piece("<pad>", ModelProto::SentencePiece::CONTROL);
  add_piece("<eos>", ModelProto::SentencePiece::CONTROL);
  add_piece("<bos>", ModelProto::SentencePiece::CONTROL);
  add_piece("<unk>", ModelProto::SentencePiece::UNKNOWN);
  // The merged pieces score higher, which makes them win.
  for (const char* piece : {"h", "i", "\u2581", "y", "o"}) {
    add_piece(piece, ModelProto::SentencePiece::NORMAL, -3.0f);
  }
  add_piece("hi", ModelProto::SentencePiece::NORMAL, -1.0f);
  add_piece("\u2581y", ModelProto::SentencePiece::NORMAL, -2.0f);
  add_piece("\u2581yo", ModelProto::SentencePiece::NORMAL, -1.0f);

  using ::sentencepiece::TrainerSpec;
  TrainerSpec& trainer_spec = *model.mutable_trainer_spec();
  trainer_spec.set_model_type(TrainerSpec::UNIGRAM);
  trainer_spec.set_vocab_size(model.pieces_size());
  trainer_spec.set_pad_id(Gemma4Tokenizer::kPadToken);
  trainer_spec.set_eos_id(Gemma4Tokenizer::kEosToken);
  trainer_spec.set_bos_id(Gemma4Tokenizer::kBosToken);
  trainer_spec.set_unk_id(3);
  model.mutable_normalizer_spec()->set_name("identity");
  model.mutable_normalizer_spec()->set_add_dummy_prefix(false);
  model.mutable_normalizer_spec()->set_remove_extra_whitespaces(false);
  WriteFile(path, model.SerializeAsString());
}

TEST(Gemma4TokenizerTest, SentencePieceTokenizerEncodesAndDecodes) {
  const std::filesystem::path dir = MakeTestDir("sp");
  WriteSentencePieceModel(dir / "tokenizer.model");

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer tokenizer,
      Gemma4Tokenizer::Load((dir / "tokenizer.model").string()));

  EXPECT_THAT(tokenizer.Encode("hi yo", /*add_bos=*/true),
              ElementsAre(Gemma4Tokenizer::kBosToken, 9, 11));
  EXPECT_THAT(tokenizer.Encode("hi yo", /*add_bos=*/false), ElementsAre(9, 11));
  const int32_t tokens[] = {9, 11};
  EXPECT_EQ(tokenizer.Decode(tokens), "hi yo");
  EXPECT_EQ(tokenizer.DecodeToken(9), "hi");

  EXPECT_THAT(tokenizer.Decode({}), IsEmpty());
  EXPECT_THAT(tokenizer.Encode("", /*add_bos=*/false), IsEmpty());
  EXPECT_THAT(tokenizer.Encode("", /*add_bos=*/true),
              ElementsAre(Gemma4Tokenizer::kBosToken));
}

TEST(Gemma4TokenizerTest, LoadsSentencePieceTokenizerFirst) {
  const std::filesystem::path dir = MakeTestDir("sp_first");
  WriteSentencePieceModel(dir / "tokenizer.model");
  // An empty tokenizer.json fails to load.
  WriteFile(dir / "tokenizer.json", "");

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(const Gemma4Tokenizer from_dir,
                                  Gemma4Tokenizer::Load(dir.string()));
  EXPECT_THAT(from_dir.Encode("hi", /*add_bos=*/false), ElementsAre(9));

  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const Gemma4Tokenizer next_to_weights,
      Gemma4Tokenizer::Load(/*tokenizer_path=*/"",
                            (dir / "model.safetensors").string()));
  EXPECT_THAT(next_to_weights.Encode("hi", /*add_bos=*/false), ElementsAre(9));
}

TEST(Gemma4TokenizerTest, InvalidSentencePieceModelIsRejected) {
  const std::filesystem::path dir = MakeTestDir("sp_invalid");
  WriteFile(dir / "tokenizer.model", "not a model");
  EXPECT_THAT(Gemma4Tokenizer::Load((dir / "tokenizer.model").string()),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(Gemma4TokenizerTest, ResolvesTokenizerPath) {
  const std::filesystem::path dir = MakeTestDir("resolve");
  const std::string weights = (dir / "model.safetensors").string();

  EXPECT_THAT(
      ResolveTokenizerPath("", weights),
      StatusIs(absl::StatusCode::kNotFound,
               HasSubstr("neither tokenizer.model nor tokenizer.json")));

  WriteFile(dir / "tokenizer.json", "{}");
  EXPECT_THAT(ResolveTokenizerPath("", weights),
              IsOkAndHolds((dir / "tokenizer.json").string()));
  EXPECT_THAT(ResolveTokenizerPath(dir.string(), ""),
              IsOkAndHolds((dir / "tokenizer.json").string()));

  // The weights may be a directory.
  EXPECT_THAT(ResolveTokenizerPath("", dir.string()),
              IsOkAndHolds((dir / "tokenizer.json").string()));

  // tokenizer.model is preferred.
  WriteFile(dir / "tokenizer.model", "");
  EXPECT_THAT(ResolveTokenizerPath("", weights),
              IsOkAndHolds((dir / "tokenizer.model").string()));

  // Explicit files are used as is.
  EXPECT_THAT(ResolveTokenizerPath("/some/tokenizer.json", weights),
              IsOkAndHolds("/some/tokenizer.json"));

  EXPECT_THAT(ResolveTokenizerPath("", ""),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(Gemma4TokenizerTest, MissingOrEmptyFilesAreRejected) {
  const std::filesystem::path dir = MakeTestDir("missing");
  EXPECT_THAT(Gemma4Tokenizer::Load((dir / "tokenizer.model").string()),
              StatusIs(absl::StatusCode::kNotFound));
#ifdef LITERT_GEMMA4_WITH_TOKENIZERS_CPP
  EXPECT_THAT(Gemma4Tokenizer::Load((dir / "tokenizer.json").string()),
              StatusIs(absl::StatusCode::kNotFound));

  WriteFile(dir / "tokenizer.json", "");
  EXPECT_THAT(Gemma4Tokenizer::Load((dir / "tokenizer.json").string()),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("empty")));
#endif
}

}  // namespace
}  // namespace litert::tensor::examples::gemma4
