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

#include "tensor/examples/gemma3/tokenizer.h"

#include <cstdint>
#include <fstream>
#include <ios>
#include <optional>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "tensor/utils/matchers.h"
#include "sentencepiece_model.pb.h"  // from @sentencepiece

namespace litert::tensor::examples {
namespace {

using ::sentencepiece::ModelProto;
using ::sentencepiece::TrainerSpec;
using ::testing::IsEmpty;

// Ids of the pieces of the model written by `WriteByteFallbackModel`.
constexpr int32_t kBosId = 2;
constexpr int32_t kFirstByteId = 4;  // "<0x00>", followed by the other bytes.
constexpr int32_t kLetterAId = kFirstByteId + 256;

// Writes a SentencePiece model with Gemma's special tokens, the 256 byte
// fallback pieces and the letter "a", and returns its path.
std::string WriteByteFallbackModel() {
  ModelProto model;
  const auto add_piece = [&model](const std::string& piece,
                                  const ModelProto::SentencePiece::Type type) {
    ModelProto::SentencePiece* sentence_piece = model.add_pieces();
    sentence_piece->set_piece(piece);
    sentence_piece->set_type(type);
    sentence_piece->set_score(type == ModelProto::SentencePiece::NORMAL ? -1.0f
                                                                        : 0.0f);
  };
  add_piece("<pad>", ModelProto::SentencePiece::CONTROL);
  add_piece("<eos>", ModelProto::SentencePiece::CONTROL);
  add_piece("<bos>", ModelProto::SentencePiece::CONTROL);
  add_piece("<unk>", ModelProto::SentencePiece::UNKNOWN);
  for (int byte = 0; byte < 256; ++byte) {
    add_piece(absl::StrFormat("<0x%02X>", byte),
              ModelProto::SentencePiece::BYTE);
  }
  add_piece("a", ModelProto::SentencePiece::NORMAL);

  TrainerSpec& trainer_spec = *model.mutable_trainer_spec();
  trainer_spec.set_model_type(TrainerSpec::UNIGRAM);
  trainer_spec.set_vocab_size(model.pieces_size());
  trainer_spec.set_byte_fallback(true);
  trainer_spec.set_pad_id(0);
  trainer_spec.set_eos_id(1);
  trainer_spec.set_bos_id(kBosId);
  trainer_spec.set_unk_id(3);
  model.mutable_normalizer_spec()->set_name("identity");
  model.mutable_normalizer_spec()->set_add_dummy_prefix(false);

  const std::string path =
      absl::StrCat(testing::TempDir(), "/byte_fallback_tokenizer.model");
  std::ofstream file(path, std::ios::binary);
  file << model.SerializeAsString();
  return path;
}

TEST(GemmaTokenizerSPTest, TokenBytesKeepTheBytesOfMultiByteCharacters) {
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const GemmaTokenizerSP tokenizer,
      GemmaTokenizerSP::Load(WriteByteFallbackModel()));
  // "é" is U+00E9, i.e. 0xC3 0xA9 in UTF-8.
  const int32_t first_byte = kFirstByteId + 0xC3;
  const int32_t second_byte = kFirstByteId + 0xA9;

  EXPECT_EQ(tokenizer.TokenBytes(first_byte), "\xC3");
  EXPECT_EQ(tokenizer.TokenBytes(second_byte), "\xA9");
  EXPECT_EQ(absl::StrCat(tokenizer.TokenBytes(first_byte),
                         tokenizer.TokenBytes(second_byte)),
            "\xC3\xA9");
  // Decoding the bytes one at a time can't give "é" back.
  EXPECT_NE(absl::StrCat(tokenizer.DecodeToken(first_byte),
                         tokenizer.DecodeToken(second_byte)),
            "\xC3\xA9");
}

TEST(GemmaTokenizerSPTest, TokenBytesOfOtherTokens) {
  LRT_TENSOR_ASSERT_OK_AND_ASSIGN(
      const GemmaTokenizerSP tokenizer,
      GemmaTokenizerSP::Load(WriteByteFallbackModel()));

  EXPECT_EQ(tokenizer.TokenBytes(kLetterAId), "a");
  EXPECT_EQ(tokenizer.TokenBytes(kFirstByteId + 'z'), "z");
  EXPECT_THAT(tokenizer.TokenBytes(kBosId), IsEmpty());
  EXPECT_THAT(tokenizer.TokenBytes(-1), IsEmpty());
  EXPECT_THAT(tokenizer.TokenBytes(tokenizer.VocabSize()), IsEmpty());
  EXPECT_THAT(tokenizer.DecodeToken(tokenizer.VocabSize()), IsEmpty());
  EXPECT_THAT(tokenizer.DecodeToken(-1), IsEmpty());
  // The NUL byte is a byte, not an empty string.
  EXPECT_EQ(tokenizer.TokenBytes(kFirstByteId), std::string(1, '\0'));
}

TEST(ParseByteFallbackPieceTest, OnlyParsesTwoHexDigits) {
  EXPECT_EQ(ParseByteFallbackPiece("<0x00>"), '\0');
  EXPECT_EQ(ParseByteFallbackPiece("<0x41>"), 'A');
  EXPECT_EQ(ParseByteFallbackPiece("<0xc3>"), '\xC3');
  EXPECT_EQ(ParseByteFallbackPiece("<0xFF>"), '\xFF');
  for (const absl::string_view piece :
       {"<0x-1>", "<0x+1>", "<0x 1>", "<0x1 >", "<0x1>", "<0x041>", "<0x0x41>",
        "<0xGG>", "0x41", "<0x41", "0x41>", "<41>", "A", ""}) {
    EXPECT_EQ(ParseByteFallbackPiece(piece), std::nullopt) << piece;
  }
}

}  // namespace
}  // namespace litert::tensor::examples
