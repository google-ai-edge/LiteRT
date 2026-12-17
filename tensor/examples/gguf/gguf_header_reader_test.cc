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

#include "tensor/examples/gguf/gguf_header_reader.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ggml.h"  // from @llama_cpp
#include "gguf.h"  // from @llama_cpp
#include "tensor/utils/matchers.h"  // IWYU pragma: keep

namespace litert::tensor {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::Not;
using ::testing::Optional;

template <typename T>
void AppendPod(std::vector<uint8_t>& buf, T val) {
  const auto* p = reinterpret_cast<const uint8_t*>(&val);
  buf.insert(buf.end(), p, p + sizeof(T));
}

void AppendStr(std::vector<uint8_t>& buf, absl::string_view s) {
  AppendPod<uint64_t>(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

std::vector<uint8_t> BuildSampleGguf(uint32_t alignment = 64) {
  std::vector<uint8_t> buf;
  buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
  AppendPod<uint32_t>(buf, 3);  // version
  AppendPod<int64_t>(buf, 2);   // n_tensors
  AppendPod<int64_t>(buf, 6);   // n_kv

  // KV 0: string
  AppendStr(buf, "general.architecture");
  AppendPod<uint32_t>(buf, GGUF_TYPE_STRING);
  AppendStr(buf, "gemma4");

  // KV 1: uint32 alignment
  AppendStr(buf, "general.alignment");
  AppendPod<uint32_t>(buf, GGUF_TYPE_UINT32);
  AppendPod<uint32_t>(buf, alignment);

  // KV 2: float32
  AppendStr(buf, "gemma4.rope.freq_base");
  AppendPod<uint32_t>(buf, GGUF_TYPE_FLOAT32);
  AppendPod<float>(buf, 1000000.0f);

  // KV 3: bool
  AppendStr(buf, "gemma4.use_double_wide_mlp");
  AppendPod<uint32_t>(buf, GGUF_TYPE_BOOL);
  AppendPod<int8_t>(buf, 1);

  // KV 4: int32 array
  AppendStr(buf, "tokenizer.ggml.eos_token_id");
  AppendPod<uint32_t>(buf, GGUF_TYPE_ARRAY);
  AppendPod<uint32_t>(buf, GGUF_TYPE_INT32);
  AppendPod<uint64_t>(buf, 2);
  AppendPod<int32_t>(buf, 1);
  AppendPod<int32_t>(buf, 106);

  // KV 5: string array (12 entries to test truncation formatting)
  AppendStr(buf, "tokenizer.ggml.tokens");
  AppendPod<uint32_t>(buf, GGUF_TYPE_ARRAY);
  AppendPod<uint32_t>(buf, GGUF_TYPE_STRING);
  AppendPod<uint64_t>(buf, 12);
  for (int i = 0; i < 12; ++i) {
    AppendStr(buf, i == 5 ? "<turn|>" : absl::StrCat("tok_", i));
  }

  // Tensor 0: 16x4 F32 (256 bytes, padded to alignment)
  AppendStr(buf, "blk.0.attn_q.weight");
  AppendPod<uint32_t>(buf, 2);
  AppendPod<int64_t>(buf, 16);
  AppendPod<int64_t>(buf, 4);
  AppendPod<uint32_t>(buf, GGML_TYPE_F32);
  AppendPod<uint64_t>(buf, 0);

  // Tensor 1: 32 Q4_0 (18 bytes -> offset after 256 padded to alignment)
  const uint64_t t0_padded = (256 + alignment - 1) & ~(uint64_t{alignment} - 1);
  AppendStr(buf, "blk.0.attn_k.weight");
  AppendPod<uint32_t>(buf, 1);
  AppendPod<int64_t>(buf, 32);
  AppendPod<uint32_t>(buf, GGML_TYPE_Q4_0);
  AppendPod<uint64_t>(buf, t0_padded);

  return buf;
}

TEST(FastGgufHeaderTest, ParsesValidHeaderAndArraysWithoutCopying) {
  const std::vector<uint8_t> buf = BuildSampleGguf(/*alignment=*/64);
  ASSERT_OK_AND_ASSIGN(FastGgufHeader header, FastGgufHeader::Parse(buf));

  EXPECT_EQ(header.version(), 3u);
  EXPECT_EQ(header.alignment(), 64u);
  EXPECT_EQ(header.data_offset() % 64u, 0u);
  EXPECT_GE(header.data_offset(), buf.size());

  const int64_t arch_id = header.FindKey("general.architecture");
  ASSERT_GE(arch_id, 0);
  EXPECT_THAT(header.GetString(arch_id), Optional(Eq("gemma4")));
  EXPECT_EQ(header.FormatMetadataValue(arch_id), "\"gemma4\"");

  EXPECT_THAT(header.GetFloat(header.FindKey("gemma4.rope.freq_base")),
              Optional(testing::DoubleNear(1000000.0, 1e-3)));
  EXPECT_THAT(header.GetBool(header.FindKey("gemma4.use_double_wide_mlp")),
              Optional(true));

  const int64_t eos_id = header.FindKey("tokenizer.ggml.eos_token_id");
  ASSERT_GE(eos_id, 0);
  EXPECT_THAT(header.GetArrayInt(eos_id, 0), Optional(1));
  EXPECT_THAT(header.GetArrayInt(eos_id, 1), Optional(106));
  EXPECT_EQ(header.FormatMetadataValue(eos_id), "[1, 106]");

  const int64_t tok_id = header.FindKey("tokenizer.ggml.tokens");
  ASSERT_GE(tok_id, 0);
  EXPECT_EQ(header.kvs()[tok_id].array_len, 12u);
  EXPECT_THAT(header.GetArrayString(tok_id, 5), Optional(Eq("<turn|>")));
  EXPECT_THAT(header.FormatMetadataValue(tok_id), testing::EndsWith(", ...]"));

  int found_turn_idx = -1;
  header.ForEachArrayString(tok_id, 100,
                            [&](size_t idx, absl::string_view tok) {
                              if (tok == "<turn|>") {
                                found_turn_idx = static_cast<int>(idx);
                                return false;
                              }
                              return true;
                            });
  EXPECT_EQ(found_turn_idx, 5);

  ASSERT_EQ(header.tensors().size(), 2u);
  const int64_t t0 = header.FindTensor("blk.0.attn_q.weight");
  ASSERT_GE(t0, 0);
  EXPECT_EQ(header.tensors()[t0].ne[0], 16);
  EXPECT_EQ(header.tensors()[t0].ne[1], 4);
  EXPECT_EQ(header.tensors()[t0].size_bytes, 256u);

  const int64_t t1 = header.FindTensor("blk.0.attn_k.weight");
  ASSERT_GE(t1, 0);
  EXPECT_EQ(header.tensors()[t1].size_bytes, ggml_type_size(GGML_TYPE_Q4_0));
}

TEST(FastGgufHeaderTest, RejectsAllTruncations) {
  const std::vector<uint8_t> valid = BuildSampleGguf(/*alignment=*/32);
  for (size_t cut = 0; cut < valid.size(); ++cut) {
    EXPECT_THAT(
        FastGgufHeader::Parse(absl::MakeConstSpan(valid).subspan(0, cut)),
        Not(IsOk()))
        << "Truncation at byte " << cut << " should fail";
  }
}

TEST(FastGgufHeaderTest, RejectsMalformedCountsTypesAndOverflows) {
  // Bad magic.
  EXPECT_THAT(FastGgufHeader::Parse(std::vector<uint8_t>{'B', 'A', 'D', '!'}),
              Not(IsOk()));

  // Unsupported versions: 0, 1, 4, swapped-endian 0x03000000.
  for (uint32_t bad_ver : {0u, 1u, 4u, 0x03000000u}) {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    AppendPod<uint32_t>(buf, bad_ver);
    AppendPod<int64_t>(buf, 0);
    AppendPod<int64_t>(buf, 0);
    EXPECT_THAT(FastGgufHeader::Parse(buf), Not(IsOk()));
  }

  // Huge n_kv / n_tensors / negative counts.
  for (int64_t bad_count :
       {int64_t{-1}, std::numeric_limits<int64_t>::max(), int64_t{100000}}) {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    AppendPod<uint32_t>(buf, 3);
    AppendPod<int64_t>(buf, 0);
    AppendPod<int64_t>(buf, bad_count);
    EXPECT_THAT(FastGgufHeader::Parse(buf), Not(IsOk()));
  }

  // Huge string length (UINT64_MAX) and nested array type.
  {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    AppendPod<uint32_t>(buf, 3);
    AppendPod<int64_t>(buf, 0);
    AppendPod<int64_t>(buf, 1);
    AppendPod<uint64_t>(buf, std::numeric_limits<uint64_t>::max());
    EXPECT_THAT(FastGgufHeader::Parse(buf), Not(IsOk()));
  }
  {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    AppendPod<uint32_t>(buf, 3);
    AppendPod<int64_t>(buf, 0);
    AppendPod<int64_t>(buf, 1);
    AppendStr(buf, "bad.nested");
    AppendPod<uint32_t>(buf, GGUF_TYPE_ARRAY);
    AppendPod<uint32_t>(buf, GGUF_TYPE_ARRAY);
    AppendPod<uint64_t>(buf, 0);
    EXPECT_THAT(FastGgufHeader::Parse(buf), Not(IsOk()));
  }

  // Huge array_len overflow check for scalar and string arrays.
  for (uint32_t elem_type : {static_cast<uint32_t>(GGUF_TYPE_UINT64),
                             static_cast<uint32_t>(GGUF_TYPE_STRING)}) {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    AppendPod<uint32_t>(buf, 3);
    AppendPod<int64_t>(buf, 0);
    AppendPod<int64_t>(buf, 1);
    AppendStr(buf, "huge.arr");
    AppendPod<uint32_t>(buf, GGUF_TYPE_ARRAY);
    AppendPod<uint32_t>(buf, elem_type);
    AppendPod<uint64_t>(buf, std::numeric_limits<uint64_t>::max() / 2);
    EXPECT_THAT(FastGgufHeader::Parse(buf), Not(IsOk()));
  }

  // Array lengths above libgguf's GGUF_MAX_ARRAY_ELEMENTS (2^30) are rejected
  // before the buffer-size checks (e.g. for sparse >16 GiB files), so callers
  // can safely narrow lengths and indices to `int`.
  for (uint32_t elem_type : {static_cast<uint32_t>(GGUF_TYPE_UINT8),
                             static_cast<uint32_t>(GGUF_TYPE_STRING)}) {
    for (uint64_t count : {(uint64_t{1} << 30) + 1, uint64_t{1} << 31,
                           (uint64_t{1} << 32) + 1}) {
      std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
      AppendPod<uint32_t>(buf, 3);
      AppendPod<int64_t>(buf, 0);
      AppendPod<int64_t>(buf, 1);
      AppendStr(buf, "tokenizer.ggml.tokens");
      AppendPod<uint32_t>(buf, GGUF_TYPE_ARRAY);
      AppendPod<uint32_t>(buf, elem_type);
      AppendPod<uint64_t>(buf, count);
      EXPECT_THAT(FastGgufHeader::Parse(buf),
                  StatusIs(absl::StatusCode::kInvalidArgument,
                           HasSubstr("maximum element count")));
    }
  }

  // Non-power-of-two alignment.
  EXPECT_THAT(FastGgufHeader::Parse(BuildSampleGguf(/*alignment=*/3)),
              Not(IsOk()));
  EXPECT_THAT(FastGgufHeader::Parse(BuildSampleGguf(/*alignment=*/0)),
              Not(IsOk()));

  // Tensor dimension multiplication overflow.
  {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    AppendPod<uint32_t>(buf, 3);
    AppendPod<int64_t>(buf, 1);
    AppendPod<int64_t>(buf, 0);
    AppendStr(buf, "overflow.weight");
    AppendPod<uint32_t>(buf, 2);
    AppendPod<int64_t>(buf, int64_t{1} << 40);
    AppendPod<int64_t>(buf, int64_t{1} << 40);
    AppendPod<uint32_t>(buf, GGML_TYPE_F32);
    AppendPod<uint64_t>(buf, 0);
    EXPECT_THAT(FastGgufHeader::Parse(buf), Not(IsOk()));
  }

  // Tensor data_offset_ + expected_data_offset wraparound overflow.
  {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    AppendPod<uint32_t>(buf, 3);
    AppendPod<int64_t>(buf, 1);
    AppendPod<int64_t>(buf, 0);
    AppendStr(buf, "wrap.weight");
    AppendPod<uint32_t>(buf, 1);
    AppendPod<int64_t>(buf, (int64_t{1} << 61) - 8);
    AppendPod<uint32_t>(buf, GGML_TYPE_F64);
    AppendPod<uint64_t>(buf, 0);
    EXPECT_THAT(FastGgufHeader::Parse(buf), Not(IsOk()));
  }

  // Duplicate KV key.
  {
    std::vector<uint8_t> buf = {'G', 'G', 'U', 'F'};
    AppendPod<uint32_t>(buf, 3);
    AppendPod<int64_t>(buf, 0);
    AppendPod<int64_t>(buf, 2);
    AppendStr(buf, "dup");
    AppendPod<uint32_t>(buf, GGUF_TYPE_UINT32);
    AppendPod<uint32_t>(buf, 1);
    AppendStr(buf, "dup");
    AppendPod<uint32_t>(buf, GGUF_TYPE_UINT32);
    AppendPod<uint32_t>(buf, 2);
    EXPECT_THAT(FastGgufHeader::Parse(buf), Not(IsOk()));
  }
}

TEST(FastGgufHeaderTest, AccessorsRejectOutOfRangeAndHigh32BitIds) {
  const std::vector<uint8_t> buf = BuildSampleGguf();
  ASSERT_OK_AND_ASSIGN(FastGgufHeader header, FastGgufHeader::Parse(buf));
  ASSERT_FALSE(header.kvs().empty());
  for (int64_t bad_id : {int64_t{-1}, static_cast<int64_t>(header.kvs().size()),
                         int64_t{1} << 32, (int64_t{1} << 32) + 1}) {
    EXPECT_EQ(header.GetString(bad_id), std::nullopt);
    EXPECT_EQ(header.GetInt(bad_id), std::nullopt);
    EXPECT_EQ(header.GetFloat(bad_id), std::nullopt);
    EXPECT_EQ(header.GetBool(bad_id), std::nullopt);
    EXPECT_EQ(header.GetArrayInt(bad_id, 0), std::nullopt);
    EXPECT_EQ(header.GetArrayBool(bad_id, 0), std::nullopt);
    EXPECT_EQ(header.GetArrayString(bad_id, 0), std::nullopt);
    int visited = 0;
    header.ForEachArrayString(bad_id, 10, [&](size_t, absl::string_view) {
      ++visited;
      return true;
    });
    EXPECT_EQ(visited, 0);
    EXPECT_EQ(header.FormatMetadataValue(bad_id), "");
  }
}

TEST(ParseGgufSplitPathsTest, ParsesPaddedUnpaddedAndRejectsInvalidNames) {
  // Standard llama-gguf-split 5-digit zero-padded shard naming.
  EXPECT_THAT(
      ParseGgufSplitPaths("/tmp/model-00002-of-00003.gguf"),
      testing::ElementsAre("/tmp/model-00001-of-00003.gguf",
                           "/tmp/model-00002-of-00003.gguf",
                           "/tmp/model-00003-of-00003.gguf"));

  // Case-insensitive extension preserved verbatim.
  EXPECT_THAT(
      ParseGgufSplitPaths("/tmp/model-00001-of-00002.GGUF"),
      testing::ElementsAre("/tmp/model-00001-of-00002.GGUF",
                           "/tmp/model-00002-of-00002.GGUF"));

  // Unpadded multi-digit shard set opened via shard 10 stays unpadded.
  const std::vector<std::string> unpadded =
      ParseGgufSplitPaths("/tmp/model-10-of-10.gguf");
  ASSERT_EQ(unpadded.size(), 10u);
  EXPECT_EQ(unpadded[0], "/tmp/model-1-of-10.gguf");
  EXPECT_EQ(unpadded[9], "/tmp/model-10-of-10.gguf");

  // Explicitly zero-padded 2-digit shard set preserves width 2.
  const std::vector<std::string> padded2 =
      ParseGgufSplitPaths("/tmp/model-01-of-10.gguf");
  ASSERT_EQ(padded2.size(), 10u);
  EXPECT_EQ(padded2[0], "/tmp/model-01-of-10.gguf");
  EXPECT_EQ(padded2[9], "/tmp/model-10-of-10.gguf");

  // Non-split / malformed names fall back to a 1-element vector.
  for (absl::string_view p : {
           "/tmp/model.gguf",
           "/tmp/model-00001-of-00002.bin",
           ".gguf",
           "-of-00002.gguf",
           "-00001-of-00002.gguf",
           "/tmp/model-00001-of-00001.gguf",
           "/tmp/model-00000-of-00002.gguf",
           "/tmp/model-00003-of-00002.gguf",
           "/tmp/model-00001-of-100000.gguf",
           "/tmp/model-0000a-of-00002.gguf",
           "/tmp/model-00001-of-0000b.gguf",
           "/tmp/model-0000001-of-00002.gguf",
           "/tmp/model-00001-of-0000002.gguf",
           // Shard index padding that does not match the shard count.
           "/tmp/model-1-of-00002.gguf",
           "/tmp/model-001-of-10.gguf",
           "/tmp/model-01-of-9.gguf",
       }) {
    EXPECT_THAT(ParseGgufSplitPaths(p), testing::ElementsAre(std::string(p)))
        << p;
  }
}

// `ResolveGgufSplitShards` applies `split.count` before probing siblings.
TEST(ResolveGgufSplitShardsTest, AppliesSplitCountAndProbesOnlyWhenNeeded) {
  const std::string base = ::testing::TempDir() + "/resolve_split_test";
  const std::vector<std::string> paths = {base + "-00001-of-00002.gguf",
                                          base + "-00002-of-00002.gguf"};
  auto touch = [](const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    ASSERT_NE(f, nullptr);
    std::fclose(f);
  };
  absl::Cleanup cleanup = [&] {
    for (const std::string& p : paths) std::remove(p.c_str());
  };
  touch(paths[0]);

  // Not a split set.
  EXPECT_THAT(ResolveGgufSplitShards("/tmp/model.gguf", {"/tmp/model.gguf"},
                                     std::nullopt),
              IsOkAndHolds(ElementsAre("/tmp/model.gguf")));
  // Invalid `split.count`.
  for (int64_t count : {0, -1}) {
    EXPECT_THAT(ResolveGgufSplitShards(paths[0], paths, count),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
  // `split.count == 1`: only the primary, never another shard.
  EXPECT_THAT(ResolveGgufSplitShards(paths[0], paths, 1),
              IsOkAndHolds(ElementsAre(paths[0])));
  EXPECT_THAT(ResolveGgufSplitShards(paths[1], paths, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // `split.count` mismatching the file name.
  EXPECT_THAT(ResolveGgufSplitShards(paths[0], paths, 3),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Required but missing shard.
  EXPECT_THAT(ResolveGgufSplitShards(paths[0], paths, 2),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(ResolveGgufSplitShards(paths[1], paths, std::nullopt),
              StatusIs(absl::StatusCode::kNotFound));
  // No `split.count`, primary requested: only the primary while shard 2 is
  // absent, every shard once it exists.
  EXPECT_THAT(ResolveGgufSplitShards(paths[0], paths, std::nullopt),
              IsOkAndHolds(ElementsAre(paths[0])));
  touch(paths[1]);
  EXPECT_THAT(ResolveGgufSplitShards(paths[0], paths, std::nullopt),
              IsOkAndHolds(ElementsAreArray(paths)));
  EXPECT_THAT(ResolveGgufSplitShards(paths[0], paths, 2),
              IsOkAndHolds(ElementsAreArray(paths)));
}

}  // namespace
}  // namespace litert::tensor
