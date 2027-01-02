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

#include "tensor/models/common/text_decoder_runtime.h"

#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>  // NOLINT(build/c++17)
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>  // NOLINT(build/c++11)
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/flags/declare.h"  // from @com_google_absl
#include "absl/flags/flag.h"  // from @com_google_absl
#include "absl/flags/reflection.h"  // from @com_google_absl
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "tensor/buffer.h"
#include "tensor/datatypes.h"
#include "tensor/examples/gguf/gguf_loader.h"
#include "tensor/examples/utils/minijson.h"
#include "tensor/examples/utils/tensor_mapping.h"
#include "tensor/internal/type_id.h"
#include "tensor/models/common/decoder_forward_pass.h"
#include "tensor/models/common/sampler.h"
#include "tensor/models/common/testing/test_file_util.h"
#include "tensor/models/common/text_decoder_cli.h"
#include "tensor/models/common/tflite_weight_source.h"
#include "tensor/models/common/weight_hooks.h"
#include "tensor/models/common/weight_map.h"
#include "tensor/tensor.h"
#include "tensor/utils/macros.h"
#include "tensor/utils/matchers.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"
#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
#include "include/tokenizers_cpp.h"  // from @tokenizers_cpp
#endif

ABSL_DECLARE_FLAG(bool, benchmark);
ABSL_DECLARE_FLAG(bool, benchmark_natural_prompt);
ABSL_DECLARE_FLAG(bool, benchmark_pair_sample);
ABSL_DECLARE_FLAG(bool, benchmark_pair_worker);
ABSL_DECLARE_FLAG(int, benchmark_runs);
ABSL_DECLARE_FLAG(bool, low_memory);
ABSL_DECLARE_FLAG(int, max_new_tokens);
ABSL_DECLARE_FLAG(std::string, performance_report);
ABSL_DECLARE_FLAG(std::string, prompt);
ABSL_DECLARE_FLAG(std::string, synthetic);
ABSL_DECLARE_FLAG(std::vector<std::string>, token_ids);
ABSL_DECLARE_FLAG(bool, warmup);

namespace litert::tensor::models::common::runtime_internal {
namespace {

using ::testing::_;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pair;

#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
constexpr char kTokenizerTestdata[] =
    "third_party/odml/litert_lm/support/tokenizer/testdata";

std::string TestdataFile(absl::string_view name) {
  return testing::TestSrcPath(testing::JoinPath(kTokenizerTestdata, name));
}

// An empty model directory under the test's temporary directory.
std::string MakeModelDir(absl::string_view name) {
  const std::string dir = testing::JoinPath(::testing::TempDir(), name);
  std::error_code ec;
  // The directory doesn't exist on the first run.
  std::filesystem::remove_all(dir, ec);
  ec.clear();
  std::filesystem::create_directories(dir, ec);
  EXPECT_FALSE(ec) << ec.message();
  return dir;
}

void CopyInto(absl::string_view testdata_name, absl::string_view dir,
              absl::string_view name) {
  std::error_code ec;
  std::filesystem::copy_file(
      TestdataFile(testdata_name), testing::JoinPath(dir, name),
      std::filesystem::copy_options::overwrite_existing, ec);
  EXPECT_FALSE(ec) << ec.message();
}

RuntimeOptions OptionsFor(absl::string_view dir) {
  RuntimeOptions options;
  options.model_dir = std::string(dir);
  return options;
}

// Token IDs of `text` from the SentencePiece model of the testdata.
std::vector<int32_t> SentencePieceIds(absl::string_view text) {
  const absl::StatusOr<std::string> model =
      ReadFile(TestdataFile("sentencepiece.model"));
  if (!model.ok()) {
    ADD_FAILURE() << model.status();
    return {};
  }
  std::unique_ptr<tokenizers::Tokenizer> tokenizer =
      tokenizers::Tokenizer::FromBlobSentencePiece(*model);
  return tokenizer->Encode(std::string(text));
}
#endif  // defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)

TEST(MemorySnapshotTest, TakeMemorySnapshotReportsTheProcess) {
  const MemorySnapshot snapshot = TakeMemorySnapshot("unit_test");
  EXPECT_EQ(snapshot.stage, "unit_test");
  EXPECT_GE(snapshot.peak_rss_bytes, snapshot.rss_bytes);
#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
  EXPECT_GT(snapshot.rss_bytes, 0);
  EXPECT_GT(snapshot.peak_rss_bytes, 0);
#endif
#if defined(__linux__)
  // `/proc/self/status`: `VmRSS` is the sum of the three resident classes on
  // kernels that expose `RssAnon`/`RssFile`/`RssShmem` (some container kernels
  // such as gVisor only report `VmRSS`).
  const int64_t rss_split_bytes = snapshot.rss_anon_bytes +
                                  snapshot.rss_file_bytes +
                                  snapshot.rss_shmem_bytes;
  if (rss_split_bytes > 0) {
    EXPECT_GT(snapshot.rss_anon_bytes, 0);
    EXPECT_NEAR(
        static_cast<double>(snapshot.rss_bytes),
        static_cast<double>(rss_split_bytes),
        // The fields are read one line at a time while the process runs.
        static_cast<double>(snapshot.rss_bytes) * 0.05);
  }
#endif
  const std::string json = snapshot.ToJson();
  EXPECT_THAT(json, ::testing::HasSubstr("\"stage\":\"unit_test\""));
  EXPECT_THAT(json, ::testing::HasSubstr(absl::StrCat(
                        "\"rss_bytes\":", snapshot.rss_bytes, ",")));
}

BenchmarkMetrics MetricsWithStages() {
  BenchmarkMetrics m;
  m.backend = "xnnpack";
  m.weights_mode = "q4_0";
  m.prefill_tokens = 8;
  m.decode_steps = 4;
  m.peak_rss_bytes = 300 << 20;
  m.steady_rss_bytes = 200 << 20;
  m.memory_stages = {
      MemorySnapshot{.stage = "created",
                     .rss_bytes = 100 << 20,
                     .rss_anon_bytes = 60 << 20,
                     .rss_file_bytes = 40 << 20,
                     .peak_rss_bytes = 100 << 20},
      MemorySnapshot{.stage = "warmup",
                     .rss_bytes = 200 << 20,
                     .rss_anon_bytes = 150 << 20,
                     .rss_file_bytes = 50 << 20,
                     .peak_rss_bytes = 300 << 20},
  };
  return m;
}

TEST(BenchmarkMetricsTest, SummaryListsSteadyRssAndTheStageTable) {
  const std::string summary = MetricsWithStages().ToSummaryString();
  EXPECT_THAT(summary, ::testing::HasSubstr("Peak RSS:        300.00 MB"));
  EXPECT_THAT(summary, ::testing::HasSubstr("Steady RSS:      200.00 MB"));
  EXPECT_THAT(summary, ::testing::HasSubstr("Memory by stage (MB):\n"));
  EXPECT_THAT(summary, ::testing::Not(::testing::HasSubstr("no anon / file")));
  EXPECT_THAT(summary, ::testing::HasSubstr("peak_rss      anon"));
  EXPECT_THAT(summary, ::testing::ContainsRegex(
                           "warmup +200\\.0 +300\\.0 +150\\.0 +50\\.0"));
}

TEST(BenchmarkMetricsTest, SummaryOmitsWhatIsNotMeasured) {
  BenchmarkMetrics m = MetricsWithStages();
  m.steady_rss_bytes = 0;
  for (MemorySnapshot& s : m.memory_stages) {
    s.rss_anon_bytes = 0;
    s.rss_file_bytes = 0;
  }
  const std::string summary = m.ToSummaryString();
  EXPECT_THAT(summary, ::testing::Not(::testing::HasSubstr("Steady RSS")));
  EXPECT_THAT(summary, ::testing::HasSubstr("(no anon / file split)"));
  EXPECT_THAT(summary,
              ::testing::Not(::testing::HasSubstr("peak_rss      anon")));

  m.memory_stages.clear();
  EXPECT_THAT(m.ToSummaryString(),
              ::testing::Not(::testing::HasSubstr("Memory by stage")));
}

TEST(BenchmarkMetricsTest, HarnessReportUsesSteadyRssAsAvg) {
  BenchmarkMetrics m = MetricsWithStages();
  EXPECT_THAT(
      m.ToHarnessReport(),
      ::testing::HasSubstr("CPU Memory (Peak/Avg) : 300.0 MB / 200.0 MB"));
  m.steady_rss_bytes = 0;
  EXPECT_THAT(
      m.ToHarnessReport(),
      ::testing::HasSubstr("CPU Memory (Peak/Avg) : 300.0 MB / 300.0 MB"));
}

TEST(BenchmarkMetricsTest, JsonLineCarriesTheStages) {
  const std::string json = MetricsWithStages().ToJsonLine();
  EXPECT_THAT(json, ::testing::HasSubstr("\"steady_rss_bytes\":209715200,"));
  EXPECT_THAT(
      json, ::testing::HasSubstr("\"memory_stages\":[{\"stage\":\"created\""));
  EXPECT_THAT(json, ::testing::HasSubstr("},{\"stage\":\"warmup\""));
  EXPECT_THAT(json, ::testing::EndsWith("}]}"));
}

#if defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)
TEST(LoadTokenizerTest, LoadsTheSentencePieceModel) {
  const std::string dir = MakeModelDir("sentencepiece");
  CopyInto("sentencepiece.model", dir, "tokenizer.model");
  EXPECT_TRUE(HasSentencePieceModel(OptionsFor(dir)));
  ASSERT_OK_AND_ASSIGN(LoadedTokenizer loaded,
                       LoadTokenizer(OptionsFor(dir),
                                     /*prefer_sentencepiece=*/true));
  EXPECT_TRUE(loaded.is_sentencepiece);
  const std::vector<int32_t> ids = loaded.tokenizer->Encode("Hello world");
  EXPECT_THAT(ids, Not(IsEmpty()));
  EXPECT_EQ(ids, SentencePieceIds("Hello world"));
}

TEST(LoadTokenizerTest, PrefersTheSentencePieceModelOverTokenizerJson) {
  const std::string dir = MakeModelDir("both");
  CopyInto("sentencepiece.model", dir, "tokenizer.model");
  CopyInto("tokenizer.json", dir, "tokenizer.json");
  EXPECT_TRUE(HasSentencePieceModel(OptionsFor(dir)));
  ASSERT_OK_AND_ASSIGN(LoadedTokenizer loaded,
                       LoadTokenizer(OptionsFor(dir),
                                     /*prefer_sentencepiece=*/true));
  EXPECT_TRUE(loaded.is_sentencepiece);
  EXPECT_EQ(loaded.tokenizer->Encode("Hello world"),
            SentencePieceIds("Hello world"));
}

TEST(LoadTokenizerTest, LoadsTokenizerJsonUnlessTheModelPrefersSentencePiece) {
  const std::string dir = MakeModelDir("both_json");
  CopyInto("sentencepiece.model", dir, "tokenizer.model");
  CopyInto("tokenizer.json", dir, "tokenizer.json");
  ASSERT_OK_AND_ASSIGN(LoadedTokenizer loaded,
                       LoadTokenizer(OptionsFor(dir),
                                     /*prefer_sentencepiece=*/false));
  EXPECT_FALSE(loaded.is_sentencepiece);
  EXPECT_THAT(loaded.tokenizer->Encode("Hello world"), Not(IsEmpty()));
}

TEST(LoadTokenizerTest, IgnoresTheSentencePieceModelUnlessPreferred) {
  const std::string dir = MakeModelDir("sentencepiece_only");
  CopyInto("sentencepiece.model", dir, "tokenizer.model");
  EXPECT_THAT(LoadTokenizer(OptionsFor(dir), /*prefer_sentencepiece=*/false),
              Not(::absl_testing::IsOk()));
}

TEST(LoadTokenizerTest, LoadsTokenizerJsonWithoutASentencePieceModel) {
  const std::string dir = MakeModelDir("huggingface");
  CopyInto("tokenizer.json", dir, "tokenizer.json");
  EXPECT_FALSE(HasSentencePieceModel(OptionsFor(dir)));
  ASSERT_OK_AND_ASSIGN(LoadedTokenizer loaded,
                       LoadTokenizer(OptionsFor(dir),
                                     /*prefer_sentencepiece=*/true));
  EXPECT_FALSE(loaded.is_sentencepiece);
  EXPECT_THAT(loaded.tokenizer->Encode("Hello world"), Not(IsEmpty()));
}

// A git-lfs pointer file (what a checkout without git-lfs holds) instead of the
// SentencePiece model.
TEST(LoadTokenizerTest, RejectsAnInvalidSentencePieceModel) {
  const std::string dir = MakeModelDir("lfs_pointer");
  ASSERT_THAT(
      testing::WriteFileContents(
          testing::JoinPath(dir, "tokenizer.model"),
          "version https://git-lfs.github.com/spec/v1\n"
          "oid sha256:0000000000000000000000000000000000000000000000000000000"
          "000000000\nsize 4689074\n"),
      ::absl_testing::IsOk());
  EXPECT_THAT(LoadTokenizer(OptionsFor(dir), /*prefer_sentencepiece=*/true),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(LoadTokenizerTest, FailsWithoutATokenizer) {
  const std::string dir = MakeModelDir("empty");
  EXPECT_FALSE(HasSentencePieceModel(OptionsFor(dir)));
  EXPECT_THAT(LoadTokenizer(OptionsFor(dir), /*prefer_sentencepiece=*/true),
              Not(::absl_testing::IsOk()));
}

// What `TextDecoderRuntime::Tokenize` returns for a model whose traits declare
// `kSentencePieceBosToken = 2`: the BOS only with the raw SentencePiece model.
TEST(TokenizeTest, PrependsTheBosOnlyToSentencePieceTokens) {
  constexpr int kBos = 2;
  constexpr int kVocab = 1 << 20;
  const std::string sp_dir = MakeModelDir("tokenize_sentencepiece");
  CopyInto("sentencepiece.model", sp_dir, "tokenizer.model");
  CopyInto("tokenizer.json", sp_dir, "tokenizer.json");
  ASSERT_OK_AND_ASSIGN(LoadedTokenizer sp,
                       LoadTokenizer(OptionsFor(sp_dir),
                                     /*prefer_sentencepiece=*/true));
  ASSERT_OK_AND_ASSIGN(std::vector<int> sp_ids,
                       TokenizeText(sp.tokenizer.get(), kVocab, "Hello world"));
  std::vector<int> expected = {kBos};
  for (const int32_t id : SentencePieceIds("Hello world")) {
    expected.push_back(id);
  }
  EXPECT_EQ(PrependSentencePieceBos(sp_ids, sp.is_sentencepiece, kBos),
            expected);
  // Exactly one BOS: the SentencePiece model itself adds none.
  EXPECT_NE(sp_ids.front(), kBos);
  // Models without `kSentencePieceBosToken` get no BOS.
  EXPECT_EQ(PrependSentencePieceBos(sp_ids, sp.is_sentencepiece,
                                    /*bos=*/std::nullopt),
            sp_ids);

  const std::string json_dir = MakeModelDir("tokenize_json");
  CopyInto("tokenizer.json", json_dir, "tokenizer.json");
  ASSERT_OK_AND_ASSIGN(LoadedTokenizer json,
                       LoadTokenizer(OptionsFor(json_dir),
                                     /*prefer_sentencepiece=*/true));
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> json_ids,
      TokenizeText(json.tokenizer.get(), kVocab, "Hello world"));
  EXPECT_EQ(PrependSentencePieceBos(json_ids, json.is_sentencepiece, kBos),
            json_ids);
}
#else
TEST(LoadTokenizerTest, ReturnsUnimplementedWhenTokenizersCppIsDisabled) {
  EXPECT_THAT(LoadTokenizer(RuntimeOptions{}, /*prefer_sentencepiece=*/false),
              ::absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
}
#endif  // defined(LITERT_TENSOR_ENABLE_TOKENIZERS_CPP)

// `LookupEmbeddingRow` dequantizes `(q - zp) * s` with per-row float zero
// points on rows other than 0, for 2-bit (lanes `a`..`d` from the low bits) and
// 4-bit
// (`a`, `b`) packed tables.
TEST(LookupEmbeddingRowTest, DequantizesInt2RowsWithFloatZeroPoints) {
  constexpr int kRows = 3;
  constexpr int kCols = 8;
  std::shared_ptr<OwningCpuBuffer> buffer =
      OwningCpuBuffer::Allocate<Type::kI2>(kRows * kCols);
  int2_t* packed = buffer->Span<int2_t>().data();
  std::vector<int> values(kRows * kCols);
  for (int k = 0; k < kRows * kCols; k += 4) {
    const int v[4] = {(k / 4) % 4 - 2, (k / 4 + 1) % 4 - 2, (k / 4 + 2) % 4 - 2,
                      (k / 4 + 3) % 4 - 2};
    packed[k / 4] = int2_t{.a = static_cast<int8_t>(v[0]),
                           .b = static_cast<int8_t>(v[1]),
                           .c = static_cast<int8_t>(v[2]),
                           .d = static_cast<int8_t>(v[3])};
    for (int j = 0; j < 4; ++j) values[k + j] = v[j];
  }
  const std::vector<float> scales = {0.5f, 0.25f, 2.0f};
  const std::vector<float> zps = {0.5f, -0.5f, 1.5f};
  const TensorHandle table(
      {.name = "table_i2",
       .type = Type::kI2,
       .shape = {kRows, kCols},
       .buffer = buffer,
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           scales, ZeroPoints::Float(zps), /*quantized_dimension=*/0)});
  for (int r : {1, 2}) {
    std::vector<float> row(kCols);
    ASSERT_THAT(LookupEmbeddingRow(table, r, absl::MakeSpan(row)),
                ::absl_testing::IsOk());
    std::vector<float> expected(kCols);
    for (int c = 0; c < kCols; ++c) {
      expected[c] = (values[r * kCols + c] - zps[r]) * scales[r];
    }
    EXPECT_THAT(row, ::testing::Pointwise(::testing::FloatEq(), expected))
        << "row " << r;
  }
}

TEST(LookupEmbeddingRowTest, DequantizesInt4RowsWithFloatZeroPoints) {
  constexpr int kRows = 3;
  constexpr int kCols = 6;
  std::shared_ptr<OwningCpuBuffer> buffer =
      OwningCpuBuffer::Allocate<Type::kI4>(kRows * kCols);
  int4_t* packed = buffer->Span<int4_t>().data();
  std::vector<int> values(kRows * kCols);
  for (int k = 0; k < kRows * kCols; k += 2) {
    const int v0 = (k * 5 + 1) % 16 - 8;
    const int v1 = (k * 3 + 7) % 16 - 8;
    packed[k / 2].a = v0;
    packed[k / 2].b = v1;
    values[k] = v0;
    values[k + 1] = v1;
  }
  const std::vector<float> scales = {0.5f, 0.125f, 0.25f};
  const std::vector<float> zps = {0.0f, -0.5f, 2.5f};
  const TensorHandle table(
      {.name = "table_i4",
       .type = Type::kI4,
       .shape = {kRows, kCols},
       .buffer = buffer,
       .quantization = std::make_shared<PerChannelAffineQuantization>(
           scales, ZeroPoints::Float(zps), /*quantized_dimension=*/0)});
  for (int r : {1, 2}) {
    std::vector<float> row(kCols);
    ASSERT_THAT(LookupEmbeddingRow(table, r, absl::MakeSpan(row)),
                ::absl_testing::IsOk());
    std::vector<float> expected(kCols);
    for (int c = 0; c < kCols; ++c) {
      expected[c] = (values[r * kCols + c] - zps[r]) * scales[r];
    }
    EXPECT_THAT(row, ::testing::Pointwise(::testing::FloatEq(), expected))
        << "row " << r;
  }
}

// A [rows, cols] BF16 embedding table whose entries are exact in BF16.
TensorHandle MakeBf16EmbeddingTable(int rows, int cols,
                                    std::vector<float>& values) {
  values.resize(static_cast<size_t>(rows) * cols);
  std::vector<bf16_t> bf16_values(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = 0.25f * static_cast<float>(static_cast<int>(i % 13) - 6);
    bf16_values[i] = bf16_t(values[i]);
  }
  return TensorHandle(
      {.name = "embed_tokens",
       .type = Type::kBF16,
       .shape = {rows, cols},
       .buffer = OwningCpuBuffer::Copy<Type::kBF16>(bf16_values)});
}

// Untied BF16 embedding tables are only read row by row on the host, so
// `PrepareEmbeddingTable` keeps them BF16 (even when linear weights are
// quantized) and `LookupEmbeddingRow` decodes them exactly.
TEST(PrepareEmbeddingTableTest, KeepsUntiedBf16TableAndDecodesRows) {
  constexpr int kRows = 4;
  constexpr int kCols = 8;
  for (const WeightQuantization scheme :
       {WeightQuantization::kNone, WeightQuantization::kInt8Channel}) {
    std::vector<float> values;
    TensorHandle table = MakeBf16EmbeddingTable(kRows, kCols, values);
    ::litert::tensor::examples::LazyTensorMapping weights;
    RuntimeOptions options;
    options.weight_quantization = scheme;
    ASSERT_OK_AND_ASSIGN(
        const bool quantized_head,
        PrepareEmbeddingTable(options, "embed_tokens", kRows, kCols, weights,
                              table, /*tie_word_embeddings=*/false));
    EXPECT_FALSE(quantized_head);
    EXPECT_EQ(table.GetType(), Type::kBF16);
    for (int r = 0; r < kRows; ++r) {
      std::vector<float> row(kCols);
      ASSERT_THAT(LookupEmbeddingRow(table, r, absl::MakeSpan(row)),
                  ::absl_testing::IsOk());
      EXPECT_THAT(row,
                  ::testing::ElementsAreArray(values.data() + r * kCols, kCols))
          << "row " << r;
    }
  }
}

// A tied BF16 table is also the lm_head graph weight, so without head
// quantization `PrepareEmbeddingTable` still widens it to FP32 in place.
TEST(PrepareEmbeddingTableTest, WidensTiedBf16TableToFp32) {
  constexpr int kRows = 4;
  constexpr int kCols = 8;
  std::vector<float> values;
  TensorHandle table = MakeBf16EmbeddingTable(kRows, kCols, values);
  ::litert::tensor::examples::LazyTensorMapping weights;
  RuntimeOptions options;
  options.weight_quantization = WeightQuantization::kNone;
  options.quantize_tied_head = false;
  ASSERT_OK_AND_ASSIGN(
      const bool quantized_head,
      PrepareEmbeddingTable(options, "embed_tokens", kRows, kCols, weights,
                            table, /*tie_word_embeddings=*/true));
  EXPECT_FALSE(quantized_head);
  EXPECT_EQ(table.GetType(), Type::kFP32);
  std::vector<float> row(kCols);
  ASSERT_THAT(LookupEmbeddingRow(table, kRows - 1, absl::MakeSpan(row)),
              ::absl_testing::IsOk());
  EXPECT_THAT(row, ::testing::ElementsAreArray(
                       values.data() + (kRows - 1) * kCols, kCols));
}

TEST(ResolveBucketedPrefillMaxTokensTest, ExplicitLimitOverridesTheDefault) {
  RuntimeOptions options;
  options.bucketed_prefill_max_tokens = 96;
  EXPECT_EQ(ResolveBucketedPrefillMaxTokens(options, /*has_defaults=*/true,
                                            /*default_max_tokens=*/512),
            96);
}

TEST(ResolveBucketedPrefillMaxTokensTest, UnsetLimitUsesTheDefault) {
  EXPECT_EQ(ResolveBucketedPrefillMaxTokens(RuntimeOptions(),
                                            /*has_defaults=*/true,
                                            /*default_max_tokens=*/512),
            512);
  EXPECT_EQ(ResolveBucketedPrefillMaxTokens(RuntimeOptions(),
                                            /*has_defaults=*/false,
                                            /*default_max_tokens=*/512),
            0);
}

TEST(ResolveBucketedPrefillMaxTokensTest, ExplicitBucketsOrChunksKeepTheLimit) {
  RuntimeOptions buckets;
  buckets.prefill_buckets = {64};
  EXPECT_EQ(ResolveBucketedPrefillMaxTokens(buckets, /*has_defaults=*/true,
                                            /*default_max_tokens=*/512),
            0);
  RuntimeOptions chunks;
  chunks.prefill_chunk_size = 32;
  EXPECT_EQ(ResolveBucketedPrefillMaxTokens(chunks, /*has_defaults=*/true,
                                            /*default_max_tokens=*/512),
            0);
}

TEST(ResolveBucketedPrefillMaxTokensTest, EnvOverridesTheDefault) {
  setenv("LRT_PREFILL_BUCKETED_MAX_TOKENS", "128", /*overwrite=*/1);
  EXPECT_EQ(ResolveBucketedPrefillMaxTokens(RuntimeOptions(),
                                            /*has_defaults=*/true,
                                            /*default_max_tokens=*/512),
            128);
  setenv("LRT_PREFILL_BUCKETED_MAX_TOKENS", "not_a_number", /*overwrite=*/1);
  EXPECT_EQ(ResolveBucketedPrefillMaxTokens(RuntimeOptions(),
                                            /*has_defaults=*/true,
                                            /*default_max_tokens=*/512),
            512);
  unsetenv("LRT_PREFILL_BUCKETED_MAX_TOKENS");
}

TEST(CapCpuPrefillBucketsTest, CapsWideDecodersOnCpuBackends) {
  EXPECT_THAT(CapCpuPrefillBuckets({1024, 512, 128}, "xnnpack", 2560),
              ElementsAre(256, 128));
  EXPECT_THAT(CapCpuPrefillBuckets({1024}, "ynnpack", 2048), ElementsAre(256));
}

TEST(CapCpuPrefillBucketsTest, KeepsNarrowDecodersAndGpuBackends) {
  EXPECT_THAT(CapCpuPrefillBuckets({1024, 128}, "xnnpack", 1536),
              ElementsAre(1024, 128));
  EXPECT_THAT(CapCpuPrefillBuckets({1024}, "ml_drift", 2560),
              ElementsAre(1024));
  EXPECT_THAT(CapCpuPrefillBuckets({}, "xnnpack", 2560), IsEmpty());
}

TEST(CapCpuPrefillChunkSizeTest, CapsLikeTheBuckets) {
  EXPECT_EQ(CapCpuPrefillChunkSize(1024, "xnnpack", 2560), 256);
  EXPECT_EQ(CapCpuPrefillChunkSize(512, "ynnpack", 2048), 256);
  EXPECT_EQ(CapCpuPrefillChunkSize(128, "xnnpack", 2560), 128);
  EXPECT_EQ(CapCpuPrefillChunkSize(0, "xnnpack", 2560), 0);
  EXPECT_EQ(CapCpuPrefillChunkSize(1024, "xnnpack", 1536), 1024);
  EXPECT_EQ(CapCpuPrefillChunkSize(1024, "ml_drift", 2560), 1024);
}

TEST(ResolvePrefillBucketsTest, ExplicitBucketsAndChunks) {
  RuntimeOptions options;
  options.max_seq_len = 1024;
  options.prefill_buckets = {32, 128, 32};
  EXPECT_THAT(ResolvePrefillBuckets(options, /*default_buckets=*/{256}),
              ::testing::ElementsAre(128, 32));
  options.prefill_buckets.clear();
  options.prefill_chunk_size = 64;
  EXPECT_THAT(ResolvePrefillBuckets(options, /*default_buckets=*/{256}),
              ::testing::ElementsAre(64));
}

TEST(ResolvePrefillBucketsTest, DefaultBucketsUpToMaxSeqLen) {
  RuntimeOptions options;
  options.max_seq_len = 300;
  EXPECT_THAT(
      ResolvePrefillBuckets(options, /*default_buckets=*/{32, 512, 256}),
      ::testing::ElementsAre(256, 32));
  EXPECT_THAT(ResolvePrefillBuckets(options, /*default_buckets=*/{}),
              ::testing::IsEmpty());
}

TEST(ResolvePrefillBucketsTest, EnvReplacesTheDefaultBuckets) {
  RuntimeOptions options;
  options.max_seq_len = 1024;
  setenv("LRT_PREFILL_BUCKETS", "16,bad,64,exact", /*overwrite=*/1);
  EXPECT_THAT(ResolvePrefillBuckets(options, /*default_buckets=*/{256}),
              ::testing::ElementsAre(64, 16));
  setenv("LRT_PREFILL_BUCKETS", "exact", /*overwrite=*/1);
  EXPECT_THAT(ResolvePrefillBuckets(options, /*default_buckets=*/{256}),
              ::testing::IsEmpty());
  unsetenv("LRT_PREFILL_BUCKETS");
}

TEST(LayoutAllowsDroppedDecodeStepTest, DistinguishesSafeAndUnsafeLayouts) {
  DecoderLayout kv_only;
  kv_only.layers = {LayerStateSpec::KvCache(2, 4), LayerStateSpec::None()};
  EXPECT_TRUE(LayoutAllowsDroppedDecodeStep(kv_only));

  DecoderLayout sliding_no_spare;
  sliding_no_spare.layers = {
      LayerStateSpec::KvCache(2, 4, /*sliding_window=*/4)};
  EXPECT_FALSE(LayoutAllowsDroppedDecodeStep(sliding_no_spare));

  DecoderLayout sliding_with_spare;
  LayerStateSpec spare = LayerStateSpec::KvCache(2, 4, /*sliding_window=*/4);
  spare.ring_buffer_spare_slot = true;
  sliding_with_spare.layers = {spare, LayerStateSpec::KvCache(2, 4),
                               LayerStateSpec::None()};
  EXPECT_TRUE(LayoutAllowsDroppedDecodeStep(sliding_with_spare));

  DecoderLayout with_conv;
  with_conv.layers = {LayerStateSpec::KvCache(2, 4),
                      LayerStateSpec::Conv({3, 4})};
  EXPECT_FALSE(LayoutAllowsDroppedDecodeStep(with_conv));

  DecoderLayout with_conv_rec;
  with_conv_rec.layers = {LayerStateSpec::ConvRecurrent({3, 4}, {2, 4, 4})};
  EXPECT_FALSE(LayoutAllowsDroppedDecodeStep(with_conv_rec));
}

struct FakePipelinedConfig {
  int vocab_size = 16;
  int hidden_size = 4;
};

struct FakePipelinedTraits {
  using Config = FakePipelinedConfig;
  static constexpr absl::string_view kName = "FakePipelinedModel";
  static absl::StatusOr<Config> ParseConfig(absl::string_view) {
    return absl::UnimplementedError("");
  }
  static absl::Status ValidateConfig(const Config&) { return absl::OkStatus(); }
  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout;
    layout.hidden_size = c.hidden_size;
    layout.vocab_size = c.vocab_size;
    layout.rotary_dim = 4;
    layout.layers = {LayerStateSpec::KvCache(1, 4)};
    return layout;
  }
  static WeightMap DeclareWeights(const Config& c) {
    WeightMap map;
    map.Add("embed", {c.vocab_size, c.hidden_size});
    return map;
  }
  static absl::string_view EmbeddingTensorName() { return "embed"; }
  static bool HasTiedLmHead(const Config&) { return true; }
  static absl::flat_hash_map<std::string, std::string> CheckpointNameMapping(
      absl::Span<const std::string> names) {
    absl::flat_hash_map<std::string, std::string> m;
    for (const std::string& n : names) m[n] = n;
    return m;
  }
  static absl::flat_hash_map<std::string, std::string> GgufNameMapping(
      absl::Span<const std::string> names) {
    return CheckpointNameMapping(names);
  }
  static void RegisterCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping&, WeightQuantization) {}
  static void RegisterGgufCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping&, const Config&) {}
  static std::string FormatUserTurn(absl::string_view m) {
    return std::string(m);
  }
  static bool IsEndOfTurn(int) { return false; }
};

struct FakeDeferredControl {
  bool reporting = false;
  bool preload_called = false;
  bool reporting_enabled_at_preload = false;
  std::string report_json;
  int run_calls = 0;
  bool supports_deferred = true;
  int max_deferred_top_k = 8;
  int fail_wait_on_call = -1;
  absl::Status drain_status = absl::OkStatus();
  int max_in_flight = 0;
  int drain_calls = 0;
  // Deferred steps currently queued in the (single-token) decode pass.
  int queued_steps = 0;
  // `Compile` calls made while deferred steps were queued.
  int compiles_with_queued_steps = 0;
  // Time each `Compile` call takes.
  absl::Duration compile_delay;
  std::vector<std::pair<int, int>> compiled_passes;
  std::vector<std::pair<int, int>> kv_only_compiled_passes;
  std::vector<std::vector<std::pair<int, int>>> compile_batches;
  // When set, `Run()` returns these as on-device top-k results for passes
  // with `sample_top_k > 0` instead of the full logits.
  std::optional<TopKLogits> device_top_k;
};

// Deterministic synthetic logits from `(start_pos, embedded_input)` so
// pipelined and sequential decode paths produce identical logits.
std::vector<float> FakeStepLogits(int vocab_size, int start_pos,
                                  absl::Span<const float> embedded) {
  float acc = 0.0f;
  for (size_t i = 0; i < embedded.size(); ++i) {
    acc += embedded[i] * static_cast<float>(i + 1);
  }
  std::vector<float> logits(vocab_size);
  for (int v = 0; v < vocab_size; ++v) {
    logits[v] = std::sin(acc * 3.0f + static_cast<float>(start_pos * 7 + v)) +
                0.25f * std::cos(static_cast<float>(v * 3 - start_pos));
  }
  return logits;
}

class FakeDeferredForwardPass : public ForwardPass {
 public:
  FakeDeferredForwardPass(int vocab_size, int seq_len,
                          FakeDeferredControl* ctrl)
      : vocab_size_(vocab_size), seq_len_(seq_len), ctrl_(ctrl) {}

  std::string PerformanceReportJson() const override {
    return ctrl_->reporting ? ctrl_->report_json : "";
  }

  absl::StatusOr<ForwardOutputs> Run(const ForwardInputs& inputs) override {
    ++ctrl_->run_calls;
    ForwardOutputs out;
    const int hidden =
        static_cast<int>(inputs.embedded_input.size()) / seq_len_;
    const absl::Span<const float> last_emb =
        inputs.embedded_input.last(static_cast<size_t>(hidden));
    const std::vector<float> logits =
        FakeStepLogits(vocab_size_, inputs.start_pos + seq_len_ - 1, last_emb);
    if (inputs.sample_argmax_only) {
      out.sampled_token = ArgMax(logits);
    } else if (inputs.sample_top_k > 0 && ctrl_->device_top_k.has_value()) {
      out.top_k_logits = ctrl_->device_top_k->logits;
      out.top_k_tokens = ctrl_->device_top_k->tokens;
    } else {
      out.logits = logits;
    }
    return out;
  }

  bool SupportsDeferredSteps() const override {
    return ctrl_->supports_deferred && seq_len_ == 1;
  }

  int MaxDeferredTopK() const override {
    return SupportsDeferredSteps() ? ctrl_->max_deferred_top_k : 0;
  }

  absl::StatusOr<int64_t> EnqueueDeferredStep(
      const ForwardInputs& inputs) override {
    if (!SupportsDeferredSteps()) {
      return absl::UnimplementedError("no deferred steps");
    }
    if (static_cast<int>(queue_.size()) >= kMaxDeferredSteps) {
      return absl::FailedPreconditionError("too many deferred steps in flight");
    }
    Pending p;
    p.id = next_id_++;
    p.start_pos = inputs.start_pos;
    p.top_k = inputs.sample_top_k;
    queue_.push_back(std::move(p));
    ctrl_->queued_steps = static_cast<int>(queue_.size());
    ctrl_->max_in_flight =
        std::max(ctrl_->max_in_flight, static_cast<int>(queue_.size()));
    return queue_.back().id;
  }

  absl::Status ProvideStepTokenInputs(
      int64_t id, absl::Span<const float> embedded_input,
      absl::Span<const float> /*per_layer_inputs*/) override {
    for (Pending& p : queue_) {
      if (p.id == id) {
        p.embedded.assign(embedded_input.begin(), embedded_input.end());
        p.provided = true;
        return absl::OkStatus();
      }
    }
    return absl::FailedPreconditionError("unknown deferred step id");
  }

  absl::StatusOr<int> WaitStepToken(int64_t id) override {
    if (++wait_calls_ == ctrl_->fail_wait_on_call) {
      return absl::InternalError("injected WaitStepToken failure");
    }
    if (queue_.empty() || queue_.front().id != id || !queue_.front().provided) {
      return absl::FailedPreconditionError("out-of-order WaitStepToken");
    }
    const Pending p = std::move(queue_.front());
    queue_.pop_front();
    ctrl_->queued_steps = static_cast<int>(queue_.size());
    ++timing_steps_;
    return ArgMax(FakeStepLogits(vocab_size_, p.start_pos, p.embedded));
  }

  absl::Status WaitStepTopK(int64_t id, std::vector<float>* logits,
                            std::vector<int>* tokens) override {
    if (++wait_calls_ == ctrl_->fail_wait_on_call) {
      return absl::InternalError("injected WaitStepTopK failure");
    }
    if (queue_.empty() || queue_.front().id != id || !queue_.front().provided) {
      return absl::FailedPreconditionError("out-of-order WaitStepTopK");
    }
    const Pending p = std::move(queue_.front());
    queue_.pop_front();
    ctrl_->queued_steps = static_cast<int>(queue_.size());
    const std::vector<float> full =
        FakeStepLogits(vocab_size_, p.start_pos, p.embedded);
    std::vector<int> order(vocab_size_);
    absl::c_iota(order, 0);
    absl::c_stable_sort(order, [&](int a, int b) { return full[a] > full[b]; });
    order.resize(p.top_k);
    logits->clear();
    tokens->clear();
    for (const int tok : order) {
      logits->push_back(full[tok]);
      tokens->push_back(tok);
    }
    ++timing_steps_;
    return absl::OkStatus();
  }

  DecodeTimingBreakdown LastDecodeTimingBreakdown() const override {
    DecodeTimingBreakdown out;
    out.steps = timing_steps_;
    if (timing_steps_ > 0) {
      out.gpu_sum_ms = 2.5;
      out.gpu_span_ms = 2.75;
      out.intra_cb_gap_ms = 0.25;
      out.num_cbs = 1.0;
    }
    return out;
  }

  void ResetDecodeTimingBreakdown() override { timing_steps_ = 0; }

  absl::Status DrainDeferredSteps() override {
    ++ctrl_->drain_calls;
    queue_.clear();
    ctrl_->queued_steps = 0;
    return ctrl_->drain_status;
  }

 private:
  struct Pending {
    int64_t id = -1;
    int start_pos = 0;
    int top_k = 0;
    bool provided = false;
    std::vector<float> embedded;
  };
  int vocab_size_;
  int seq_len_;
  FakeDeferredControl* ctrl_;
  int64_t next_id_ = 0;
  int wait_calls_ = 0;
  int timing_steps_ = 0;
  std::deque<Pending> queue_;
};

class FakeDeferredBackend : public RuntimeBackend<FakePipelinedConfig> {
 public:
  explicit FakeDeferredBackend(
      FakeDeferredControl* ctrl,
      absl::string_view backend_name = "fake_deferred")
      : ctrl_(ctrl), backend_name_(backend_name) {}
  absl::string_view Name() const override { return backend_name_; }
  void SetPerformanceReporting(bool enabled) override {
    ctrl_->reporting = enabled;
  }
  void PreloadWeightCache() override {
    ctrl_->preload_called = true;
    ctrl_->reporting_enabled_at_preload = ctrl_->reporting;
  }
  bool SupportsDeviceState() const override { return true; }
  absl::Status ResetState(const FakePipelinedConfig&, int) override {
    return absl::OkStatus();
  }
  absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const FakePipelinedConfig& config,
      ::litert::tensor::examples::TensorMapping&, int seq_len, int cache_len,
      bool) override {
    if (ctrl_->queued_steps > 0) ++ctrl_->compiles_with_queued_steps;
    absl::SleepFor(ctrl_->compile_delay);
    ctrl_->compiled_passes.emplace_back(seq_len, cache_len);
    return std::make_unique<FakeDeferredForwardPass>(config.vocab_size, seq_len,
                                                     ctrl_);
  }
  absl::StatusOr<std::unique_ptr<ForwardPass>> CompileKvOnlyPrefix(
      const FakePipelinedConfig& config,
      ::litert::tensor::examples::TensorMapping&, int seq_len,
      int cache_len) override {
    if (ctrl_->queued_steps > 0) ++ctrl_->compiles_with_queued_steps;
    ctrl_->kv_only_compiled_passes.emplace_back(seq_len, cache_len);
    return std::make_unique<FakeDeferredForwardPass>(config.vocab_size, seq_len,
                                                     ctrl_);
  }
  absl::StatusOr<std::vector<std::unique_ptr<ForwardPass>>> CompileBatch(
      const FakePipelinedConfig& config,
      ::litert::tensor::examples::TensorMapping& weights,
      absl::Span<const CompilePassSpec> specs) override {
    std::vector<std::pair<int, int>> batch;
    batch.reserve(specs.size());
    for (const CompilePassSpec& spec : specs) {
      batch.emplace_back(spec.seq_len, spec.cache_len);
    }
    ctrl_->compile_batches.push_back(std::move(batch));
    return RuntimeBackend<FakePipelinedConfig>::CompileBatch(config, weights,
                                                             specs);
  }

 private:
  FakeDeferredControl* ctrl_;
  std::string backend_name_;
};

std::string MakeReportDir(absl::string_view name) {
  const std::string dir = testing::JoinPath(::testing::TempDir(), name);
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  ec.clear();
  std::filesystem::create_directories(dir, ec);
  EXPECT_FALSE(ec) << ec.message();
  return dir;
}

absl::Status RunSyntheticCli(
    FakeDeferredControl* ctrl, const std::string& path, bool benchmark = false,
    bool warmup = false, absl::string_view backend_name = "fake_deferred") {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_benchmark, benchmark);
  absl::SetFlag(&FLAGS_low_memory, benchmark);
  absl::SetFlag(&FLAGS_warmup, warmup);
  absl::SetFlag(&FLAGS_synthetic, "private-preset");
  absl::SetFlag(&FLAGS_prompt, "private-prompt");
  absl::SetFlag(&FLAGS_max_new_tokens, 1);
  absl::SetFlag(&FLAGS_performance_report, path);
  return RunTextDecoderCli<TextDecoderRuntime<FakePipelinedTraits>>(
      [ctrl, backend_name](const TextDecoderCliFlags&)
          -> absl::StatusOr<
              std::unique_ptr<RuntimeBackend<FakePipelinedConfig>>> {
        return std::make_unique<FakeDeferredBackend>(ctrl, backend_name);
      },
      [](absl::string_view) { return FakePipelinedConfig{}; });
}

TEST(PerformanceReportTest, GenerationIsOptInAndDoesNotReplayOrExposeText) {
  FakeDeferredControl ctrl;
  ASSERT_OK(RunSyntheticCli(&ctrl, ""));
  EXPECT_FALSE(ctrl.reporting);
  const std::string dir = MakeReportDir("perf_generation");
  const std::string path = testing::JoinPath(dir, "generation.json");
  ASSERT_OK(RunSyntheticCli(&ctrl, path));
  EXPECT_TRUE(ctrl.reporting);
  EXPECT_EQ(ctrl.run_calls, 2);  // Just one prefill per invocation.
  ASSERT_OK_AND_ASSIGN(const std::string json, testing::ReadFileContents(path));
  const char* cursor = json.c_str();
  minijson::value root;
  ASSERT_EQ(minijson::parse(cursor, root), minijson::no_error);
  ASSERT_TRUE(root.is<minijson::object>());
  EXPECT_THAT(json, Not(HasSubstr("private-")));
  EXPECT_THAT(json, Not(HasSubstr("generated_tokens")));
  EXPECT_THAT(json, HasSubstr(R"("backend":null)"));
  EXPECT_THAT(json, HasSubstr(R"("decode_steps":0)"));
  EXPECT_THAT(json, HasSubstr(R"("decode_ms_per_token":null)"));
  EXPECT_THAT(json, HasSubstr(R"("report":null)"));
}

TEST(PerformanceReportTest, BenchmarkIncludesReleasedPrefillAndDecode) {
  FakeDeferredControl ctrl;
  ctrl.report_json = R"({"dispatches":7})";
  const std::string dir = MakeReportDir("perf_benchmark");
  const std::string path = testing::JoinPath(dir, "benchmark.json");
  ASSERT_OK(RunSyntheticCli(&ctrl, path, /*benchmark=*/true));
  ASSERT_OK_AND_ASSIGN(const std::string json, testing::ReadFileContents(path));
  const char* cursor = json.c_str();
  minijson::value root;
  ASSERT_EQ(minijson::parse(cursor, root), minijson::no_error);
  const auto* object = root.as<minijson::object>();
  ASSERT_NE(object, nullptr);
  minijson::value passes;
  ASSERT_TRUE(object->at("passes", &passes));
  const auto* array = passes.as<minijson::array>();
  ASSERT_NE(array, nullptr);
  ASSERT_EQ(array->size(), 2);
  EXPECT_THAT(json, HasSubstr(R"("warmup":false)"));
  EXPECT_THAT(
      json,
      HasSubstr(
          R"("phase":"prefill","seq_len":64,"cache_len":0,"report":{"dispatches":7})"));
  EXPECT_THAT(
      json,
      HasSubstr(
          R"("phase":"decode","seq_len":1,"cache_len":256,"report":{"dispatches":7})"));
  EXPECT_THAT(json, Not(HasSubstr("generated_tokens")));

  const std::string warm_path = testing::JoinPath(dir, "benchmark_warm.json");
  ASSERT_OK(RunSyntheticCli(&ctrl, warm_path, /*benchmark=*/true,
                            /*warmup=*/true, /*backend_name=*/"ml_drift"));
  ASSERT_OK_AND_ASSIGN(const std::string warm_json,
                       testing::ReadFileContents(warm_path));
  EXPECT_THAT(warm_json, HasSubstr(R"("backend":"ml_drift")"));
  EXPECT_THAT(warm_json, HasSubstr(R"("warmup":true)"));
}

TEST(PerformanceReportTest, PairedSampleRequiresOneReportedBenchmark) {
  // Upstream OSS gtest_main without `--define=absl=1` does not save Abseil
  // flags between tests, and `absl::FlagSaver` inside TEST() triggers
  // ClangTidy.
  const bool saved_pair_sample = absl::GetFlag(FLAGS_benchmark_pair_sample);
  const int saved_runs = absl::GetFlag(FLAGS_benchmark_runs);
  absl::Cleanup restore_flags = [=] {
    absl::SetFlag(&FLAGS_benchmark_pair_sample, saved_pair_sample);
    absl::SetFlag(&FLAGS_benchmark_runs, saved_runs);
  };
  FakeDeferredControl ctrl;
  absl::SetFlag(&FLAGS_benchmark_pair_sample, true);
  const std::string dir = MakeReportDir("perf_pair");
  const std::string path = testing::JoinPath(dir, "pair.json");
  EXPECT_EQ(RunSyntheticCli(&ctrl, path).code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(RunSyntheticCli(&ctrl, "", true).code(),
            absl::StatusCode::kInvalidArgument);
  absl::SetFlag(&FLAGS_benchmark_runs, 2);
  EXPECT_EQ(RunSyntheticCli(&ctrl, path, true).code(),
            absl::StatusCode::kInvalidArgument);
  absl::SetFlag(&FLAGS_benchmark_runs, 1);

  std::ostringstream captured;
  std::streambuf* saved_cout = std::cout.rdbuf(captured.rdbuf());
  absl::Cleanup restore_cout = [&] { std::cout.rdbuf(saved_cout); };

  ASSERT_OK(RunSyntheticCli(&ctrl, path, true));
  const std::string stdout_text = captured.str();
  EXPECT_THAT(stdout_text, Not(HasSubstr("BENCHMARK_JSONL:")));
  EXPECT_THAT(stdout_text, Not(HasSubstr("[GENERATED TEXT]")));
  const char* cursor = stdout_text.c_str();
  minijson::value root;
  ASSERT_EQ(minijson::parse(cursor, root), minijson::no_error);
  const auto* object = root.as<minijson::object>();
  ASSERT_NE(object, nullptr);
  minijson::value field;
  EXPECT_TRUE(object->at("vocab_size", &field));
  EXPECT_TRUE(object->at("weights_mode", &field));
  EXPECT_TRUE(object->at("prefill_compiled_decode", &field));
  EXPECT_TRUE(object->at("input", &field));
  EXPECT_TRUE(object->at("output", &field));

  ASSERT_OK_AND_ASSIGN(const std::string json, testing::ReadFileContents(path));
  EXPECT_THAT(json, Not(HasSubstr(R"("input":)")));
  EXPECT_THAT(json, Not(HasSubstr(R"("output":)")));
  EXPECT_THAT(json, Not(HasSubstr("private-")));

  // Existing report path fails before emitting token IDs.
  captured.str("");
  captured.clear();
  EXPECT_THAT(RunSyntheticCli(&ctrl, path, true),
              ::absl_testing::StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_THAT(captured.str(), ::testing::IsEmpty());

  // Malformed backend report fails in WritePerformanceReport before stdout.
  captured.str("");
  captured.clear();
  ctrl.report_json = "{}{}";
  EXPECT_THAT(RunSyntheticCli(&ctrl, testing::JoinPath(dir, "pair_bad.json"),
                              true),
              ::absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_THAT(captured.str(), ::testing::IsEmpty());
}

TEST(PerformanceReportTest, ReportsOpenAndMalformedBackendErrors) {
  FakeDeferredControl ctrl;
  const std::string dir = MakeReportDir("perf_errors");
  const std::string path = testing::JoinPath(dir, "do_not_overwrite.json");
  ASSERT_OK(RunSyntheticCli(&ctrl, path));
  const int calls_before = ctrl.run_calls;
  ASSERT_OK_AND_ASSIGN(const std::string before, testing::ReadFileContents(path));
  EXPECT_THAT(RunSyntheticCli(&ctrl, path),
              ::absl_testing::StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_EQ(ctrl.run_calls, calls_before);
  ASSERT_OK_AND_ASSIGN(const std::string after, testing::ReadFileContents(path));
  EXPECT_EQ(after, before);
  ctrl.report_json = "{}{}";
  EXPECT_THAT(RunSyntheticCli(&ctrl, testing::JoinPath(dir, "bad.json")),
              ::absl_testing::StatusIs(absl::StatusCode::kInternal));
}

TEST(PerformanceReportTest, IncludesBothInitialAndCachedBucketShapes) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic({},
                               {.max_seq_len = 512,
                                .prefill_buckets = {256},
                                .enable_performance_reporting = true},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  const std::vector<int> prompt(512, 1);
  ASSERT_OK(rt->PrefillNextToken(prompt).status());
  const auto passes = rt->PerformancePasses();
  ASSERT_EQ(passes.size(), 2);
  EXPECT_EQ(passes[0].seq_len, 256);
  EXPECT_EQ(passes[0].cache_len, 0);
  EXPECT_EQ(passes[1].seq_len, 256);
  EXPECT_EQ(passes[1].cache_len, 512);
}

TEST(PerformanceReportTest, EnablesReportingBeforePreloadWeightCache) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  FakeDeferredControl disabled_ctrl;
  ASSERT_OK(Runtime::CreateSynthetic(
                {}, {.max_seq_len = 32, .enable_performance_reporting = false},
                std::make_unique<FakeDeferredBackend>(&disabled_ctrl))
                .status());
  EXPECT_TRUE(disabled_ctrl.preload_called);
  EXPECT_FALSE(disabled_ctrl.reporting_enabled_at_preload);

  FakeDeferredControl enabled_ctrl;
  ASSERT_OK(Runtime::CreateSynthetic(
                {}, {.max_seq_len = 32, .enable_performance_reporting = true},
                std::make_unique<FakeDeferredBackend>(&enabled_ctrl))
                .status());
  EXPECT_TRUE(enabled_ctrl.preload_called);
  EXPECT_TRUE(enabled_ctrl.reporting_enabled_at_preload);
}

TEST(PerformanceReportTest, HostRowIoIncludesInitialBucketedPrefill) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic({},
                               {.max_seq_len = 512,
                                .prefill_buckets = {256},
                                .enable_performance_reporting = true},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  const std::vector<int> prompt(512, 1);
  ASSERT_OK(rt->PrefillNextToken(prompt).status());
  EXPECT_EQ(rt->host_row_io().embedding.rows, 512u);
  EXPECT_GT(rt->host_row_io().embedding.output_bytes, 0u);
}

TEST(PerformanceReportTest, HostRowIoEmitsNullWhenUnsetInErasedCli) {
  const std::string dir = MakeReportDir("host_row_io_null");
  const std::string path = testing::JoinPath(dir, "report.json");
  auto format = [](absl::string_view s) { return std::string(s); };
  auto is_eot = [](int) { return false; };
  auto position = []() { return 0; };
  auto tokenize = [](absl::string_view) {
    return absl::StatusOr<std::vector<int>>({1, 2});
  };
  auto detokenize = [](absl::Span<const int>) {
    return absl::StatusOr<std::string>("");
  };
  auto prefill_logits = [](absl::Span<const int>) {
    return absl::StatusOr<std::vector<float>>(std::vector<float>{});
  };
  auto prefill_next = [](absl::Span<const int>) {
    return absl::StatusOr<int>(0);
  };
  auto decode = [](int) {
    return absl::StatusOr<std::vector<float>>(std::vector<float>{});
  };
  auto decode_next = [](int) { return absl::StatusOr<int>(0); };
  auto benchmark = [](const BenchmarkOptions&) {
    BenchmarkMetrics m;
    m.weights_mode = "none";
    m.prefill_tokens = 2;
    m.decode_steps = 1;
    m.num_runs = 1;
    m.prefill_compile_ms = 1.0;
    m.decode_compile_ms = 1.0;
    m.prefill_median_ms = 1.0;
    m.decode_median_ms_per_tok = 1.0;
    m.peak_rss_bytes = 1024;
    m.generated_tokens = {3};
    return absl::StatusOr<BenchmarkMetrics>(std::move(m));
  };
  auto compile_times = []() {
    return ErasedTextDecoderRuntime::CompileTimes{1.0, 1.0};
  };
  auto passes = []() { return std::vector<PassPerformanceReport>{}; };
  const ErasedTextDecoderRuntime erased{
      .max_seq_len = 16,
      .vocab_size = 32,
      .format_user_turn = format,
      .is_end_of_turn = is_eot,
      .position = position,
      .tokenize = tokenize,
      .detokenize = detokenize,
      .prefill_last_logits = prefill_logits,
      .prefill_next_token = prefill_next,
      .decode = decode,
      .decode_next_token = decode_next,
      .benchmark = benchmark,
      .backend_name = "xnnpack",
      .initialization_ms = 1.0,
      .compile_times = compile_times,
      .performance_passes = passes,
  };
  TextDecoderCliFlags flags;
  flags.benchmark = true;
  flags.synthetic = "tiny";
  flags.prefill_tokens = 2;
  flags.max_new_tokens = 1;
  flags.benchmark_runs = 1;
  flags.performance_report = path;
  ASSERT_OK(RunTextDecoderCliErased(flags, erased));
  ASSERT_OK_AND_ASSIGN(const std::string json, testing::ReadFileContents(path));
  EXPECT_THAT(json, HasSubstr(R"("host_row_io":null)"));
}

TEST(PerformanceReportTest, HostRowIoIsOptInAndExcludesWarmup) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  FakeDeferredControl off_ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> off_rt,
      Runtime::CreateSynthetic({},
                               {.max_seq_len = 64,
                                .enable_performance_reporting = false},
                               std::make_unique<FakeDeferredBackend>(&off_ctrl)));
  ASSERT_OK(off_rt->Benchmark({.prefill_tokens = 8,
                               .decode_steps = 2,
                               .num_runs = 1,
                               .warmup = true})
                .status());
  EXPECT_EQ(off_rt->host_row_io().embedding.calls, 0u);
  EXPECT_EQ(off_rt->host_row_io().embedding.rows, 0u);

  FakeDeferredControl on_ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> on_rt,
      Runtime::CreateSynthetic({},
                               {.max_seq_len = 64,
                                .enable_performance_reporting = true},
                               std::make_unique<FakeDeferredBackend>(&on_ctrl)));
  ASSERT_OK(on_rt->Benchmark({.prefill_tokens = 8,
                              .decode_steps = 2,
                              .num_runs = 1,
                              .warmup = true})
                .status());
  // 8 prefill rows + 2 decode rows (warmup excluded).
  EXPECT_EQ(on_rt->host_row_io().embedding.rows, 10u);
  EXPECT_GT(on_rt->host_row_io().embedding.output_bytes, 0u);
  EXPECT_EQ(on_rt->host_row_io().per_layer.calls, 0u);
  const std::string json = on_rt->host_row_io().ToJson();
  EXPECT_THAT(json, HasSubstr(R"("embedding":{"calls":)"));
  EXPECT_THAT(json, HasSubstr(R"("rows":10)"));
  EXPECT_THAT(json, HasSubstr(R"("per_layer":{"calls":0)"));
  EXPECT_THAT(json, Not(HasSubstr("token")));
}

absl::StatusOr<std::string> RunTokenIdsCli(
    const std::vector<std::string>& token_ids, bool benchmark = false) {
  absl::FlagSaver flag_saver;
  absl::SetFlag(&FLAGS_synthetic, "tiny");
  absl::SetFlag(&FLAGS_token_ids, token_ids);
  absl::SetFlag(&FLAGS_benchmark, benchmark);
  absl::SetFlag(&FLAGS_benchmark_natural_prompt, benchmark);
  absl::SetFlag(&FLAGS_max_new_tokens, 1);
  FakeDeferredControl ctrl;
  std::ostringstream fake_out;
  std::streambuf* orig_out = std::cout.rdbuf(fake_out.rdbuf());
  absl::Cleanup restore_out = [&] { std::cout.rdbuf(orig_out); };
  LRT_TENSOR_RETURN_IF_ERROR(RunTextDecoderCli<TextDecoderRuntime<
                                 FakePipelinedTraits>>(
      [&ctrl](const TextDecoderCliFlags&)
          -> absl::StatusOr<
              std::unique_ptr<RuntimeBackend<FakePipelinedConfig>>> {
        return std::make_unique<FakeDeferredBackend>(&ctrl);
      },
      [](absl::string_view) { return FakePipelinedConfig{}; }));
  return fake_out.str();
}

TEST(TextDecoderCliTest, TokenIdsReplaceThePromptAndPrintNoText) {
  ASSERT_OK_AND_ASSIGN(const std::string output, RunTokenIdsCli({"3", "1"}));
  EXPECT_THAT(output, HasSubstr("Token ids: 3 1\n"));
  EXPECT_THAT(output, HasSubstr("Generated (1 tokens): "));
  EXPECT_THAT(output, Not(HasSubstr("---")));
}

TEST(TextDecoderCliTest, BenchmarkRunsTokenIdsAndPrintsNoText) {
  ASSERT_OK_AND_ASSIGN(const std::string output,
                       RunTokenIdsCli({"3", "1"}, /*benchmark=*/true));
  // The built-in prompt would have 64 tokens.
  EXPECT_THAT(output, HasSubstr(R"("prefill_tokens":2,)"));
  EXPECT_THAT(output, HasSubstr("Generated ("));
  EXPECT_THAT(output, Not(HasSubstr("[GENERATED TEXT]")));
}

TEST(TextDecoderCliTest, RejectsInvalidTokenIds) {
  for (const char* bad : {"x", "-1", "", "1000000"}) {
    EXPECT_EQ(RunTokenIdsCli({"1", bad}).status().code(),
              absl::StatusCode::kInvalidArgument)
        << bad;
  }
}

TEST(TextDecoderCliTest, LoadsATokenizerOnlyWithoutTokenIds) {
  TextDecoderCliFlags flags;
  EXPECT_TRUE(flags.ToRuntimeOptions().load_tokenizer);
  flags.token_ids = {1};
  EXPECT_FALSE(flags.ToRuntimeOptions().load_tokenizer);
}

TEST(PerformanceReportTest, PairWorkerValidatesFlagsAndRunsStdioLoop) {
  const bool prev_sample = absl::GetFlag(FLAGS_benchmark_pair_sample);
  const bool prev_worker = absl::GetFlag(FLAGS_benchmark_pair_worker);
  const bool prev_bench = absl::GetFlag(FLAGS_benchmark);
  const bool prev_low = absl::GetFlag(FLAGS_low_memory);
  const std::string prev_syn = absl::GetFlag(FLAGS_synthetic);
  const int prev_new = absl::GetFlag(FLAGS_max_new_tokens);
  const std::string prev_rep = absl::GetFlag(FLAGS_performance_report);
  const int prev_runs = absl::GetFlag(FLAGS_benchmark_runs);
  absl::Cleanup restore_flags = [&] {
    absl::SetFlag(&FLAGS_benchmark_pair_sample, prev_sample);
    absl::SetFlag(&FLAGS_benchmark_pair_worker, prev_worker);
    absl::SetFlag(&FLAGS_benchmark, prev_bench);
    absl::SetFlag(&FLAGS_low_memory, prev_low);
    absl::SetFlag(&FLAGS_synthetic, prev_syn);
    absl::SetFlag(&FLAGS_max_new_tokens, prev_new);
    absl::SetFlag(&FLAGS_performance_report, prev_rep);
    absl::SetFlag(&FLAGS_benchmark_runs, prev_runs);
  };
  FakeDeferredControl ctrl;
  const std::string report_dir = MakeReportDir("pair_worker");
  const std::string bad_path = testing::JoinPath(report_dir, "worker_bad.json");
  absl::SetFlag(&FLAGS_benchmark_pair_worker, true);
  // Missing --benchmark_pair_sample (and --low_memory is set by helper).
  EXPECT_EQ(RunSyntheticCli(&ctrl, bad_path, /*benchmark=*/true).code(),
            absl::StatusCode::kInvalidArgument);

  absl::SetFlag(&FLAGS_benchmark_pair_sample, true);
  // Helper sets --low_memory=true when benchmark=true; rejected by worker.
  EXPECT_EQ(RunSyntheticCli(&ctrl, bad_path, /*benchmark=*/true).code(),
            absl::StatusCode::kInvalidArgument);

  // Valid worker run without --low_memory.
  const std::string ok_path = testing::JoinPath(report_dir, "worker_ok.json");
  absl::SetFlag(&FLAGS_benchmark, true);
  absl::SetFlag(&FLAGS_low_memory, false);
  absl::SetFlag(&FLAGS_synthetic, "tiny");
  absl::SetFlag(&FLAGS_max_new_tokens, 2);
  absl::SetFlag(&FLAGS_performance_report, ok_path);
  absl::SetFlag(&FLAGS_benchmark_runs, 1);

  std::istringstream fake_in("run\nrun\nquit\n");
  std::ostringstream fake_out;
  std::streambuf* orig_in = std::cin.rdbuf(fake_in.rdbuf());
  std::streambuf* orig_out = std::cout.rdbuf(fake_out.rdbuf());
  const absl::Status status =
      RunTextDecoderCli<TextDecoderRuntime<FakePipelinedTraits>>(
          [&ctrl](const TextDecoderCliFlags&)
              -> absl::StatusOr<
                  std::unique_ptr<RuntimeBackend<FakePipelinedConfig>>> {
            return std::make_unique<FakeDeferredBackend>(&ctrl);
          },
          [](absl::string_view) { return FakePipelinedConfig{}; });
  std::cin.rdbuf(orig_in);
  std::cout.rdbuf(orig_out);
  ASSERT_OK(status);

  std::vector<std::string> lines;
  std::istringstream out_stream(fake_out.str());
  std::string line;
  while (std::getline(out_stream, line)) lines.push_back(line);
  ASSERT_EQ(lines.size(), 3u);
  EXPECT_EQ(lines[0], R"({"ready":true})");
  EXPECT_THAT(lines[1], HasSubstr(R"("prefill_tok_per_s":)"));
  EXPECT_THAT(lines[1], HasSubstr(R"("decode_tok_per_s":)"));
  EXPECT_THAT(lines[1], HasSubstr(R"("output":[)"));
  EXPECT_THAT(lines[2], HasSubstr(R"("decode_tok_per_s":)"));
  ASSERT_OK_AND_ASSIGN(const std::string report,
                       testing::ReadFileContents(ok_path));
  EXPECT_THAT(report, HasSubstr(R"("schema_version":1)"));
}

absl::Status WriteMinimalGgufForTest(const std::string& path,
                                     absl::string_view tensor_name,
                                     absl::Span<const uint64_t> gguf_dims,
                                     uint32_t ggml_type, size_t payload_bytes) {
  std::string data;
  auto append_le = [&](uint64_t v, int width) {
    for (int i = 0; i < width; ++i) {
      data.push_back(static_cast<char>((v >> (i * 8)) & 0xFFu));
    }
  };
  append_le(0x46554747u, 4);  // "GGUF"
  append_le(3u, 4);           // version 3
  append_le(1u, 8);           // 1 tensor
  append_le(0u, 8);           // 0 metadata KVs
  append_le(tensor_name.size(), 8);
  data.append(tensor_name.data(), tensor_name.size());
  append_le(gguf_dims.size(), 4);
  for (uint64_t d : gguf_dims) append_le(d, 8);
  append_le(ggml_type, 4);
  append_le(0u, 8);  // tensor offset
  constexpr size_t kAlign = 32;
  data.append((kAlign - (data.size() % kAlign)) % kAlign, '\0');
  data.append(payload_bytes, '\0');
  data.append((kAlign - (payload_bytes % kAlign)) % kAlign, '\0');
  return testing::WriteFileContents(path, data);
}

TensorHandle MakeFp32TestWeight(absl::string_view name) {
  return TensorHandle(TensorInit{.name = std::string(name),
                                 .type = Type::kFP32,
                                 .shape = {2, 32},
                                 .buffer = std::vector<float>(64, 0.25f)});
}

TEST(WeightHooksWarningTest, ClassifiesLossyTransitions) {
  EXPECT_FALSE(IsLossyRequantization(Type::kFP32, WeightQuantization::kQ4_0));
  EXPECT_FALSE(
      IsLossyRequantization(Type::kBF16, WeightQuantization::kMixedQ2Q4Channel));
  EXPECT_FALSE(IsLossyRequantization(Type::kI8, WeightQuantization::kNone));
  EXPECT_FALSE(
      IsLossyRequantization(Type::kI8, WeightQuantization::kInt8Channel));
  EXPECT_FALSE(IsLossyRequantization(Type::kI4, WeightQuantization::kQ4_0));
  EXPECT_TRUE(IsLossyRequantization(Type::kI8, WeightQuantization::kQ4_0));
  EXPECT_TRUE(
      IsLossyRequantization(Type::kI8, WeightQuantization::kInt4Channel));
  EXPECT_TRUE(
      IsLossyRequantization(Type::kI4, WeightQuantization::kInt4Channel));
  EXPECT_TRUE(
      IsLossyRequantization(Type::kI4, WeightQuantization::kMixedQ2Q4Channel));

  // Granularity and symmetry checks when `source_quantization` is supplied.
  const PerChannelAffineQuantization sym_pc({1.0f, 1.0f}, ZeroPoints{}, 0);
  const PerChannelAffineQuantization asym_pc({1.0f, 1.0f},
                                             ZeroPoints::Int({1, 2}), 0);
  const BlockwiseQuantization sym_q8({1.0f, 1.0f}, ZeroPoints{}, 32, 0);
  const BlockwiseQuantization sym_q4_32({1.0f, 1.0f}, ZeroPoints{},
                                        kQ4_0BlockSize, 0);
  const BlockwiseQuantization sym_q4_16({1.0f, 1.0f}, ZeroPoints{}, 16, 0);
  const BlockwiseQuantization asym_q4({1.0f, 1.0f},
                                      ZeroPoints::Float({0.5f, -0.5f}),
                                      kQ4_0BlockSize, 0);
  const auto lazy_asym_q4 = BlockwiseQuantization::CreateLazily(
      kQ4_0BlockSize, 0, 2,
      []() { return BlockwiseQuantization::MaterializedBlockwiseParams{}; },
      BlockwiseQuantization::LazyOptions{
          .zero_points = BlockwiseQuantization::ZeroPointPresence::kMayHaveFloat});
  EXPECT_FALSE(IsLossyRequantization(Type::kI8,
                                     WeightQuantization::kInt8Channel,
                                     &sym_pc));
  EXPECT_TRUE(IsLossyRequantization(Type::kI8, WeightQuantization::kInt8Channel,
                                    &asym_pc));
  EXPECT_TRUE(IsLossyRequantization(Type::kI8, WeightQuantization::kInt8Channel,
                                    &sym_q8));
  EXPECT_FALSE(
      IsLossyRequantization(Type::kI4, WeightQuantization::kQ4_0, &sym_q4_32));
  EXPECT_TRUE(
      IsLossyRequantization(Type::kI4, WeightQuantization::kQ4_0, &sym_q4_16));
  EXPECT_TRUE(
      IsLossyRequantization(Type::kI4, WeightQuantization::kQ4_0, &asym_q4));
  EXPECT_TRUE(IsLossyRequantization(Type::kI4, WeightQuantization::kQ4_0,
                                    lazy_asym_q4.get()));
  EXPECT_FALSE(lazy_asym_q4->IsMaterialized());
  EXPECT_TRUE(
      IsLossyRequantization(Type::kI4, WeightQuantization::kQ4_0, &sym_pc));
}

TEST(WeightHooksWarningTest, WarnsOncePerTransitionPerHookInstance) {
  auto make_i8 = [](absl::string_view name) {
    return QuantizeTensorToInt8Channel(name, MakeFp32TestWeight(name));
  };
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                         AllOf(HasSubstr("Lossy load-time RTN"),
                               HasSubstr("8-bit"), HasSubstr("q4_0"),
                               HasSubstr("--weights=none"))))
        .Times(1);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                         AllOf(HasSubstr("Lossy load-time RTN"),
                               HasSubstr("8-bit"), HasSubstr("int4_channel"))))
        .Times(1);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                         AllOf(HasSubstr("Lossy load-time RTN"),
                               HasSubstr("4-bit"), HasSubstr("int4_channel"))))
        .Times(1);
    log.StartCapturingLogs();

    ASSERT_OK_AND_ASSIGN(TensorHandle w1, make_i8("w1"));
    ASSERT_OK_AND_ASSIGN(TensorHandle w2, make_i8("w2"));
    LinearWeightQuantizationHooks hooks(WeightQuantization::kQ4_0,
                                        [](absl::string_view) { return true; });
    ASSERT_OK(hooks.OnLoaded("w1", w1));
    ASSERT_OK(hooks.OnLoaded("w2", w2));

    // Distinct transitions (kI8 -> kInt4Channel, kI4 -> kInt4Channel) each warn
    // once; a second kI4 tensor is deduplicated.
    ASSERT_OK_AND_ASSIGN(TensorHandle w3, make_i8("w3"));
    ASSERT_OK_AND_ASSIGN(
        TensorHandle w4,
        QuantizeTensorToQ4_0("w4", MakeFp32TestWeight("w4")));
    ASSERT_OK_AND_ASSIGN(
        TensorHandle w5,
        QuantizeTensorToQ4_0("w5", MakeFp32TestWeight("w5")));
    LinearWeightQuantizationHooks qc4_hooks(
        WeightQuantization::kInt4Channel,
        [](absl::string_view) { return true; });
    ASSERT_OK(qc4_hooks.OnLoaded("w3", w3));
    ASSERT_OK(qc4_hooks.OnLoaded("w4", w4));
    ASSERT_OK(qc4_hooks.OnLoaded("w5", w5));

    // FP32 quantization does not trigger a lossy re-quantization warning.
    TensorHandle fp = MakeFp32TestWeight("fp");
    ASSERT_OK(hooks.OnLoaded("fp", fp));
  }

  // A separate hook instance (e.g. a second model load) warns independently.
  {
    absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
    EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _, HasSubstr("q4_0")))
        .Times(1);
    log.StartCapturingLogs();
    ASSERT_OK_AND_ASSIGN(TensorHandle w, make_i8("w"));
    LinearWeightQuantizationHooks fresh(WeightQuantization::kQ4_0,
                                        [](absl::string_view) { return true; });
    ASSERT_OK(fresh.OnLoaded("w", w));
  }
}

TEST(WeightHooksWarningTest, WarnsOnLossyTiedHeadRequantization) {
  absl::ScopedMockLog log(absl::MockLogDefault::kIgnoreUnexpected);
  EXPECT_CALL(
      log, Log(absl::LogSeverity::kWarning, _,
               AllOf(HasSubstr("tied lm_head"), HasSubstr("int8_channel"),
                     HasSubstr("--int8_head"))))
      .Times(1);
  EXPECT_CALL(log, Log(absl::LogSeverity::kWarning, _,
                       AllOf(HasSubstr("tied lm_head"), HasSubstr("q4_0"))))
      .Times(1);
  log.StartCapturingLogs();

  WeightMap map;
  map.Add("embed", {2, 32});
  examples::LazyTensorMapping weights = map.SyntheticWeights(/*seed=*/1);
  TensorHandle bw_i8_embed(TensorInit{
      .name = "embed",
      .type = Type::kI8,
      .shape = {2, 32},
      .buffer = std::vector<int8_t>(64, 1),
      .quantization = std::make_shared<BlockwiseQuantization>(
          std::vector<float>{0.5f, 0.5f}, ZeroPoints{}, 32, 0)});
  RuntimeOptions int8_head_opts;
  int8_head_opts.quantize_tied_head = true;
  ASSERT_OK(PrepareEmbeddingTable(int8_head_opts, "embed", 2, 32, weights,
                                  bw_i8_embed, /*tie_word_embeddings=*/true,
                                  /*use_blockwise_int2=*/false)
                .status());

  ASSERT_OK_AND_ASSIGN(
      TensorHandle pc_i8_embed,
      QuantizeTensorToInt8Channel("embed", MakeFp32TestWeight("embed")));
  RuntimeOptions q4_head_opts;
  q4_head_opts.weight_quantization = WeightQuantization::kQ4_0;
  ASSERT_OK(PrepareEmbeddingTable(q4_head_opts, "embed", 2, 32, weights,
                                  pc_i8_embed, /*tie_word_embeddings=*/true,
                                  /*use_blockwise_int2=*/false)
                .status());
}

TEST(WeightHooksWarningTest, GgufPreflightChecksMetadataEligibility) {
  // Eager GGUF metadata preflight ignores kNone/kInt8Channel, F32, matching
  // Q4_0, and skipped Q4_1, and warns on tensors `LinearWeightQuantizationHooks`
  // will re-quantize.
  const absl::flat_hash_map<std::string, std::string> mapping = {
      {"layers.0.q_proj.weight", "blk.0.attn_q.weight"}};
  const auto all_linear = [](absl::string_view) { return true; };
  auto check_gguf = [&](absl::string_view filename, uint32_t ggml_type,
                        size_t payload_bytes, WeightQuantization scheme) {
    const std::string path = absl::StrCat(::testing::TempDir(), "/", filename);
    EXPECT_THAT(WriteMinimalGgufForTest(path, "blk.0.attn_q.weight", {32, 2},
                                        ggml_type, payload_bytes),
                ::absl_testing::IsOk());
    absl::StatusOr<std::unique_ptr<GgufLoader>> loader = GgufLoader::Load(path);
    EXPECT_THAT(loader.status(), ::absl_testing::IsOk());
    if (!loader.ok()) return false;
    return GgufHasLossyLinearRequantization(**loader, mapping, scheme,
                                            all_linear);
  };
  EXPECT_FALSE(check_gguf("warn_q8_int8.gguf", kGgmlTypeQ8_0, 2 * 34,
                          WeightQuantization::kInt8Channel));
  EXPECT_FALSE(check_gguf("warn_f32.gguf", kGgmlTypeF32, 2 * 32 * 4,
                          WeightQuantization::kQ4_0));
  EXPECT_FALSE(check_gguf("warn_q4_0.gguf", kGgmlTypeQ4_0, 2 * 18,
                          WeightQuantization::kQ4_0));
  EXPECT_FALSE(check_gguf("warn_q4_1.gguf", kGgmlTypeQ4_1, 2 * 20,
                          WeightQuantization::kQ4_0));
  EXPECT_TRUE(check_gguf("warn_q8_0.gguf", kGgmlTypeQ8_0, 2 * 34,
                         WeightQuantization::kQ4_0));
  EXPECT_TRUE(check_gguf("warn_q4_0_qc4.gguf", kGgmlTypeQ4_0, 2 * 18,
                         WeightQuantization::kInt4Channel));
}

TEST(ChunkedPrefillTest, ReusesPreCompiledAppendPass) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      auto rt,
      Runtime::CreateSynthetic(
          {}, {.max_seq_len = 16, .prefill_chunk_size = 2},
          std::make_unique<FakeDeferredBackend>(&ctrl)));
  // Populate `append_passes_[2]` via a first-turn Append call, then verify
  // chunked Prefill reuses it instead of compiling a second (2, 16) pass.
  ASSERT_OK(rt->Append({1, 2, 3, 4}).status());
  const size_t compiles_after_append = ctrl.compiled_passes.size();
  ASSERT_OK(
      rt->Prefill({1, 2, 3, 4}, /*last_token_logits_only=*/true).status());
  EXPECT_EQ(ctrl.compiled_passes.size(), compiles_after_append);
}

TEST(ChunkedPrefillTest, EarlySlicesKvSharedLogitsCompilesNonKvOnlyChunk) {
  struct EarlySliceTraits : FakePipelinedTraits {
    static bool SupportsKvOnlyPrefix(const Config&) { return true; }
    static bool EarlySlicesKvSharedLogits(const Config&) { return true; }
  };
  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      auto rt,
      TextDecoderRuntime<EarlySliceTraits>::CreateSynthetic(
          {}, {.max_seq_len = 16, .prefill_chunk_size = 2},
          std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK(rt->Prefill({1, 2}, /*last_token_logits_only=*/true).status());
  EXPECT_THAT(ctrl.kv_only_compiled_passes, IsEmpty());
  EXPECT_THAT(ctrl.compiled_passes, ::testing::Contains(Pair(2, 16)));
}

TEST(ChunkedPrefillTest, SingleTokenPrefillDoesNotReuseKvOnlyAppendPass) {
  struct KvOnlyTraits : FakePipelinedTraits {
    static bool SupportsKvOnlyPrefix(const Config&) { return true; }
  };
  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      auto rt,
      TextDecoderRuntime<KvOnlyTraits>::CreateSynthetic(
          {}, {.max_seq_len = 16, .prefill_chunk_size = 1},
          std::make_unique<FakeDeferredBackend>(&ctrl)));
  // Multi-token Append compiles a KV-only append pass for chunk size 1.
  ASSERT_OK(rt->Append({1, 2}).status());
  ASSERT_THAT(ctrl.kv_only_compiled_passes, ::testing::Contains(Pair(1, 16)));
  const size_t kv_only_before = ctrl.kv_only_compiled_passes.size();
  const size_t compiles_before = ctrl.compiled_passes.size();
  // 1-token Prefill needs logits (`use_kv_only == false`) and must not reuse
  // the KV-only append pass stored under `append_passes_[1]`.
  ASSERT_OK(rt->Prefill({3}, /*last_token_logits_only=*/true).status());
  EXPECT_EQ(ctrl.kv_only_compiled_passes.size(), kv_only_before);
  EXPECT_EQ(ctrl.compiled_passes.size(), compiles_before + 1);
  EXPECT_THAT(ctrl.compiled_passes.back(), Pair(1, 16));
}

TEST(ExtractTopKLogitsTest, OrdersByLogitThenTokenAndSkipsNaN) {
  const std::vector<float> values = {1.0f, std::nanf(""), 3.0f, 1.0f, 3.0f};
  const TopKLogits top3 = ExtractTopKLogits(values, 3);
  EXPECT_THAT(top3.tokens, ElementsAre(2, 4, 0));
  EXPECT_THAT(top3.logits, ElementsAre(3.0f, 3.0f, 1.0f));
  // NaN ranks last, and `k` is clamped to the number of values.
  const TopKLogits all = ExtractTopKLogits(values, 10);
  EXPECT_THAT(all.tokens, ElementsAre(2, 4, 0, 3, 1));
  EXPECT_THAT(ExtractTopKLogits(values, 0).tokens, IsEmpty());
  EXPECT_THAT(ExtractTopKLogits(values, -1).tokens, IsEmpty());
  EXPECT_THAT(ExtractTopKLogits({}, 3).tokens, IsEmpty());
}

TEST(AppendTopKTest, UsesDeviceTopKOrExtractsFromHostLogits) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl ctrl;
  ctrl.supports_deferred = false;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> ref_rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));

  EXPECT_THAT(rt->AppendTopK({1, 2}, /*top_k=*/0),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));

  // Without on-device top-k, the top-k come from the host logits.
  ASSERT_OK_AND_ASSIGN(const TopKLogits host_top_k,
                       rt->AppendTopK({1, 2}, /*top_k=*/3));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> ref_logits,
                       ref_rt->Append({1, 2}));
  const TopKLogits expected = ExtractTopKLogits(
      absl::MakeConstSpan(ref_logits).last(config.vocab_size), 3);
  EXPECT_EQ(host_top_k.tokens, expected.tokens);
  EXPECT_EQ(host_top_k.logits, expected.logits);

  // On-device top-k results are returned as is.
  ctrl.device_top_k = TopKLogits{.logits = {9.0f, 8.0f}, .tokens = {7, 3}};
  ASSERT_OK_AND_ASSIGN(const TopKLogits device_top_k,
                       rt->AppendTopK({5}, /*top_k=*/2));
  EXPECT_THAT(device_top_k.tokens, ElementsAre(7, 3));
  EXPECT_THAT(device_top_k.logits, ElementsAre(9.0f, 8.0f));
}

TEST(PipelinedDecodeTest, DecodeGreedyMatchesSequentialAndBoundsInFlight) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl pipe_ctrl;
  FakeDeferredControl seq_ctrl;
  seq_ctrl.supports_deferred = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> pipe_rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 16},
                           std::make_unique<FakeDeferredBackend>(&pipe_ctrl)));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> seq_rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 16},
                           std::make_unique<FakeDeferredBackend>(&seq_ctrl)));

  ASSERT_OK_AND_ASSIGN(const int first_pipe, pipe_rt->PrefillNextToken({1, 2}));
  ASSERT_OK_AND_ASSIGN(const int first_seq, seq_rt->PrefillNextToken({1, 2}));
  ASSERT_EQ(first_pipe, first_seq);

  ASSERT_OK_AND_ASSIGN(const std::vector<int> pipe_tokens,
                       pipe_rt->DecodeGreedy(first_pipe, 6));
  EXPECT_TRUE(pipe_rt->last_decode_pipelined());
  EXPECT_LE(pipe_ctrl.max_in_flight, ForwardPass::kMaxDeferredSteps);
  EXPECT_EQ(pipe_ctrl.max_in_flight, 2);

  ASSERT_OK_AND_ASSIGN(const std::vector<int> seq_tokens,
                       seq_rt->DecodeGreedy(first_seq, 6));
  EXPECT_FALSE(seq_rt->last_decode_pipelined());
  EXPECT_EQ(pipe_tokens, seq_tokens);
  EXPECT_EQ(pipe_rt->position(), seq_rt->position());
}

TEST(PipelinedDecodeTest, EarlyStopDrainsAndPropagatesDrainError) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK_AND_ASSIGN(const int first, rt->PrefillNextToken({1, 2}));
  int seen = 0;
  ASSERT_OK_AND_ASSIGN(
      const std::vector<int> tokens,
      rt->DecodeGreedy(first, 6, [&](int) { return ++seen == 2; }));
  EXPECT_EQ(tokens.size(), 2);
  EXPECT_EQ(ctrl.drain_calls, 1);

  // If `DrainDeferredSteps()` fails on early stop, the error is propagated.
  ctrl.drain_status = absl::DataLossError("drain failed");
  ASSERT_OK_AND_ASSIGN(const int first2, rt->PrefillNextToken({1, 2}));
  int seen2 = 0;
  EXPECT_THAT(rt->DecodeGreedy(first2, 6, [&](int) { return ++seen2 == 2; }),
              ::absl_testing::StatusIs(absl::StatusCode::kDataLoss));
}

TEST(PipelinedDecodeTest, WaitErrorDrainsDeferredSteps) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl ctrl;
  ctrl.fail_wait_on_call = 2;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK_AND_ASSIGN(const int first, rt->PrefillNextToken({1, 2}));
  EXPECT_THAT(rt->DecodeGreedy(first, 6),
              ::absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_GE(ctrl.drain_calls, 1);
}

TEST(PipelinedDecodeTest, DecodeSampledPipelinedMatchesSequentialAndFallsBack) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl pipe_ctrl;
  FakeDeferredControl seq_ctrl;
  seq_ctrl.supports_deferred = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> pipe_rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 16},
                           std::make_unique<FakeDeferredBackend>(&pipe_ctrl)));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> seq_rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 16},
                           std::make_unique<FakeDeferredBackend>(&seq_ctrl)));

  ASSERT_OK_AND_ASSIGN(const int first, pipe_rt->PrefillNextToken({3, 4}));
  ASSERT_OK_AND_ASSIGN(const int first_seq, seq_rt->PrefillNextToken({3, 4}));
  ASSERT_EQ(first, first_seq);

  const SamplingOptions opts{.temperature = 0.8f, .top_k = 4, .seed = 77};
  Sampler pipe_sampler(opts);
  Sampler seq_sampler(opts);
  ASSERT_OK_AND_ASSIGN(const std::vector<int> pipe_tokens,
                       pipe_rt->DecodeSampled(first, 5, pipe_sampler));
  EXPECT_TRUE(pipe_rt->last_decode_pipelined());
  ASSERT_OK_AND_ASSIGN(const std::vector<int> seq_tokens,
                       seq_rt->DecodeSampled(first_seq, 5, seq_sampler));
  EXPECT_FALSE(seq_rt->last_decode_pipelined());
  EXPECT_EQ(pipe_tokens, seq_tokens);

  // `repetition_penalty != 1.0f` falls back to non-pipelined decode.
  ASSERT_OK(pipe_rt->PrefillNextToken({3, 4}).status());
  Sampler penalized(SamplingOptions{
      .temperature = 0.8f, .top_k = 4, .repetition_penalty = 1.2f});
  ASSERT_OK(pipe_rt->DecodeSampled(first, 2, penalized).status());
  EXPECT_FALSE(pipe_rt->last_decode_pipelined());

  // `top_k > MaxDeferredTopK()` falls back to non-pipelined decode.
  ASSERT_OK(pipe_rt->PrefillNextToken({3, 4}).status());
  Sampler wide_topk(SamplingOptions{.temperature = 0.8f, .top_k = 12});
  ASSERT_OK(pipe_rt->DecodeSampled(first, 2, wide_topk).status());
  EXPECT_FALSE(pipe_rt->last_decode_pipelined());
}

TEST(PipelinedDecodeTest,
     AppendNextTokenPipelinesSingleStepsAndMatchesSequential) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl pipe_ctrl;
  FakeDeferredControl seq_ctrl;
  seq_ctrl.supports_deferred = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> pipe_rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 16},
                           std::make_unique<FakeDeferredBackend>(&pipe_ctrl)));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> seq_rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 16},
                           std::make_unique<FakeDeferredBackend>(&seq_ctrl)));

  ASSERT_OK_AND_ASSIGN(int tok_pipe, pipe_rt->PrefillNextToken({1, 2}));
  ASSERT_OK_AND_ASSIGN(int tok_seq, seq_rt->PrefillNextToken({1, 2}));
  ASSERT_EQ(tok_pipe, tok_seq);

  std::vector<int> pipe_tokens;
  std::vector<int> seq_tokens;
  for (int i = 0; i < 6; ++i) {
    ASSERT_OK_AND_ASSIGN(tok_pipe, pipe_rt->AppendNextToken({tok_pipe}));
    ASSERT_OK_AND_ASSIGN(tok_seq, seq_rt->AppendNextToken({tok_seq}));
    pipe_tokens.push_back(tok_pipe);
    seq_tokens.push_back(tok_seq);
    EXPECT_EQ(pipe_rt->position(), seq_rt->position());
  }
  EXPECT_EQ(pipe_tokens, seq_tokens);
  EXPECT_EQ(pipe_ctrl.max_in_flight, ForwardPass::kMaxDeferredSteps);
  EXPECT_EQ(pipe_ctrl.drain_calls, 0);

  // Resetting drains the speculatively enqueued next step cleanly.
  ASSERT_OK(pipe_rt->ResetSequence());
  EXPECT_EQ(pipe_ctrl.drain_calls, 1);
  EXPECT_EQ(pipe_rt->position(), 0);
}

TEST(PipelinedDecodeTest,
     AppendTopKPipelinesSingleStepsAndDrainsOnSwitchOrTruncate) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl pipe_ctrl;
  FakeDeferredControl seq_ctrl;
  seq_ctrl.supports_deferred = false;

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> pipe_rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 16},
                           std::make_unique<FakeDeferredBackend>(&pipe_ctrl)));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> seq_rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 16},
                           std::make_unique<FakeDeferredBackend>(&seq_ctrl)));

  ASSERT_OK_AND_ASSIGN(int tok_pipe, pipe_rt->PrefillNextToken({2, 3}));
  ASSERT_OK_AND_ASSIGN(int tok_seq, seq_rt->PrefillNextToken({2, 3}));
  ASSERT_EQ(tok_pipe, tok_seq);

  for (int i = 0; i < 4; ++i) {
    ASSERT_OK_AND_ASSIGN(const TopKLogits pk,
                         pipe_rt->AppendTopK({tok_pipe}, /*top_k=*/4));
    ASSERT_OK_AND_ASSIGN(const TopKLogits sk,
                         seq_rt->AppendTopK({tok_seq}, /*top_k=*/4));
    EXPECT_EQ(pk.tokens, sk.tokens);
    EXPECT_EQ(pk.logits, sk.logits);
    tok_pipe = pk.tokens[0];
    tok_seq = sk.tokens[0];
  }
  EXPECT_EQ(pipe_ctrl.max_in_flight, ForwardPass::kMaxDeferredSteps);
  EXPECT_EQ(pipe_ctrl.drain_calls, 0);

  // Switching top_k drains the speculative step and still matches sequential.
  ASSERT_OK_AND_ASSIGN(const TopKLogits pk2,
                       pipe_rt->AppendTopK({tok_pipe}, /*top_k=*/2));
  ASSERT_OK_AND_ASSIGN(const TopKLogits sk2,
                       seq_rt->AppendTopK({tok_seq}, /*top_k=*/2));
  EXPECT_EQ(pk2.tokens, sk2.tokens);
  EXPECT_EQ(pk2.logits, sk2.logits);
  EXPECT_EQ(pipe_ctrl.drain_calls, 1);

  // Full-logits `Decode` drains before running synchronously and matches.
  ASSERT_OK_AND_ASSIGN(const std::vector<float> pl,
                       pipe_rt->Decode(pk2.tokens[0]));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> sl,
                       seq_rt->Decode(sk2.tokens[0]));
  EXPECT_EQ(pl, sl);
  EXPECT_EQ(pipe_ctrl.drain_calls, 2);

  // `DecodeNextToken` pipelines too, and `Truncate` drains the pending step.
  ASSERT_OK_AND_ASSIGN(const int next_p, pipe_rt->DecodeNextToken(1));
  ASSERT_OK_AND_ASSIGN(const int next_s, seq_rt->DecodeNextToken(1));
  EXPECT_EQ(next_p, next_s);
  ASSERT_OK(pipe_rt->Truncate(pipe_rt->position() - 1));
  ASSERT_OK(seq_rt->Truncate(seq_rt->position() - 1));
  EXPECT_EQ(pipe_ctrl.drain_calls, 3);
  EXPECT_EQ(pipe_rt->position(), seq_rt->position());

  // Multi-token `Append` after `DecodeNextToken` drains and matches.
  ASSERT_OK_AND_ASSIGN(const int after_p, pipe_rt->DecodeNextToken(2));
  ASSERT_OK_AND_ASSIGN(const int after_s, seq_rt->DecodeNextToken(2));
  EXPECT_EQ(after_p, after_s);
  ASSERT_OK_AND_ASSIGN(const std::vector<float> app_p, pipe_rt->Append({3, 4}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> app_s, seq_rt->Append({3, 4}));
  EXPECT_EQ(app_p, app_s);
  EXPECT_EQ(pipe_ctrl.drain_calls, 4);
}

TEST(PipelinedDecodeTest, DestroyingRuntimeDrainsPendingSingleStep) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK_AND_ASSIGN(const int first, rt->PrefillNextToken({1, 2}));
  ASSERT_OK(rt->AppendNextToken({first}).status());
  EXPECT_EQ(ctrl.queued_steps, 1);
  EXPECT_EQ(ctrl.drain_calls, 0);

  rt.reset();
  EXPECT_EQ(ctrl.drain_calls, 1);
  EXPECT_EQ(ctrl.queued_steps, 0);
}

TEST(PipelinedDecodeTest, CompilingAppendPassesDrainsPendingSingleStep) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl pipe_ctrl;
  FakeDeferredControl seq_ctrl;
  seq_ctrl.supports_deferred = false;
  const RuntimeOptions options{.max_seq_len = 16, .prefill_buckets = {8, 4, 2}};
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> pipe_rt,
      Runtime::CreateSynthetic(
          config, options, std::make_unique<FakeDeferredBackend>(&pipe_ctrl)));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> seq_rt,
      Runtime::CreateSynthetic(
          config, options, std::make_unique<FakeDeferredBackend>(&seq_ctrl)));

  ASSERT_OK_AND_ASSIGN(int tok_pipe, pipe_rt->AppendNextToken({1, 2}));
  ASSERT_OK_AND_ASSIGN(int tok_seq, seq_rt->AppendNextToken({1, 2}));
  ASSERT_EQ(tok_pipe, tok_seq);
  ASSERT_OK_AND_ASSIGN(tok_pipe, pipe_rt->AppendNextToken({tok_pipe}));
  ASSERT_OK_AND_ASSIGN(tok_seq, seq_rt->AppendNextToken({tok_seq}));
  ASSERT_EQ(tok_pipe, tok_seq);
  EXPECT_EQ(pipe_ctrl.queued_steps, 1);

  // `Append` compiling the 4-token pass drains the speculative step first.
  ASSERT_OK_AND_ASSIGN(const std::vector<float> app_p,
                       pipe_rt->Append({3, 4, 5, 6}));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> app_s,
                       seq_rt->Append({3, 4, 5, 6}));
  EXPECT_EQ(app_p, app_s);
  EXPECT_EQ(pipe_ctrl.drain_calls, 1);

  // So does `Warmup` compiling the 8-token pass.
  ASSERT_OK(pipe_rt->AppendNextToken({1}).status());
  EXPECT_EQ(pipe_ctrl.queued_steps, 1);
  ASSERT_OK(pipe_rt->Warmup());
  EXPECT_EQ(pipe_ctrl.drain_calls, 2);
  EXPECT_EQ(pipe_ctrl.compiles_with_queued_steps, 0);
}

TEST(PipelinedDecodeTest, NonPipelinedSingleStepsReportDecodeCompileTime) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl ctrl;
  ctrl.supports_deferred = false;
  ctrl.compile_delay = absl::Milliseconds(1);

  // `DecodeNextToken` compiling the decode pass on the non-pipelined path.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> decode_rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK_AND_ASSIGN(const int first, decode_rt->PrefillNextToken({1, 2}));
  ASSERT_OK(decode_rt->DecodeNextToken(first).status());
  EXPECT_GE(decode_rt->last_decode_compile_duration(), absl::Milliseconds(1));

  // `AppendNextToken` and `AppendTopK` doing so through `RunAppend`.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> append_rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK_AND_ASSIGN(const int first2, append_rt->PrefillNextToken({1, 2}));
  ASSERT_OK(append_rt->AppendNextToken({first2}).status());
  EXPECT_GE(append_rt->last_prefill_compile_duration(), absl::Milliseconds(1));

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> top_k_rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK_AND_ASSIGN(const int first3, top_k_rt->PrefillNextToken({1, 2}));
  ASSERT_OK(top_k_rt->AppendTopK({first3}, /*top_k=*/4).status());
  EXPECT_GE(top_k_rt->last_prefill_compile_duration(), absl::Milliseconds(1));
}

TEST(PipelinedDecodeTest, BenchmarkIdentifiesDecodeCompiledDuringPrefill) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  FakeDeferredControl ctrl;
  ctrl.compile_delay = absl::Milliseconds(1);
  ASSERT_OK_AND_ASSIGN(
      auto runtime,
      Runtime::CreateSynthetic({}, {.max_seq_len = 16, .prefill_chunk_size = 2},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  // The third prompt token uses the decode pass, not another full chunk.
  ASSERT_OK_AND_ASSIGN(
      const auto metrics,
      runtime->Benchmark({.prefill_tokens = 3, .decode_steps = 1}));
  EXPECT_TRUE(metrics.prefill_compiled_decode);
  EXPECT_GT(metrics.decode_compile_ms, 0);
  EXPECT_GE(metrics.prefill_compile_ms, metrics.decode_compile_ms);
}

TEST(PipelinedDecodeTest, BenchmarkValidatesSamplingOptions) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;
  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic(config, {.max_seq_len = 16},
                               std::make_unique<FakeDeferredBackend>(&ctrl)));
  BenchmarkOptions bad;
  bad.prefill_tokens = 2;
  bad.decode_steps = 2;
  bad.sampling.repetition_penalty = 0.0f;
  EXPECT_THAT(rt->Benchmark(bad),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  bad.sampling =
      SamplingOptions{.temperature = std::numeric_limits<float>::quiet_NaN()};
  EXPECT_THAT(rt->Benchmark(bad),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(PipelinedDecodeTest, ValidateAndBuildBenchmarkPromptAvoidsOverflow) {
  constexpr int kMaxInt = std::numeric_limits<int>::max();
  constexpr int kMinInt = std::numeric_limits<int>::min();
  for (const auto& [prefill, decode, max_seq] :
       std::vector<std::tuple<int, int, int>>{
           {kMaxInt, 1, 16},
           {1, kMaxInt, 16},
           {kMaxInt, kMaxInt, kMaxInt},
           {1, 0, 0},
           {1, 0, -1},
           {1, 0, kMinInt},
       }) {
    BenchmarkOptions opts;
    opts.prefill_tokens = prefill;
    opts.decode_steps = decode;
    EXPECT_THAT(
        runtime_internal::ValidateAndBuildBenchmarkPrompt(opts, max_seq, 64),
        ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
  BenchmarkOptions ok;
  ok.prefill_tokens = 10;
  ok.decode_steps = 6;
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> prompt,
      runtime_internal::ValidateAndBuildBenchmarkPrompt(ok, /*max_seq_len=*/16,
                                                        /*vocab_size=*/64));
  EXPECT_EQ(prompt.size(), 10);
  for (int token : prompt) {
    EXPECT_GE(token, 1);
    EXPECT_LT(token, 64);
  }
  // Exercises `static_cast<int64_t>(vocab_size) - 1` at `INT_MIN` and `INT_MAX`
  // without signed overflow/underflow.
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> min_vocab_prompt,
      runtime_internal::ValidateAndBuildBenchmarkPrompt(
          ok, /*max_seq_len=*/16, /*vocab_size=*/kMinInt));
  EXPECT_EQ(min_vocab_prompt.size(), 10);
  ASSERT_OK_AND_ASSIGN(
      std::vector<int> max_vocab_prompt,
      runtime_internal::ValidateAndBuildBenchmarkPrompt(
          ok, /*max_seq_len=*/16, /*vocab_size=*/kMaxInt));
  EXPECT_EQ(max_vocab_prompt.size(), 10);
  for (int token : max_vocab_prompt) {
    EXPECT_GE(token, 1);
    EXPECT_LT(token, kMaxInt);
  }
}

TEST(WeightHooksBufferlessStubTest, QuantizersPreserveMetadataWithoutBuffers) {
  TensorHandle stub(TensorInit{
      .name = "w",
      .type = Type::kI4,
      .shape = {8, 64},
      .quantization = std::make_shared<BlockwiseQuantization>(
          std::vector<float>(16, 1.0f), std::vector<int64_t>{}, 32, 0)});
  ASSERT_EQ(stub.GetBufferPtr(), nullptr);

  ASSERT_OK_AND_ASSIGN(TensorHandle i8, QuantizeTensorToInt8Channel("w", stub));
  EXPECT_EQ(i8.GetBufferPtr(), nullptr);
  EXPECT_EQ(i8.GetType(), Type::kI8);
  EXPECT_EQ(i8.GetShape(), (Shape{8, 64}));
  ASSERT_NE(i8.GetQuantization(), nullptr);

  ASSERT_OK_AND_ASSIGN(TensorHandle i4, QuantizeTensorToInt4Channel("w", stub));
  EXPECT_EQ(i4.GetBufferPtr(), nullptr);
  EXPECT_EQ(i4.GetType(), Type::kI4);
  EXPECT_EQ(i4.GetShape(), (Shape{8, 64}));
  ASSERT_NE(i4.GetQuantization(), nullptr);

  ASSERT_OK_AND_ASSIGN(TensorHandle i2c,
                       QuantizeTensorToInt2Channel("w", stub));
  EXPECT_EQ(i2c.GetBufferPtr(), nullptr);
  EXPECT_EQ(i2c.GetType(), Type::kI2);
  EXPECT_EQ(i2c.GetShape(), (Shape{8, 64}));
  ASSERT_NE(i2c.GetQuantization(), nullptr);

  ASSERT_OK_AND_ASSIGN(TensorHandle i2b,
                       QuantizeTensorToInt2Block32("w", stub));
  EXPECT_EQ(i2b.GetBufferPtr(), nullptr);
  EXPECT_EQ(i2b.GetType(), Type::kI2);
  EXPECT_EQ(i2b.GetShape(), (Shape{8, 64}));
  ASSERT_NE(i2b.GetQuantization(), nullptr);

  ASSERT_OK_AND_ASSIGN(TensorHandle q4, QuantizeTensorToQ4_0("w", stub));
  EXPECT_EQ(q4.GetBufferPtr(), nullptr);
  EXPECT_EQ(q4.GetType(), Type::kI4);
  EXPECT_EQ(q4.GetShape(), (Shape{8, 64}));
  ASSERT_NE(q4.GetQuantization(), nullptr);

  TensorHandle bf16_stub(
      TensorInit{.name = "b", .type = Type::kBF16, .shape = {4, 4}});
  ASSERT_OK(BF16ToFp32Hooks().OnLoaded("b", bf16_stub));
  EXPECT_EQ(bf16_stub.GetBufferPtr(), nullptr);
  EXPECT_EQ(bf16_stub.GetType(), Type::kFP32);
}

// The bytes of the buffer of `tensor`.
std::vector<std::byte> BufferBytes(const TensorHandle& tensor) {
  std::shared_ptr<Buffer> buffer = tensor.GetBufferPtr();
  if (buffer == nullptr) return {};
  const LockedBufferSpan<const std::byte> locked = buffer->Lock();
  return std::vector<std::byte>(locked.data(), locked.data() + locked.size());
}

// Symmetric block-32 `Q4_0` inputs take a direct unpacking fast path in the
// INT4 channel and INT2 block-32 quantizers; it must match quantizing the
// dequantized FP32 weight.
TEST(WeightHooksQuantizationTest, SymmetricQ4_0InputMatchesDequantizedFp32) {
  constexpr int kRows = 4;
  constexpr int kCols = 64;
  constexpr int kBlockSize = 32;
  std::shared_ptr<OwningCpuBuffer> q4_buffer =
      OwningCpuBuffer::Allocate<Type::kI4>(kRows * kCols);
  int4_t* packed = q4_buffer->Span<int4_t>().data();
  std::vector<float> scales(kRows * kCols / kBlockSize);
  for (size_t b = 0; b < scales.size(); ++b) {
    scales[b] = 0.125f * static_cast<float>(b + 1);
  }
  std::vector<float> dequantized(kRows * kCols);
  for (int k = 0; k < kRows * kCols; k += 2) {
    const int v0 = (k * 5 + 1) % 16 - 8;
    const int v1 = (k * 3 + 7) % 16 - 8;
    packed[k / 2].a = v0;
    packed[k / 2].b = v1;
    const float scale = scales[k / kBlockSize];
    dequantized[k] = static_cast<float>(v0) * scale;
    dequantized[k + 1] = static_cast<float>(v1) * scale;
  }
  const TensorHandle q4(
      {.name = "w",
       .type = Type::kI4,
       .shape = {kRows, kCols},
       .buffer = q4_buffer,
       .quantization = std::make_shared<BlockwiseQuantization>(
           scales, ZeroPoints{}, kBlockSize, /*quantized_dimension=*/0)});
  const TensorHandle fp32(
      {.name = "w",
       .type = Type::kFP32,
       .shape = {kRows, kCols},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>(dequantized)});

  ASSERT_OK_AND_ASSIGN(TensorHandle i4_from_q4,
                       QuantizeTensorToInt4Channel("w", q4));
  ASSERT_OK_AND_ASSIGN(TensorHandle i4_from_fp32,
                       QuantizeTensorToInt4Channel("w", fp32));
  EXPECT_EQ(BufferBytes(i4_from_q4), BufferBytes(i4_from_fp32));
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& i4_q4_quant,
      i4_from_q4.GetQuantization()->As<const PerChannelAffineQuantization>());
  ASSERT_OK_AND_ASSIGN(
      const PerChannelAffineQuantization& i4_fp32_quant,
      i4_from_fp32.GetQuantization()->As<const PerChannelAffineQuantization>());
  EXPECT_EQ(i4_q4_quant.scales, i4_fp32_quant.scales);

  ASSERT_OK_AND_ASSIGN(TensorHandle i2_from_q4,
                       QuantizeTensorToInt2Block32("w", q4));
  ASSERT_OK_AND_ASSIGN(TensorHandle i2_from_fp32,
                       QuantizeTensorToInt2Block32("w", fp32));
  EXPECT_EQ(BufferBytes(i2_from_q4), BufferBytes(i2_from_fp32));
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& i2_q4_quant,
      i2_from_q4.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_OK_AND_ASSIGN(
      const BlockwiseQuantization& i2_fp32_quant,
      i2_from_fp32.GetQuantization()->As<const BlockwiseQuantization>());
  EXPECT_EQ(i2_q4_quant.scales, i2_fp32_quant.scales);
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& i2_q4_zps,
                       i2_q4_quant.zero_points.Data<float>());
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& i2_fp32_zps,
                       i2_fp32_quant.zero_points.Data<float>());
  EXPECT_EQ(i2_q4_zps, i2_fp32_zps);
}

// Non-finite inputs are clamped to the FP16 range before INT2 block-32
// quantization, so the block scale and zero point stay finite.
TEST(WeightHooksQuantizationTest, Int2Block32SanitizesNonFiniteInputs) {
  constexpr int kRows = 2;
  constexpr int kCols = 32;
  std::vector<float> values(kRows * kCols);
  for (int k = 0; k < kRows * kCols; ++k) {
    values[k] = 0.25f * static_cast<float>(k % 7 - 3);
  }
  values[kCols + 1] = std::numeric_limits<float>::quiet_NaN();
  values[kCols + 5] = std::numeric_limits<float>::infinity();
  values[kCols + 9] = -std::numeric_limits<float>::infinity();
  const TensorHandle fp32(
      {.name = "w",
       .type = Type::kFP32,
       .shape = {kRows, kCols},
       .buffer = OwningCpuBuffer::Copy<Type::kFP32>(values)});

  ASSERT_OK_AND_ASSIGN(TensorHandle i2, QuantizeTensorToInt2Block32("w", fp32));
  ASSERT_OK_AND_ASSIGN(const BlockwiseQuantization& quant,
                       i2.GetQuantization()->As<const BlockwiseQuantization>());
  ASSERT_EQ(quant.scales.size(), kRows);
  ASSERT_OK_AND_ASSIGN(const std::vector<float>& zps,
                       quant.zero_points.Data<float>());
  ASSERT_EQ(zps.size(), kRows);
  for (int r = 0; r < kRows; ++r) {
    EXPECT_TRUE(std::isfinite(quant.scales[r])) << "row " << r;
    EXPECT_GT(quant.scales[r], 0.0f) << "row " << r;
    EXPECT_TRUE(std::isfinite(zps[r])) << "row " << r;
  }
}

class ParallelRowReadTestBuffer final : public Buffer {
 public:
  ParallelRowReadTestBuffer(std::vector<float> data, int rows, int cols,
                            int fail_row)
      : backing_(OwningCpuBuffer::Copy<Type::kFP32>(data)),
        data_(std::move(data)),
        rows_(rows),
        cols_(cols),
        fail_row_(fail_row) {}

  static internal::TypeId TypeId() {
    return internal::TypeId::Get<ParallelRowReadTestBuffer>();
  }
  internal::TypeId GetTypeId() const override { return TypeId(); }
  bool IsA(internal::TypeId id) const override { return id == TypeId(); }
  absl::StatusOr<size_t> ByteSize() const override { return backing_->size(); }
  bool TryReadRowAsFp32(int row, absl::Span<float> out) const override {
    if (row < 0 || row >= rows_ || out.size() != static_cast<size_t>(cols_) ||
        row == fail_row_) {
      return false;
    }
    direct_reads_.fetch_add(1, std::memory_order_relaxed);
    std::copy_n(data_.data() + static_cast<size_t>(row) * cols_, cols_,
                out.data());
    return true;
  }
  LockedBufferSpan<const std::byte> Lock() override { return backing_->Lock(); }
  int direct_reads() const {
    return direct_reads_.load(std::memory_order_relaxed);
  }

 private:
  std::shared_ptr<OwningCpuBuffer> backing_;
  std::vector<float> data_;
  int rows_;
  int cols_;
  int fail_row_;
  mutable std::atomic<int> direct_reads_{0};
};

TEST(EmbedTokensTest, ParallelDirectRowReadMatchesExpectedAndFallsBack) {
  constexpr int kVocab = 40;
  constexpr int kHidden = 2048;
  std::vector<float> table_data(static_cast<size_t>(kVocab) * kHidden);
  for (int r = 0; r < kVocab; ++r) {
    for (int c = 0; c < kHidden; ++c) {
      table_data[static_cast<size_t>(r) * kHidden + c] =
          static_cast<float>(r * 10000 + c) * 0.001f;
    }
  }
  // 32 * 2048 = 65536 elements exercises the `ParallelFor` path.
  std::vector<int> tokens(32);
  for (int i = 0; i < 32; ++i) tokens[i] = (i * 7 + 3) % kVocab;

  auto direct_buf = std::make_shared<ParallelRowReadTestBuffer>(
      table_data, kVocab, kHidden, /*fail_row=*/-1);
  const TensorHandle direct_table({.name = "emb",
                                   .type = Type::kFP32,
                                   .shape = {kVocab, kHidden},
                                   .buffer = direct_buf});
  ASSERT_OK_AND_ASSIGN(const std::vector<float> embedded,
                       EmbedTokens(direct_table, kVocab, kHidden, tokens));
  EXPECT_EQ(direct_buf->direct_reads(), 32);
  ASSERT_EQ(embedded.size(), tokens.size() * kHidden);
  for (size_t i = 0; i < tokens.size(); ++i) {
    const int r = tokens[i];
    for (int c = 0; c < kHidden; c += 257) {
      EXPECT_FLOAT_EQ(embedded[i * kHidden + c],
                      table_data[static_cast<size_t>(r) * kHidden + c]);
    }
  }

  // Mid-pass failure on a row cleanly falls back to sequential `Lock()` lookup.
  auto fallback_buf = std::make_shared<ParallelRowReadTestBuffer>(
      table_data, kVocab, kHidden, /*fail_row=*/tokens[17]);
  const TensorHandle fallback_table({.name = "emb_fb",
                                     .type = Type::kFP32,
                                     .shape = {kVocab, kHidden},
                                     .buffer = fallback_buf});
  ASSERT_OK_AND_ASSIGN(const std::vector<float> fallback_embedded,
                       EmbedTokens(fallback_table, kVocab, kHidden, tokens));
  EXPECT_EQ(fallback_embedded, embedded);
}

TEST(PipelinedDecodeTest, WarmupDefersCachedPassWhenBucketCoversHalfContext) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;

  // Bucket 256 >= kMinUncachedAppendBucket and 256 * 2 >= 512: Warmup compiles
  // only decode + uncached 256, deferring cached 256 until a second 256-token
  // chunk arrives.
  FakeDeferredControl deferred_ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> deferred_rt,
      Runtime::CreateSynthetic(
          config, {.max_seq_len = 512, .prefill_buckets = {256}},
          std::make_unique<FakeDeferredBackend>(&deferred_ctrl)));
  ASSERT_OK(deferred_rt->Warmup());
  EXPECT_THAT(deferred_ctrl.compiled_passes,
              ElementsAre(Pair(1, 512), Pair(256, 0)));

  const std::vector<int> chunk(256, 1);
  ASSERT_OK(deferred_rt->AppendNextToken(chunk).status());
  EXPECT_EQ(deferred_ctrl.compiled_passes.size(), 2);

  ASSERT_OK(deferred_rt->AppendNextToken(chunk).status());
  EXPECT_THAT(deferred_ctrl.compiled_passes,
              ElementsAre(Pair(1, 512), Pair(256, 0), Pair(256, 512)));

  // When 256 * 2 < max_seq_len, Warmup still compiles both uncached and cached
  // passes up front.
  FakeDeferredControl eager_ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> eager_rt,
      Runtime::CreateSynthetic(
          config, {.max_seq_len = 1024, .prefill_buckets = {256}},
          std::make_unique<FakeDeferredBackend>(&eager_ctrl)));
  ASSERT_OK(eager_rt->Warmup());
  EXPECT_THAT(eager_ctrl.compiled_passes,
              ElementsAre(Pair(1, 1024), Pair(256, 0), Pair(256, 1024)));
}

TEST(PipelinedDecodeTest, WarmupCompilesMissingPassesInSingleBatch) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;

  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Runtime> rt,
      Runtime::CreateSynthetic(
          config, {.max_seq_len = 1024, .prefill_buckets = {256, 512}},
          std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK(rt->Warmup());
  // Decode + uncached 512 (cached 512 deferred since 512 * 2 >= 1024) +
  // uncached 256 + cached 256 (buckets sorted descending) are sent together in
  // one `CompileBatch` call.
  EXPECT_THAT(ctrl.compile_batches,
              ::testing::ElementsAre(::testing::ElementsAre(
                  ::testing::Pair(1, 1024), ::testing::Pair(512, 0),
                  ::testing::Pair(256, 0), ::testing::Pair(256, 1024))));

  // A second `Warmup()` finds all warmup passes already compiled.
  ASSERT_OK(rt->Warmup());
  EXPECT_EQ(ctrl.compile_batches.size(), 1);
}

TEST(PipelinedDecodeTest, DecodeTimingBreakdownAccumulatesAndResets) {
  using Runtime = TextDecoderRuntime<FakePipelinedTraits>;
  const FakePipelinedConfig config;

  FakeDeferredControl ctrl;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Runtime> rt,
                       Runtime::CreateSynthetic(
                           config, {.max_seq_len = 32, .prefill_buckets = {4}},
                           std::make_unique<FakeDeferredBackend>(&ctrl)));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> logits,
                       rt->Prefill({1, 2, 3, 4}));
  const int first_tok = ArgMax(logits);

  // Pipelined `DecodeGreedy` populates `last_decode_timing_breakdown()`.
  ASSERT_OK_AND_ASSIGN(const std::vector<int> greedy_toks,
                       rt->DecodeGreedy(first_tok, /*max_tokens=*/4));
  ASSERT_EQ(greedy_toks.size(), 4);
  EXPECT_TRUE(rt->last_decode_pipelined());
  {
    const ForwardPass::DecodeTimingBreakdown tb =
        rt->last_decode_timing_breakdown();
    EXPECT_EQ(tb.steps, 4);
    EXPECT_DOUBLE_EQ(tb.gpu_sum_ms, 2.5);
    EXPECT_DOUBLE_EQ(tb.gpu_span_ms, 2.75);
    EXPECT_GE(tb.provide_ms, 0.0);
  }

  // `max_tokens <= 0` resets stale timing breakdown metrics.
  ASSERT_OK_AND_ASSIGN(const std::vector<int> empty_toks,
                       rt->DecodeGreedy(first_tok, /*max_tokens=*/0));
  EXPECT_TRUE(empty_toks.empty());
  EXPECT_FALSE(rt->last_decode_pipelined());
  EXPECT_EQ(rt->last_decode_timing_breakdown().steps, 0);
  EXPECT_DOUBLE_EQ(rt->last_decode_timing_breakdown().gpu_sum_ms, 0.0);

  // Pure-greedy `DecodeSampled` pipelines and repopulates timing breakdown.
  Sampler greedy_sampler(SamplingOptions{.temperature = 0.0f});
  ASSERT_OK_AND_ASSIGN(
      const std::vector<int> sampled_toks,
      rt->DecodeSampled(first_tok, /*max_tokens=*/3, greedy_sampler, {}));
  ASSERT_EQ(sampled_toks.size(), 3);
  EXPECT_TRUE(rt->last_decode_pipelined());
  EXPECT_EQ(rt->last_decode_timing_breakdown().steps, 3);

  // Non-pipelined decode resets `last_decode_timing_breakdown()`.
  ctrl.supports_deferred = false;
  ASSERT_OK_AND_ASSIGN(const std::vector<int> seq_toks,
                       rt->DecodeGreedy(first_tok, /*max_tokens=*/2));
  ASSERT_EQ(seq_toks.size(), 2);
  EXPECT_FALSE(rt->last_decode_pipelined());
  EXPECT_EQ(rt->last_decode_timing_breakdown().steps, 0);

  // Failed decode leaves `last_decode_timing_breakdown()` reset rather than
  // exposing stale metrics from an earlier pipelined run.
  ctrl.supports_deferred = true;
  ASSERT_OK(rt->DecodeGreedy(first_tok, /*max_tokens=*/2).status());
  ASSERT_EQ(rt->last_decode_timing_breakdown().steps, 2);
  ctrl.fail_wait_on_call = 10;  // 4 + 3 + 2 = 9 completed waits so far.
  EXPECT_FALSE(rt->DecodeGreedy(first_tok, /*max_tokens=*/2).ok());
  EXPECT_EQ(rt->last_decode_timing_breakdown().steps, 0);
}

TEST(FormatMissingWeightsErrorTest, NamesAtMostFiveMissingTensors) {
  const std::vector<std::string> missing = {"a", "b", "c", "d", "e", "f"};
  EXPECT_THAT(FormatMissingWeightsError("Gemma4", "tflite", 10, missing),
              ::absl_testing::StatusIs(
                  absl::StatusCode::kNotFound,
                  "tflite is missing 6 of 10 Gemma4 decoder tensors, e.g. "
                  "a, b, c, d, e"));
}

struct FakeTfliteTraits : FakePipelinedTraits {
  static absl::StatusOr<Config> InferConfigFromTflite(
      const TfliteWeightSource& src) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const int sg,
        src.FindSignatureSubgraph(TfliteModelRole::kPrefillDecode, "decode",
                                  SignatureLookupMode::kAllowFallback));
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const TfliteSubgraphInfo info,
        src.InspectSubgraph(TfliteModelRole::kPrefillDecode, sg));
    if (info.tensors.empty() || info.tensors[0].shape.size() != 2) {
      return absl::InvalidArgumentError("Unexpected synthetic TFLite shape");
    }
    return Config{.vocab_size = info.tensors[0].shape[0],
                  .hidden_size = info.tensors[0].shape[1]};
  }

  static absl::StatusOr<TfliteWeightMapping> MapTfliteWeights(
      const Config&, const TfliteWeightSource& src) {
    LRT_TENSOR_ASSIGN_OR_RETURN(
        const int sg,
        src.FindSignatureSubgraph(TfliteModelRole::kPrefillDecode, "decode",
                                  SignatureLookupMode::kAllowFallback));
    TfliteWeightMapping mapping;
    mapping.graph_to_tflite["embed"] = {
        .single = TfliteTensorRef{TfliteModelRole::kPrefillDecode, sg, 0}};
    return mapping;
  }

  static void RegisterTfliteCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& weights, const Config&) {
    weights.Register<QuantizedScaleHooks>();
  }
};

std::string BuildTinyTfliteEmbedFlatBuffer() {
  flatbuffers::FlatBufferBuilder fbb;
  // 4 rows x 4 cols INT2 packed (4 bytes total, 1 byte per row).
  const std::vector<uint8_t> i2_bytes = {0b11100100, 0b00011011, 0b01010101,
                                         0b10101010};
  const std::vector<float> scales = {0.25f, 0.5f, 0.75f, 1.0f};
  const std::vector<int64_t> zps = {0, 0, 0, 0};

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(fbb, fbb.CreateVector(i2_bytes)));
  const auto q = tflite::CreateQuantizationParameters(
      fbb, 0, 0, fbb.CreateVector(scales), fbb.CreateVector(zps),
      tflite::QuantizationDetails_NONE, 0, 0);
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  tensors.push_back(tflite::CreateTensor(
      fbb, fbb.CreateVector(std::vector<int32_t>{4, 4}),
      tflite::TensorType_INT2, 0, fbb.CreateString("embed_i2"), q));
  const auto sg = tflite::CreateSubGraph(fbb, fbb.CreateVector(tensors), 0, 0,
                                         0, fbb.CreateString("decode"));
  const auto sig =
      tflite::CreateSignatureDef(fbb, 0, 0, fbb.CreateString("decode"), 0);
  const auto model = tflite::CreateModel(
      fbb, 3, 0,
      fbb.CreateVector(std::vector<flatbuffers::Offset<tflite::SubGraph>>{sg}),
      fbb.CreateString("tiny"), fbb.CreateVector(buffers), 0, 0,
      fbb.CreateVector(
          std::vector<flatbuffers::Offset<tflite::SignatureDef>>{sig}));
  tflite::FinishModelBuffer(fbb, model);
  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

TEST(TextDecoderRuntimeTfliteTest, PreservesNativeQatAndReportsTfliteMode) {
  const std::string fb = BuildTinyTfliteEmbedFlatBuffer();

  FakeDeferredControl unsupported_ctrl;
  // Models without TFLite traits reject tflite_models cleanly.
  EXPECT_THAT(
      TextDecoderRuntime<FakePipelinedTraits>::Create(
          {.tflite_models = {.prefill_decode = fb}, .load_tokenizer = false},
          std::make_unique<FakeDeferredBackend>(&unsupported_ctrl)),
      ::absl_testing::StatusIs(absl::StatusCode::kUnimplemented));

  class InspectingBackend final : public FakeDeferredBackend {
   public:
    using FakeDeferredBackend::FakeDeferredBackend;
    absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
        const FakePipelinedConfig& config,
        ::litert::tensor::examples::TensorMapping& weights, int seq_len,
        int cache_len, bool is_prefill) override {
      LRT_TENSOR_ASSIGN_OR_RETURN(const TensorHandle embed,
                                  weights.Get("embed"));
      seen_embed_type_ = embed.GetType();
      return FakeDeferredBackend::Compile(config, weights, seq_len, cache_len,
                                          is_prefill);
    }
    Type seen_embed_type_ = Type::kUnknown;
  };

  FakeDeferredControl ctrl;
  auto backend = std::make_unique<InspectingBackend>(&ctrl);
  InspectingBackend* raw_backend = backend.get();
  // Even when weight_quantization / quantize_tied_head are set by a caller,
  // native TFLite QAT weights are preserved untouched.
  ASSERT_OK_AND_ASSIGN(auto rt,
                       TextDecoderRuntime<FakeTfliteTraits>::Create(
                           {.tflite_models = {.prefill_decode = fb},
                            .max_seq_len = 16,
                            .weight_quantization = WeightQuantization::kQ4_0,
                            .quantize_tied_head = true,
                            .load_tokenizer = false},
                           std::move(backend)));

  ASSERT_OK_AND_ASSIGN(const BenchmarkMetrics metrics,
                       rt->Benchmark({.prefill_tokens = 2, .decode_steps = 2}));
  EXPECT_EQ(raw_backend->seen_embed_type_, Type::kI2);
  EXPECT_EQ(metrics.weights_mode, "tflite_qat");
  EXPECT_FALSE(metrics.quantize_tied_head);
}

TEST(WeightHooksMixedQ2ChannelQ4Test, UsesPerChannelInt2AndInt4OnStubs) {
  LinearWeightQuantizationHooks hooks(
      WeightQuantization::kMixedQ2ChannelQ4,
      [](absl::string_view) { return true; },
      /*use_blockwise_int2=*/true);

  TensorHandle gate(
      TensorInit{.name = "model.layers.15.mlp.gate_proj.weight",
                 .type = Type::kI4,
                 .shape = {12288, 1536},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(), std::vector<int64_t>{}, 32, 0)});
  ASSERT_OK(hooks.OnLoaded("model.layers.15.mlp.gate_proj.weight", gate));
  EXPECT_EQ(gate.GetType(), Type::kI2);
  ASSERT_NE(gate.GetQuantization(), nullptr);
  EXPECT_OK(gate.GetQuantization()->As<PerChannelAffineQuantization>());

  TensorHandle down(
      TensorInit{.name = "model.layers.15.mlp.down_proj.weight",
                 .type = Type::kI4,
                 .shape = {1536, 12288},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(), std::vector<int64_t>{}, 32, 0)});
  ASSERT_OK(hooks.OnLoaded("model.layers.15.mlp.down_proj.weight", down));
  EXPECT_EQ(down.GetType(), Type::kI4);
  EXPECT_OK(down.GetQuantization()->As<PerChannelAffineQuantization>());

  TensorHandle e4b_gate(
      TensorInit{.name = "model.layers.0.mlp.gate_proj.weight",
                 .type = Type::kI4,
                 .shape = {10240, 2560},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(), std::vector<int64_t>{}, 32, 0)});
  ASSERT_OK(hooks.OnLoaded("model.layers.0.mlp.gate_proj.weight", e4b_gate));
  EXPECT_EQ(e4b_gate.GetType(), Type::kI4);

  TensorHandle e4b_down(
      TensorInit{.name = "model.layers.0.mlp.down_proj.weight",
                 .type = Type::kI4,
                 .shape = {2560, 10240},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(), std::vector<int64_t>{}, 32, 0)});
  ASSERT_OK(hooks.OnLoaded("model.layers.0.mlp.down_proj.weight", e4b_down));
  EXPECT_EQ(e4b_down.GetType(), Type::kI4);

  TensorHandle small_gate(
      TensorInit{.name = "model.layers.0.mlp.gate_proj.weight",
                 .type = Type::kI4,
                 .shape = {6144, 1536},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(), std::vector<int64_t>{}, 32, 0)});
  ASSERT_OK(hooks.OnLoaded("model.layers.0.mlp.gate_proj.weight", small_gate));
  EXPECT_EQ(small_gate.GetType(), Type::kI4);

  TensorHandle ple(
      TensorInit{.name = "model.layers.0.per_layer_input_gate.weight",
                 .type = Type::kI4,
                 .shape = {256, 1536},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(), std::vector<int64_t>{}, 32, 0)});
  ASSERT_OK(hooks.OnLoaded("model.layers.0.per_layer_input_gate.weight", ple));
  EXPECT_EQ(ple.GetType(), Type::kI8);
  EXPECT_OK(ple.GetQuantization()->As<PerChannelAffineQuantization>());

  // 3-D stacked MoE expert weights preserve per-expert `raw_rows` across
  // flattening: `[64, 256, 256]` flattens to `16384 >= 12288`, but `raw_rows`
  // is `256 < 12288` so `kMixedQ2ChannelQ4` keeps it INT4.
  TensorHandle moe_gate_up(
      TensorInit{.name = "model.layers.0.experts.gate_up_proj.weight",
                 .type = Type::kI4,
                 .shape = {64, 256, 256},
                 .quantization = std::make_shared<BlockwiseQuantization>(
                     std::vector<float>(), std::vector<int64_t>{}, 32, 0)});
  ASSERT_OK(hooks.OnLoaded("model.layers.0.experts.gate_up_proj.weight",
                           moe_gate_up));
  EXPECT_EQ(moe_gate_up.GetType(), Type::kI4);
}

TEST(PrepareEmbeddingTableTest, MixedQ2ChannelQ4UsesPerChannelInt2Head) {
  constexpr absl::string_view kEmbName = "model.embed_tokens.weight";
  for (const auto& [vocab, hidden] :
       std::vector<std::pair<int, int>>{{262144, 1536}, {32, 16}}) {
    TensorHandle emb_stub(
        TensorInit{.name = std::string(kEmbName),
                   .type = Type::kI4,
                   .shape = {vocab, hidden},
                   .quantization = std::make_shared<BlockwiseQuantization>(
                       std::vector<float>(), std::vector<int64_t>{}, 32, 0)});
    absl::flat_hash_map<std::string, TensorHandle> map;
    map.emplace(std::string(kEmbName), emb_stub);
    ::litert::tensor::examples::LazyTensorMapping weights(std::move(map));
    RuntimeOptions opts;
    opts.weight_quantization = WeightQuantization::kMixedQ2ChannelQ4;
    ASSERT_OK_AND_ASSIGN(
        const bool quantized_flag,
        PrepareEmbeddingTable(opts, kEmbName, vocab, hidden, weights, emb_stub,
                              /*tie_word_embeddings=*/true,
                              /*use_blockwise_int2=*/true));
    EXPECT_FALSE(quantized_flag);
    ASSERT_OK_AND_ASSIGN(TensorHandle head, weights.Get(kEmbName));
    EXPECT_EQ(head.GetType(), Type::kI2);
    ASSERT_NE(head.GetQuantization(), nullptr);
    EXPECT_OK(head.GetQuantization()->As<PerChannelAffineQuantization>());
  }
}

// --- Host per-layer input providers ----------------------------------------

struct FakePleControl {
  bool device_token_embedding = false;
  bool null_provider = false;
  bool conv_recurrent = false;
  bool supports_deferred = true;
  int fail_compute_on_call = -1;
  int wrong_width_on_call = -1;
  int compute_calls = 0;
  int deferred_enqueues = 0;
  int drain_calls = 0;
  // `{start_pos, tokens.size()}` of every `Compute` call.
  std::vector<std::pair<int, int>> calls;
  // `per_layer_inputs` of the last forward pass run.
  std::vector<float> last_pass_inputs;
};

FakePleControl* g_fake_ple = nullptr;

constexpr int kFakePleWidth = 3;

// Bigram per-layer inputs from the token history of the sequence.
class FakePleProvider : public PerLayerInputProvider {
 public:
  absl::StatusOr<std::vector<float>> Compute(
      int start_pos, absl::Span<const int> tokens) override {
    const int call = ++g_fake_ple->compute_calls;
    g_fake_ple->calls.push_back({start_pos, static_cast<int>(tokens.size())});
    if (call == g_fake_ple->fail_compute_on_call) {
      return absl::InternalError("injected Compute failure");
    }
    if (start_pos > static_cast<int>(history_.size())) {
      return absl::InvalidArgumentError("gap in the token history");
    }
    history_.resize(start_pos);
    std::vector<float> out;
    for (const int t : tokens) {
      const int prev = history_.empty() ? 0 : history_.back();
      history_.push_back(t);
      for (int i = 0; i < kFakePleWidth; ++i) {
        out.push_back(0.1f * static_cast<float>((t * 5 + prev * 3 + i) % 7));
      }
    }
    if (call == g_fake_ple->wrong_width_on_call) out.push_back(0.0f);
    return out;
  }

 private:
  std::vector<int> history_;
};

struct FakePleTraits : FakePipelinedTraits {
  static constexpr absl::string_view kName = "FakePleModel";
  static DecoderLayout Layout(const Config& c) {
    DecoderLayout layout = FakePipelinedTraits::Layout(c);
    if (g_fake_ple != nullptr && g_fake_ple->conv_recurrent) {
      layout.layers = {LayerStateSpec::ConvRecurrent({3, 4}, {2, 4, 4})};
    }
    layout.per_layer_input_total_dim = kFakePleWidth;
    return layout;
  }
  static WeightMap DeclareWeights(const Config& c) {
    WeightMap map = FakePipelinedTraits::DeclareWeights(c);
    // A valid per-layer embedding table, which the provider takes precedence
    // over.
    map.Add("ple", {c.vocab_size, kFakePleWidth});
    return map;
  }
  static absl::string_view PerLayerEmbeddingTensorName() { return "ple"; }
  static absl::StatusOr<std::unique_ptr<PerLayerInputProvider>>
  CreatePerLayerInputProvider(const Config&, const RuntimeOptions&,
                              ::litert::tensor::examples::TensorMapping&) {
    if (g_fake_ple->null_provider) return nullptr;
    return std::make_unique<FakePleProvider>();
  }
};

// Logits from the last token's embedding (or ID with device token embedding)
// and per-layer inputs, so they depend on the provider's token history.
class FakePleForwardPass : public ForwardPass {
 public:
  FakePleForwardPass(int vocab_size, int seq_len)
      : vocab_size_(vocab_size), seq_len_(seq_len) {}

  absl::StatusOr<ForwardOutputs> Run(const ForwardInputs& inputs) override {
    if (inputs.per_layer_inputs.size() !=
        static_cast<size_t>(seq_len_ * kFakePleWidth)) {
      return absl::InvalidArgumentError("unexpected per_layer_inputs size");
    }
    g_fake_ple->last_pass_inputs.assign(inputs.per_layer_inputs.begin(),
                                        inputs.per_layer_inputs.end());
    std::vector<float> features;
    if (g_fake_ple->device_token_embedding) {
      if (!inputs.embedded_input.empty() ||
          inputs.token_ids.size() != static_cast<size_t>(seq_len_)) {
        return absl::InvalidArgumentError("expected token IDs only");
      }
      features.push_back(static_cast<float>(inputs.token_ids.back()));
    } else {
      const int hidden =
          static_cast<int>(inputs.embedded_input.size()) / seq_len_;
      const absl::Span<const float> last =
          inputs.embedded_input.last(static_cast<size_t>(hidden));
      features.assign(last.begin(), last.end());
    }
    const absl::Span<const float> last_ple =
        inputs.per_layer_inputs.last(kFakePleWidth);
    features.insert(features.end(), last_ple.begin(), last_ple.end());
    ForwardOutputs out;
    out.logits =
        FakeStepLogits(vocab_size_, inputs.start_pos + seq_len_ - 1, features);
    if (inputs.sample_argmax_only) {
      out.sampled_token = ArgMax(out.logits);
      out.logits.clear();
    }
    return out;
  }

  bool SupportsDeferredSteps() const override {
    return g_fake_ple->supports_deferred && seq_len_ == 1;
  }

  absl::StatusOr<int64_t> EnqueueDeferredStep(
      const ForwardInputs& inputs) override {
    if (!SupportsDeferredSteps()) {
      return absl::UnimplementedError("no deferred steps");
    }
    if (static_cast<int>(queue_.size()) >= kMaxDeferredSteps) {
      return absl::FailedPreconditionError("too many deferred steps in flight");
    }
    ++g_fake_ple->deferred_enqueues;
    Pending p;
    p.id = next_id_++;
    p.start_pos = inputs.start_pos;
    queue_.push_back(std::move(p));
    return queue_.back().id;
  }

  absl::Status ProvideStepTokenInputs(
      int64_t id, absl::Span<const float> embedded_input,
      absl::Span<const float> per_layer_inputs) override {
    if (per_layer_inputs.size() != static_cast<size_t>(kFakePleWidth)) {
      return absl::InvalidArgumentError("unexpected per_layer_inputs size");
    }
    for (Pending& p : queue_) {
      if (p.id == id) {
        p.embedded.assign(embedded_input.begin(), embedded_input.end());
        p.ple.assign(per_layer_inputs.begin(), per_layer_inputs.end());
        p.provided = true;
        return absl::OkStatus();
      }
    }
    return absl::FailedPreconditionError("unknown deferred step id");
  }

  absl::StatusOr<int> WaitStepToken(int64_t id) override {
    if (queue_.empty() || queue_.front().id != id || !queue_.front().provided) {
      return absl::FailedPreconditionError("out-of-order WaitStepToken");
    }
    const Pending p = std::move(queue_.front());
    queue_.pop_front();
    g_fake_ple->last_pass_inputs = p.ple;
    std::vector<float> features = p.embedded;
    features.insert(features.end(), p.ple.begin(), p.ple.end());
    return ArgMax(FakeStepLogits(vocab_size_, p.start_pos, features));
  }

  absl::Status DrainDeferredSteps() override {
    ++g_fake_ple->drain_calls;
    queue_.clear();
    return absl::OkStatus();
  }

 private:
  struct Pending {
    int64_t id = -1;
    int start_pos = 0;
    bool provided = false;
    std::vector<float> embedded;
    std::vector<float> ple;
  };
  int vocab_size_;
  int seq_len_;
  int64_t next_id_ = 0;
  std::deque<Pending> queue_;
};

class FakePleBackend : public RuntimeBackend<FakePipelinedConfig> {
 public:
  absl::string_view Name() const override { return "fake_ple"; }
  bool SupportsDeviceState() const override { return true; }
  bool SupportsDeviceTokenEmbedding() const override {
    return g_fake_ple->device_token_embedding;
  }
  absl::Status ResetState(const FakePipelinedConfig&, int) override {
    return absl::OkStatus();
  }
  absl::StatusOr<std::unique_ptr<ForwardPass>> Compile(
      const FakePipelinedConfig& config,
      ::litert::tensor::examples::TensorMapping&, int seq_len, int,
      bool) override {
    return std::make_unique<FakePleForwardPass>(config.vocab_size, seq_len);
  }
};

class PerLayerInputProviderTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    ctrl_.device_token_embedding = GetParam();
    g_fake_ple = &ctrl_;
  }
  void TearDown() override { g_fake_ple = nullptr; }

  absl::StatusOr<std::unique_ptr<TextDecoderRuntime<FakePleTraits>>>
  MakeRuntime() {
    return TextDecoderRuntime<FakePleTraits>::CreateSynthetic(
        FakePipelinedConfig{}, {.max_seq_len = 16},
        std::make_unique<FakePleBackend>());
  }

  FakePleControl ctrl_;
};

TEST_P(PerLayerInputProviderTest, FeedsProviderInputsToEveryPass) {
  ASSERT_OK_AND_ASSIGN(auto runtime, MakeRuntime());
  ASSERT_OK(runtime->Prefill({1, 2, 3}).status());
  // Provider values (bigram of tokens 3 and 2), not the `ple` table rows.
  ASSERT_EQ(ctrl_.last_pass_inputs.size(), 3u * kFakePleWidth);
  EXPECT_FLOAT_EQ(ctrl_.last_pass_inputs[2 * kFakePleWidth],
                  0.1f * static_cast<float>((3 * 5 + 2 * 3) % 7));
  ASSERT_OK(runtime->Decode(4).status());
  ASSERT_EQ(ctrl_.last_pass_inputs.size(), static_cast<size_t>(kFakePleWidth));
  EXPECT_FLOAT_EQ(ctrl_.last_pass_inputs[0],
                  0.1f * static_cast<float>((4 * 5 + 3 * 3) % 7));
  EXPECT_EQ(ctrl_.calls, (std::vector<std::pair<int, int>>{{0, 3}, {3, 1}}));
}

TEST_P(PerLayerInputProviderTest, PipelinesHostEmbeddingsAndMatchesSequential) {
  ASSERT_OK_AND_ASSIGN(auto runtime, MakeRuntime());
  ASSERT_OK_AND_ASSIGN(const int first, runtime->PrefillNextToken({1, 2}));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> tokens,
                       runtime->DecodeGreedy(first, 4));
  EXPECT_EQ(tokens.size(), 4u);
  EXPECT_EQ(runtime->last_decode_pipelined(), !ctrl_.device_token_embedding);

  // Compare bit-for-bit against sequential decode (deferred steps disabled).
  ctrl_.supports_deferred = false;
  ASSERT_OK_AND_ASSIGN(auto seq_runtime, MakeRuntime());
  ASSERT_OK_AND_ASSIGN(const int seq_first,
                       seq_runtime->PrefillNextToken({1, 2}));
  ASSERT_EQ(seq_first, first);
  ASSERT_OK_AND_ASSIGN(const std::vector<int> seq_tokens,
                       seq_runtime->DecodeGreedy(seq_first, 4));
  EXPECT_FALSE(seq_runtime->last_decode_pipelined());
  EXPECT_EQ(tokens, seq_tokens);
  EXPECT_EQ(runtime->position(), seq_runtime->position());
}

TEST_P(PerLayerInputProviderTest,
       PipelinesSingleStepsWithProviderAndMatchesSequential) {
  ASSERT_OK_AND_ASSIGN(auto runtime, MakeRuntime());
  ASSERT_OK_AND_ASSIGN(int tok_pipe, runtime->PrefillNextToken({1, 2}));
  const int enqueues_before = ctrl_.deferred_enqueues;
  std::vector<int> pipe_tokens;
  // Alternate `DecodeNextToken` and `AppendNextToken` single steps.
  for (int i = 0; i < 4; ++i) {
    if (i % 2 == 0) {
      ASSERT_OK_AND_ASSIGN(tok_pipe, runtime->DecodeNextToken(tok_pipe));
    } else {
      ASSERT_OK_AND_ASSIGN(tok_pipe, runtime->AppendNextToken({tok_pipe}));
    }
    pipe_tokens.push_back(tok_pipe);
  }
  // Host-embedding backends pipeline the single steps (deferred enqueues),
  // device-embedding backends run them sequentially.
  if (ctrl_.device_token_embedding) {
    EXPECT_EQ(ctrl_.deferred_enqueues, enqueues_before);
  } else {
    EXPECT_GT(ctrl_.deferred_enqueues, enqueues_before);
  }

  ctrl_.supports_deferred = false;
  ASSERT_OK_AND_ASSIGN(auto seq_runtime, MakeRuntime());
  ASSERT_OK_AND_ASSIGN(int tok_seq, seq_runtime->PrefillNextToken({1, 2}));
  std::vector<int> seq_tokens;
  for (int i = 0; i < 4; ++i) {
    if (i % 2 == 0) {
      ASSERT_OK_AND_ASSIGN(tok_seq, seq_runtime->DecodeNextToken(tok_seq));
    } else {
      ASSERT_OK_AND_ASSIGN(tok_seq, seq_runtime->AppendNextToken({tok_seq}));
    }
    seq_tokens.push_back(tok_seq);
  }
  EXPECT_EQ(pipe_tokens, seq_tokens);
  EXPECT_EQ(runtime->position(), seq_runtime->position());
}

TEST_P(PerLayerInputProviderTest,
       ConvRecurrentWithProviderPipelinesOnlyWithoutEarlyStop) {
  ctrl_.conv_recurrent = true;
  ASSERT_OK_AND_ASSIGN(auto runtime, MakeRuntime());
  ASSERT_OK_AND_ASSIGN(const int first, runtime->PrefillNextToken({1, 2}));
  // Fixed-length `DecodeGreedy` without a stop predicate never drops a step, so
  // host-embedding backends can pipeline even on conv/recurrent layouts.
  ASSERT_OK_AND_ASSIGN(const std::vector<int> pipe_tokens,
                       runtime->DecodeGreedy(first, 4));
  EXPECT_EQ(runtime->last_decode_pipelined(), !ctrl_.device_token_embedding);
  EXPECT_EQ(ctrl_.drain_calls, 0);

  // Passing a stop predicate disables pipelining on conv/recurrent layouts so
  // an early stop cannot mutate conv/recurrent state via a dropped step.
  ASSERT_OK_AND_ASSIGN(const int first_stop, runtime->PrefillNextToken({1, 2}));
  const int enqueues_before_stop = ctrl_.deferred_enqueues;
  ASSERT_OK_AND_ASSIGN(
      const std::vector<int> stop_tokens,
      runtime->DecodeGreedy(first_stop, 4, [](int) { return false; }));
  EXPECT_FALSE(runtime->last_decode_pipelined());
  EXPECT_EQ(ctrl_.deferred_enqueues, enqueues_before_stop);
  EXPECT_EQ(pipe_tokens, stop_tokens);

  // `Benchmark()` uses fixed-length decode without early stopping, so it
  // activates pipelined decode on conv/recurrent + provider layouts too.
  ASSERT_OK_AND_ASSIGN(
      const BenchmarkMetrics bench,
      runtime->Benchmark(BenchmarkOptions{
          .prefill_tokens = 2, .decode_steps = 4, .num_runs = 1}));
  EXPECT_EQ(bench.decode_steps, 4);
  EXPECT_EQ(runtime->last_decode_pipelined(), !ctrl_.device_token_embedding);

  // `LRT_PROFILE=2` forces sequential decode so op profiling still runs.
  const char* prev_prof = std::getenv("LRT_PROFILE");
  absl::Cleanup restore_prof =
      [prev = prev_prof != nullptr ? std::optional<std::string>(prev_prof)
                                   : std::nullopt] {
        if (prev.has_value()) {
          setenv("LRT_PROFILE", prev->c_str(), 1);
        } else {
          unsetenv("LRT_PROFILE");
        }
      };
  setenv("LRT_PROFILE", "2", 1);
  ASSERT_OK_AND_ASSIGN(const int first_prof, runtime->PrefillNextToken({1, 2}));
  ASSERT_OK_AND_ASSIGN(const std::vector<int> prof_tokens,
                       runtime->DecodeGreedy(first_prof, 4));
  EXPECT_FALSE(runtime->last_decode_pipelined());
  EXPECT_EQ(prof_tokens, pipe_tokens);
}

TEST_P(PerLayerInputProviderTest, ComputeErrorsDoNotAdvanceThePosition) {
  ASSERT_OK_AND_ASSIGN(auto runtime, MakeRuntime());
  ASSERT_OK(runtime->Prefill({1, 2}).status());
  ctrl_.fail_compute_on_call = ctrl_.compute_calls + 1;
  EXPECT_THAT(runtime->Decode(3),
              ::absl_testing::StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(runtime->position(), 2);
  ctrl_.wrong_width_on_call = ctrl_.compute_calls + 1;
  ctrl_.last_pass_inputs.clear();
  // Rejected by the runtime before the forward pass runs.
  EXPECT_THAT(runtime->Decode(3),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                                       HasSubstr("PerLayerInputProvider")));
  EXPECT_THAT(ctrl_.last_pass_inputs, IsEmpty());
  EXPECT_EQ(runtime->position(), 2);
  // The sequence continues normally afterwards.
  ASSERT_OK(runtime->Decode(3).status());
  EXPECT_EQ(runtime->position(), 3);
}

TEST_P(PerLayerInputProviderTest, MidSequenceTruncateKeepsTheHistoryPrefix) {
  ASSERT_OK_AND_ASSIGN(auto runtime, MakeRuntime());
  ASSERT_TRUE(runtime->SupportsTruncate());
  ASSERT_OK(runtime->Prefill({1, 2, 3, 4}).status());
  ASSERT_OK(runtime->Truncate(2));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> got, runtime->Decode(5));
  EXPECT_EQ(ctrl_.calls.back(), (std::pair<int, int>{2, 1}));

  ASSERT_OK_AND_ASSIGN(auto reference, MakeRuntime());
  ASSERT_OK_AND_ASSIGN(
      const std::vector<float> want,
      reference->Prefill({1, 2, 5}, /*last_token_logits_only=*/true));
  EXPECT_EQ(got, want);
}

TEST_P(PerLayerInputProviderTest, RejectsANullProvider) {
  ctrl_.null_provider = true;
  EXPECT_THAT(MakeRuntime(),
              ::absl_testing::StatusIs(absl::StatusCode::kFailedPrecondition));
}

INSTANTIATE_TEST_SUITE_P(HostAndDeviceTokenEmbedding, PerLayerInputProviderTest,
                         ::testing::Bool());

// Host caches and `StoreSequenceState` size and fill the value cache with
// `value_num_kv_heads` heads, independently of the key cache.
TEST(StoreSequenceStateTest, AsymmetricValueKvHeads) {
  DecoderLayout layout;
  layout.hidden_size = 4;
  layout.vocab_size = 16;
  layout.layers = {LayerStateSpec::KvCache(/*num_kv_heads=*/2,
                                           /*head_dim=*/2)};
  layout.layers[0].value_num_kv_heads = 1;
  std::vector<std::vector<float>> keys, values, conv, rec;
  InitHostCaches(layout, /*max_seq_len=*/4, &keys, &values, &conv, &rec);
  ASSERT_EQ(keys[0].size(), 2u * 4 * 2);
  ASSERT_EQ(values[0].size(), 1u * 4 * 2);

  ForwardOutputs out;
  // [num_kv_heads, seq_len, head_dim] keys and [1, seq_len, head_dim] values.
  out.keys = {{1, 2, 3, 4, 5, 6, 7, 8}};
  out.values = {{10, 11, 20, 21}};
  out.conv_states = {{}};
  out.recurrent_states = {{}};
  int position = 0;
  ASSERT_OK(StoreSequenceState(layout, /*max_seq_len=*/4, /*seq_len=*/2,
                               /*supports_device_state=*/false, &out, &position,
                               &keys, &values, &conv, &rec));
  EXPECT_EQ(position, 2);
  EXPECT_THAT(keys[0],
              ElementsAre(1, 2, 3, 4, 0, 0, 0, 0, 5, 6, 7, 8, 0, 0, 0, 0));
  EXPECT_THAT(values[0], ElementsAre(10, 11, 20, 21, 0, 0, 0, 0));

  // Values sized for `num_kv_heads` heads are rejected.
  out.keys = {{1, 2, 3, 4}};
  out.values = {{10, 11, 20, 21}};
  EXPECT_THAT(StoreSequenceState(layout, /*max_seq_len=*/4, /*seq_len=*/1,
                                 /*supports_device_state=*/false, &out,
                                 &position, &keys, &values, &conv, &rec),
              ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
}

struct OptionsHookCapture {
  bool called = false;
  RuntimeOptions options;
};

OptionsHookCapture* g_options_hook_capture = nullptr;

struct FakeMixedPrecisionTraits : FakePipelinedTraits {
  static constexpr absl::string_view kName = "FakeMixedPrecisionModel";
  using FakePipelinedTraits::RegisterCheckpointHooks;
  static void RegisterCheckpointHooks(
      ::litert::tensor::examples::LazyTensorMapping& weights,
      const RuntimeOptions& options) {
    if (g_options_hook_capture != nullptr) {
      g_options_hook_capture->called = true;
      g_options_hook_capture->options = options;
    }
    FakePipelinedTraits::RegisterCheckpointHooks(weights,
                                                 options.weight_quantization);
  }
};

TEST(TextDecoderRuntimeQuantOverridesTest,
     DispatchesToRuntimeOptionsHookOverloadWhenSupported) {
  OptionsHookCapture capture;
  g_options_hook_capture = &capture;
  absl::Cleanup clear_capture = [] { g_options_hook_capture = nullptr; };

  FakeDeferredControl ctrl;
  RuntimeOptions options;
  options.max_seq_len = 16;
  options.weight_quantization = WeightQuantization::kQ4_0;
  options.head_weight_quantization = WeightQuantization::kInt8Channel;
  options.ple_weight_quantization = WeightQuantization::kNone;
  options.q4_block_size = 64;
  options.moe_q4_block_size = 128;

  ASSERT_OK(TextDecoderRuntime<FakeMixedPrecisionTraits>::CreateSynthetic(
      FakePipelinedConfig{}, options,
      std::make_unique<FakeDeferredBackend>(&ctrl)));
  EXPECT_TRUE(capture.called);
  EXPECT_EQ(capture.options.weight_quantization, WeightQuantization::kQ4_0);
  EXPECT_EQ(capture.options.head_weight_quantization,
            WeightQuantization::kInt8Channel);
  EXPECT_EQ(capture.options.ple_weight_quantization, WeightQuantization::kNone);
  EXPECT_EQ(capture.options.q4_block_size, 64);
  EXPECT_EQ(capture.options.moe_q4_block_size, 128);
}

TEST(TextDecoderRuntimeQuantOverridesTest,
     RejectsUnsupportedOverridesAndInvalidBlockSizes) {
  FakeDeferredControl ctrl;
  const std::vector<RuntimeOptions> override_cases = {
      RuntimeOptions{.max_seq_len = 16,
                     .head_weight_quantization =
                         WeightQuantization::kInt8Channel},
      RuntimeOptions{.max_seq_len = 16,
                     .ple_weight_quantization =
                         WeightQuantization::kInt8Channel},
      RuntimeOptions{.max_seq_len = 16, .q4_block_size = 64},
      RuntimeOptions{.max_seq_len = 16, .moe_q4_block_size = 128},
  };
  for (const RuntimeOptions& opts : override_cases) {
    EXPECT_THAT(TextDecoderRuntime<FakePipelinedTraits>::CreateSynthetic(
                    FakePipelinedConfig{}, opts,
                    std::make_unique<FakeDeferredBackend>(&ctrl)),
                ::absl_testing::StatusIs(absl::StatusCode::kUnimplemented));
  }

  // Invalid block sizes fail validation before traits dispatch.
  EXPECT_THAT(
      TextDecoderRuntime<FakeMixedPrecisionTraits>::CreateSynthetic(
          FakePipelinedConfig{},
          RuntimeOptions{.max_seq_len = 16, .q4_block_size = 48},
          std::make_unique<FakeDeferredBackend>(&ctrl)),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("q4_block_size")));
  EXPECT_THAT(
      TextDecoderRuntime<FakeMixedPrecisionTraits>::CreateSynthetic(
          FakePipelinedConfig{},
          RuntimeOptions{.max_seq_len = 16, .moe_q4_block_size = -1},
          std::make_unique<FakeDeferredBackend>(&ctrl)),
      ::absl_testing::StatusIs(absl::StatusCode::kInvalidArgument,
                               HasSubstr("moe_q4_block_size")));

  // GGUF checkpoints reject mixed-precision overrides even when traits
  // support the safetensors RuntimeOptions overload.
  const FakePipelinedConfig cfg{};
  const WeightMap declared = FakeMixedPrecisionTraits::DeclareWeights(cfg);
  EXPECT_THAT(
      TextDecoderRuntime<FakeMixedPrecisionTraits>::CreateFromWeights(
          cfg, declared.SyntheticWeights(/*seed=*/1),
          RuntimeOptions{.gguf_path = "fake.gguf",
                         .max_seq_len = 16,
                         .q4_block_size = 64},
          std::make_unique<FakeDeferredBackend>(&ctrl)),
      ::absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                               HasSubstr("GGUF")));
}

TEST(PrepareEmbeddingTableTest, HonorsHeadWeightQuantizationOnTiedHead) {
  constexpr int kVocab = 8;
  constexpr int kHidden = 32;
  auto make_weights = []() {
    WeightMap map;
    map.Add("embed", {kVocab, kHidden});
    return map.SyntheticWeights(/*seed=*/1);
  };

  // Explicit `kNone` keeps the tied head FP32 even with `kQ4_0` body weights
  // and pins it in `weights` so cache eviction cannot reload & re-quantize it.
  {
    auto weights = make_weights();
    ASSERT_OK_AND_ASSIGN(TensorHandle embed, weights.Get("embed"));
    weights.Register<LinearWeightQuantizationHooks>(
        WeightQuantization::kQ4_0, [](absl::string_view) { return true; });
    RuntimeOptions opts;
    opts.weight_quantization = WeightQuantization::kQ4_0;
    opts.head_weight_quantization = WeightQuantization::kNone;
    ASSERT_OK_AND_ASSIGN(
        bool quantized,
        PrepareEmbeddingTable(opts, "embed", kVocab, kHidden, weights, embed,
                              /*tie_word_embeddings=*/true,
                              /*use_blockwise_int2=*/false));
    EXPECT_FALSE(quantized);
    weights.EvictReloadableCache();
    ASSERT_OK_AND_ASSIGN(TensorHandle head, weights.Get("embed"));
    EXPECT_EQ(head.GetType(), Type::kFP32);
  }

  // Explicit `head_weight_quantization = kMixedQ2ChannelQ4` overrides
  // `quantize_tied_head = true` and selects per-row INT2 (not INT4).
  {
    auto weights = make_weights();
    ASSERT_OK_AND_ASSIGN(TensorHandle embed, weights.Get("embed"));
    RuntimeOptions opts;
    opts.quantize_tied_head = true;
    opts.head_weight_quantization = WeightQuantization::kMixedQ2ChannelQ4;
    ASSERT_OK_AND_ASSIGN(
        bool quantized,
        PrepareEmbeddingTable(opts, "embed", kVocab, kHidden, weights, embed,
                              /*tie_word_embeddings=*/true,
                              /*use_blockwise_int2=*/false));
    EXPECT_TRUE(quantized);
    ASSERT_OK_AND_ASSIGN(TensorHandle head, weights.Get("embed"));
    EXPECT_EQ(head.GetType(), Type::kI2);
  }

  // Pre-quantized `Type::kI8` tied head keeping INT8 under an explicit
  // `head_weight_quantization = kInt8Channel` override is pinned in `weights`
  // so `EvictReloadableCache()` cannot reload & re-quantize it to `kQ4_0`.
  {
    auto weights = make_weights();
    ASSERT_OK_AND_ASSIGN(TensorHandle raw_embed, weights.Get("embed"));
    ASSERT_OK_AND_ASSIGN(TensorHandle i8_embed,
                         QuantizeTensorToInt8Channel("embed", raw_embed));
    weights.Register<LinearWeightQuantizationHooks>(
        WeightQuantization::kQ4_0, [](absl::string_view) { return true; });
    RuntimeOptions opts;
    opts.weight_quantization = WeightQuantization::kQ4_0;
    opts.head_weight_quantization = WeightQuantization::kInt8Channel;
    ASSERT_OK(PrepareEmbeddingTable(opts, "embed", kVocab, kHidden, weights,
                                    i8_embed, /*tie_word_embeddings=*/true,
                                    /*use_blockwise_int2=*/false)
                  .status());
    weights.EvictReloadableCache();
    ASSERT_OK_AND_ASSIGN(TensorHandle head, weights.Get("embed"));
    EXPECT_EQ(head.GetType(), Type::kI8);
  }

  // Pre-quantized `Type::kI8` tied head inheriting `weight_quantization = kQ4_0`
  // rejects non-32 `q4_block_size` cleanly instead of silently using 32.
  {
    auto weights = make_weights();
    ASSERT_OK_AND_ASSIGN(TensorHandle raw_embed, weights.Get("embed"));
    ASSERT_OK_AND_ASSIGN(TensorHandle i8_embed,
                         QuantizeTensorToInt8Channel("embed", raw_embed));
    RuntimeOptions opts;
    opts.weight_quantization = WeightQuantization::kQ4_0;
    opts.q4_block_size = 64;
    EXPECT_THAT(
        PrepareEmbeddingTable(opts, "embed", kVocab, kHidden, weights, i8_embed,
                              /*tie_word_embeddings=*/true,
                              /*use_blockwise_int2=*/false),
        ::absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                 HasSubstr("q4_block_size")));
  }

  // Explicit `kInt8Channel` quantizes the tied head even with `kNone` body.
  {
    auto weights = make_weights();
    ASSERT_OK_AND_ASSIGN(TensorHandle embed, weights.Get("embed"));
    RuntimeOptions opts;
    opts.weight_quantization = WeightQuantization::kNone;
    opts.head_weight_quantization = WeightQuantization::kInt8Channel;
    ASSERT_OK_AND_ASSIGN(
        bool quantized,
        PrepareEmbeddingTable(opts, "embed", kVocab, kHidden, weights, embed,
                              /*tie_word_embeddings=*/true,
                              /*use_blockwise_int2=*/false));
    EXPECT_TRUE(quantized);
    ASSERT_OK_AND_ASSIGN(TensorHandle head, weights.Get("embed"));
    EXPECT_EQ(head.GetType(), Type::kI8);
  }

  // Explicit `kQ4_0` with default/32 block size quantizes tied head to Q4_0.
  {
    auto weights = make_weights();
    ASSERT_OK_AND_ASSIGN(TensorHandle embed, weights.Get("embed"));
    RuntimeOptions opts;
    opts.head_weight_quantization = WeightQuantization::kQ4_0;
    ASSERT_OK_AND_ASSIGN(
        bool quantized,
        PrepareEmbeddingTable(opts, "embed", kVocab, kHidden, weights, embed,
                              /*tie_word_embeddings=*/true,
                              /*use_blockwise_int2=*/false));
    EXPECT_TRUE(quantized);
    ASSERT_OK_AND_ASSIGN(TensorHandle head, weights.Get("embed"));
    EXPECT_EQ(head.GetType(), Type::kI4);
  }

  // Explicit `kQ4_0` with non-32 `q4_block_size` fails cleanly instead of
  // silently dropping the block-size override.
  {
    auto weights = make_weights();
    ASSERT_OK_AND_ASSIGN(TensorHandle embed, weights.Get("embed"));
    RuntimeOptions opts;
    opts.head_weight_quantization = WeightQuantization::kQ4_0;
    opts.q4_block_size = 64;
    EXPECT_THAT(
        PrepareEmbeddingTable(opts, "embed", kVocab, kHidden, weights, embed,
                              /*tie_word_embeddings=*/true,
                              /*use_blockwise_int2=*/false),
        ::absl_testing::StatusIs(absl::StatusCode::kUnimplemented,
                                 HasSubstr("q4_block_size")));
  }
}

TEST(FinalizeBenchmarkMetricsTest, PeaksStayAtLeastRecordedStageSnapshots) {
  constexpr int64_t kBase = int64_t{1} << 40;
  std::vector<MemorySnapshot> stages = {
      {.stage = "warmup",
       .rss_bytes = kBase + 100,
       .phys_footprint_bytes = kBase + 50,
       .peak_rss_bytes = kBase + 250},
      {.stage = "benchmark_end",
       .rss_bytes = kBase + 400,
       .phys_footprint_bytes = kBase + 500,
       .peak_rss_bytes = kBase + 150},
  };
  BenchmarkOptions opts;
  opts.prefill_tokens = 4;
  opts.decode_steps = 2;
  const std::vector<double> prefill_ms = {1.0};
  const std::vector<double> decode_ms = {0.5, 0.5};
  const BenchmarkMetrics metrics = FinalizeBenchmarkMetrics(
      opts, DecoderLayout{}, "xnnpack", /*is_gguf=*/false,
      WeightQuantization::kNone, /*quantize_tied_head=*/false,
      /*low_memory=*/false, /*max_seq_len=*/16, /*prefill_compile_ms=*/0.0,
      /*decode_compile_ms=*/0.0, prefill_ms, decode_ms, /*generated_tokens=*/{},
      /*is_tflite=*/false, stages);
  EXPECT_EQ(metrics.steady_rss_bytes, kBase + 100);
  EXPECT_GE(metrics.peak_rss_bytes, kBase + 400);
  EXPECT_LE(metrics.steady_rss_bytes, metrics.peak_rss_bytes);
  EXPECT_GE(metrics.peak_phys_footprint_bytes, kBase + 500);
  EXPECT_LE(metrics.phys_footprint_bytes, metrics.peak_phys_footprint_bytes);

  // Also ensure `peak_rss_bytes` preserves a higher stage `peak_rss_bytes`
  // when `benchmark_end` `rss_bytes` is smaller.
  stages[1].rss_bytes = kBase + 50;
  stages[1].peak_rss_bytes = kBase + 600;
  const BenchmarkMetrics peak_metrics = FinalizeBenchmarkMetrics(
      opts, DecoderLayout{}, "xnnpack", /*is_gguf=*/false,
      WeightQuantization::kNone, /*quantize_tied_head=*/false,
      /*low_memory=*/false, /*max_seq_len=*/16, /*prefill_compile_ms=*/0.0,
      /*decode_compile_ms=*/0.0, prefill_ms, decode_ms, /*generated_tokens=*/{},
      /*is_tflite=*/false, stages);
  EXPECT_GE(peak_metrics.peak_rss_bytes, kBase + 600);
}

}  // namespace
}  // namespace litert::tensor::models::common::runtime_internal
